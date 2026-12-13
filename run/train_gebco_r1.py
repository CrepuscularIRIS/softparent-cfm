"""R1: fixed 200-epoch CFM convergence audit; training bank + 22 dev groups only."""
import copy, hashlib, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from data_module.product_pairs import BANK
from learning.gebco_unet_flow import TerrainUNet, observations, flow_noise, generate
from train_product_flow import observe
from train_gebco_unet_flow import dev_cases, save
from eval_gebco_method_ablation import inputs, score, CONDITIONS
from eval_gebco_sim_rf import probability_scores, score_pairs, average_rows

OUT=Path('outputs/gebco_r1_full_training_v2')
MILESTONES=(26,60,100,150,200)
ARGS=dict(widths=(32,64,128,256,384),prediction='velocity')
N=12480
BATCH=int(os.environ.get('R1_LOCAL_BATCH','60'))
EPOCHS=200
WARMUP=5
LR=.0003*math.sqrt(BATCH/24)
EMA=.995
SEED=1127
STEPS=N//(2*BATCH)
REF=Path('outputs/gebco_unet_flow_standard_v1')
FROZEN=Path('outputs/gebco_method_ablation_v1/frozen_baseline.json')
BASE_DEV=Path('outputs/tgrs_delivery_v1/core/dev')
FIXED_IDS={'259fe1b1000e7f05','c7b73129be0fa077'}

def filehash(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def lr_at(step):
    warm=WARMUP*STEPS; total=EPOCHS*STEPS
    if step<warm:return LR*(step+1)/warm
    progress=(step-warm)/max(1,total-warm-1)
    return LR*(.05+.95*(1+math.cos(math.pi*progress))/2)

def stats(case,samples,mask):
    def row(a):return {k:float(v) for k,v in score(case,a,mask).items() if v is not None and np.isfinite(v)}
    mean=samples.mean(0);mean[mask]=case['z'][mask]
    each=[row(a) for a in samples]
    return dict(first=each[0],mean=row(mean),draw_average=average_rows(each),
                probability=probability_scores(samples,case,score_pairs(case)))

@torch.inference_mode()
def evaluate(model,cases,rank,epoch):
    root=OUT/('baseline_epoch26' if epoch==0 else f'epoch{epoch:03d}')
    root.mkdir(exist_ok=True,parents=True)
    model.eval()
    for idx,(case,(mode,factor)) in enumerate((c,v) for c in cases for v in CONDITIONS):
        if idx%2!=rank:continue
        cid=case['row']['id'];key=f'{mode}{factor}_{cid}'
        dst=root/(key+'.json')
        if dst.exists():continue
        f,b,s,m=inputs(case,mode,factor)
        mask=m[0,0].cpu().numpy()
        if epoch==0:
            filename=f'{mode}{factor}_{cid}.npz' if mode!='fusion' else f'fusion{factor}_zero_{cid}.npz'
            with np.load(BASE_DEV/filename) as a:
                assert np.array_equal(a['reference'],case['z']) and np.array_equal(a['mask'],mask)
                samples=a['cfm' if mode!='fusion' else 'original_cfm']
        else:
            ns=torch.cat([flow_noise(b,torch.Generator(device='cuda').manual_seed(case['seed']+10000*i),'iid') for i in range(16)])
            chunks=[]
            for a,end in ((0,1),(1,9),(9,16)):
                args=[v.expand(end-a,-1,-1,-1) for v in (f,b,s,m)]
                chunks.append(generate(model,*args,ns[a:end],32)[:,0].cpu().numpy())
            samples=np.concatenate(chunks)
        assert samples.shape==(16,256,256) and np.isfinite(samples).all()
        assert np.array_equal(samples[:,mask],np.broadcast_to(case['z'][mask],samples[:,mask].shape))
        result=dict(id=cid,group=case['row']['group_id'],mode=mode,factor=factor,epoch=epoch,
                    scores=stats(case,samples,mask),known_exact=True)
        if cid in FIXED_IDS:
            p=root/(key+'.npz');tmp=p.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,reference=case['z'],quality=case['q'],mask=mask,base=b[0,0].cpu().numpy(),draws=samples,dx=case['row']['dx_m'],dy=case['row']['dy_m'])
            tmp.replace(p)
        save(dst,result)
        print('eval',epoch,rank,key,'meanRMSE',round(result['scores']['mean']['rmse_m'],3),flush=True)
    dist.barrier()
    if rank==0:
        rows=[json.loads(p.read_text()) for p in sorted(root.glob('*.json')) if p.name!='summary.json']
        assert len(rows)==110
        summary={f'{mode}{factor}':{kind:average_rows([r['scores'][kind] for r in rows if (r['mode'],r['factor'])==(mode,factor)]) for kind in ('first','mean','draw_average','probability')} for mode,factor in CONDITIONS}
        save(root/'summary.json',summary)
        print('evaluation complete',epoch,flush=True)
    dist.barrier()


def main():
    assert N%(BATCH*2)==0
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
    dist.init_process_group('nccl');assert dist.get_world_size()==2
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    OUT.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(SEED)
    model=TerrainUNet(**ARGS).to(device='cuda',memory_format=torch.channels_last)
    ddp=DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True)
    rng=torch.Generator(device='cuda').manual_seed(SEED+rank)
    z=torch.from_numpy(np.load(BANK/'elevation_m.npy',mmap_mode='c')).cuda()
    q=torch.from_numpy(np.load(BANK/'quality_tid11.npy',mmap_mode='c')).cuda()
    assert z.shape==q.shape==(N,256,256)
    cases=list(dev_cases()); frozen=json.loads(FROZEN.read_text())
    assert [c['row']['id'] for c in cases]==frozen['development_ids']
    assert all(c['row']['split']=='dev' for c in cases)
    state=dict(epoch=0,step=0,history=[])
    if (OUT/'latest.pt').exists():
        ck=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True)
        assert ck['local_batch']==BATCH
        model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['opt']);rng.set_state(ck['rng'][rank]);state=ck['state']
    if rank==0:
        protocol=dict(scope='R1 only: 119 training groups + original 22 dev groups; no calibration/test/external rasters',seed=SEED,epochs=EPOCHS,milestones=MILESTONES,local_batch=BATCH,global_batch=2*BATCH,steps_per_epoch=STEPS,total_updates=STEPS*EPOCHS,lr_peak=LR,lr_final=.05*LR,warmup_epochs=WARMUP,schedule='linear warmup, cosine per step',ema=EMA,noise='iid',model_args=ARGS,params=sum(p.numel() for p in model.parameters()),observation_mixture={'fusion':.7,'SR':.15,'VF':.15},baseline_sha256=filehash(REF/'best_ema.pt'),data_sha256=json.loads((BANK/'audit.json').read_text())['files'],development_ids=frozen['development_ids'],eval_draws=16,eval_steps=32,eval_seed_formula='case seed + 10000*i, i=0..15',precision='BF16, TF32',note='New initialization same original seed. Larger batch and schedule changed as requested, so not a duration-only causal contrast.')
        if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==json.loads(json.dumps(protocol))
        else:save(OUT/'protocol.json',protocol)
    dist.barrier()
    if not (OUT/"baseline_epoch26"/"summary.json").exists():evaluate(ema,cases,rank,0)
    # Before each further training epoch, finish any interrupted evaluation of a durable checkpoint.
    if state['epoch'] in MILESTONES and not (OUT/f"epoch{state['epoch']:03d}"/'summary.json').exists():evaluate(ema,cases,rank,state['epoch'])
    pm=list(model.parameters());pe=list(ema.parameters())
    while state['epoch']<EPOCHS:
        epoch=state['epoch']+1
        order=torch.randperm(N,generator=torch.Generator().manual_seed(SEED+epoch))[rank::2].cuda()
        running=torch.zeros((),device='cuda');torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
        for j,ix in enumerate(order.split(BATCH)):
            opt.param_groups[0]['lr']=lr_at(state['step'])
            y=z[ix,None];valid=q[ix,None];fine,m,present=observe(y,valid,rng)
            factor=4 if (rank+j+epoch)%2==0 else 8
            f,b,s,_=observations(y,fine,m,present,factor)
            residual=torch.where(valid,(y-b)/s,0.)
            noise=flow_noise(b,rng,'iid')*(~m)
            t=torch.rand(len(ix),1,1,1,device='cuda',generator=rng)
            x=noise.lerp(residual,t)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=ddp(x,t,f)
            eligible=valid&~m
            loss=((pred-(residual-noise)).square()*eligible).sum()/eligible.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():torch._foreach_lerp_(pe,pm,1-EMA)
            running+=loss.detach();state['step']+=1
            if rank==0 and j in (0,25,50,75,STEPS-1):print('train',epoch,j,'loss',round(loss.item(),5),'s',round(time.monotonic()-t0,1),flush=True)
        dist.all_reduce(running)
        mem=[None,None];dist.all_gather_object(mem,(torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved(),rng.get_state().cpu()))
        state['epoch']=epoch;elapsed=time.monotonic()-t0
        state['history'].append(dict(epoch=epoch,step=state['step'],loss=running.item()/(2*STEPS),lr=opt.param_groups[0]['lr'],train_s=elapsed,windows_per_s=N/elapsed,peak_allocated_GiB=[v[0]/2**30 for v in mem],peak_reserved_GiB=[v[1]/2**30 for v in mem]))
        if rank==0:
            if epoch in MILESTONES:save(OUT/f'ema_{epoch:03d}.pt',dict(model=ema.state_dict(),epoch=epoch,model_args=ARGS,noise='iid'))
            save(OUT/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),state=state,rng=[v[2] for v in mem],local_batch=BATCH))
            save(OUT/'history.json',state['history']);print('epoch',epoch,state['history'][-1],flush=True)
        dist.barrier()
        if epoch in MILESTONES:
            evaluate(ema,cases,rank,epoch)
            if rank==0:
                import subprocess
                subprocess.run([os.sys.executable,'run/report_gebco_r1.py'],check=True)
            dist.barrier()
    evaluate(ema,cases,rank,0)
    if rank==0:
        import subprocess
        subprocess.run([os.sys.executable,'run/report_gebco_r1.py'],check=True)
        save(OUT/'stop.json',dict(epoch=state['epoch'],step=state['step'],reason='fixed_budget_complete',all_evaluations_complete=True))
    dist.destroy_process_group()

if __name__=='__main__':main()
