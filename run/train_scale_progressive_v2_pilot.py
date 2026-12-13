"""R2 development pilot: one shared next-octave 39.6M CFM, native multi-scale training.

Neither V1 calibration/test nor new candidate test/calibration elevation is read.
Pilot is a feasibility experiment, not final v2 model selection or test release.
"""
import copy,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from learning.scale_progressive_flow import ScaleTerrainUNet,flow_training_pair,tangent,masked_level,progressive_sample
from data_module.product_pairs import BANK
from train_gebco_unet_flow import dev_cases,save
from eval_gebco_method_ablation import score,CONDITIONS
from eval_gebco_sim_rf import probability_scores,score_pairs,average_rows
from train_gebco_r1 import stats

OUT=Path('outputs/tgrs_v2_scale_progressive_pilot');DATA=Path('data/tgrs_v2_training_surveys');LOCK=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json')
BATCH=24;EPOCHS=20;N=12480;WARMUP=2;EMA=.995;LR=3e-4;SEED=1127;WIDTHS=(64,128,256,512,768)
GEBCO_STEPS=N//(2*BATCH);SURVEY_EVERY=10;TOTAL=GEBCO_STEPS+GEBCO_STEPS//SURVEY_EVERY
MILESTONES=(5,20)

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def mask_native(z,q,rng):
    b=len(z);size=z.shape[-1];shape=(b,1,1,1)
    u=lambda:torch.rand(shape,device=z.device,generator=rng)
    coords=(torch.arange(size,device=z.device)+.5)/size*256-128
    angle=u()*np.pi;across=torch.cos(angle)*coords.view(1,1,-1,1)+torch.sin(angle)*coords
    band=(across-(u()-.5)*48).abs()>(24+u()*32);tracks=(across+u()*70).remainder(60+u()*42)<(9+u()*17)
    mode=u();m=q & torch.where(u()<.5,band,tracks) & (mode>=.15)
    return m,mode<.85

def lr_at(step):
    w=WARMUP*TOTAL;end=EPOCHS*TOTAL
    if step<w:return LR*(step+1)/w
    return LR*(.05+.95*(1+math.cos(math.pi*(step-w)/(end-w-1)))/2)

@torch.inference_mode()
def eval_dev(model,cases,rank,epoch):
    root=OUT/f'epoch{epoch:03d}';root.mkdir(exist_ok=True,parents=True)
    for i,(case,(mode,fac)) in enumerate((c,v) for c in cases for v in CONDITIONS):
        if i%2!=rank:continue
        cid=case['row']['id'];key=f'{mode}{fac}_{cid}';dst=root/(key+'.json')
        if dst.exists():continue
        z=torch.tensor(case['z'],device='cuda')[None,None]
        m=torch.tensor(case['m'],device='cuda')[None,None] if mode!='SR' else torch.zeros_like(z,dtype=torch.bool)
        native=torch.where(m,z,0.);factor=16 if mode=='VF' else fac
        parent=F.avg_pool2d(z,factor) if mode!='VF' else torch.zeros_like(F.avg_pool2d(z,factor))
        spacing=torch.tensor([[case['row']['dx_m'],case['row']['dy_m']]],device='cuda',dtype=torch.float32)
        samples=[];parent_errors=[];conflicts=[]
        for a,n in ((0,1),(1,4),(5,4),(9,4),(13,3)):
            gen=[torch.Generator(device='cuda').manual_seed(case['seed']+10000*j) for j in range(a,a+n)]
            pp,cc=progressive_sample(model,parent.expand(n,-1,-1,-1),native.expand(n,-1,-1,-1),m.expand(n,-1,-1,-1),spacing.expand(n,-1),gen,factor,steps=32,coarse_present=mode!='VF')
            samples.append(pp[:,0].cpu().numpy());conflicts.extend([float(c.abs().max()) for c in cc])
            if mode!='VF':parent_errors.append(float((F.avg_pool2d(pp,factor)-parent).abs().max()))
        samples=np.concatenate(samples);mask=m[0,0].cpu().numpy();assert np.isfinite(samples).all() and np.array_equal(samples[:,mask],np.broadcast_to(case['z'][mask],samples[:,mask].shape))
        payload=dict(id=cid,group=case['row']['group_id'],mode=mode,factor=fac,epoch=epoch,scores=stats(case,samples,mask),known_exact=True,coarse_max_m=max(parent_errors,default=0.),parent_conflict_max_m=max(conflicts,default=0.))
        save(dst,payload)
        if cid in ('259fe1b1000e7f05','c7b73129be0fa077'):
            np.savez_compressed(root/(key+'.npz'),reference=case['z'],mask=mask,draws=samples,dx=case['row']['dx_m'],dy=case['row']['dy_m'])
        print('eval',epoch,rank,key,'meanRMSE',round(payload['scores']['mean']['rmse_m'],3),'coarse',payload['coarse_max_m'],flush=True)
    dist.barrier()
    if rank==0:
        rows=[json.loads(p.read_text()) for p in sorted(root.glob('*.json')) if p.name!='summary.json'];assert len(rows)==110
        d={f'{m}{f}':{k:average_rows([r['scores'][k] for r in rows if (r['mode'],r['factor'])==(m,f)]) for k in ('first','mean','draw_average','probability')} for m,f in CONDITIONS}
        save(root/'summary.json',d);save(root/'audit.json',dict(cases=len(rows),known_exact=all(r['known_exact'] for r in rows),max_coarse_error_m=max(r['coarse_max_m'] for r in rows),max_parent_conflict_m=max(r['parent_conflict_max_m'] for r in rows)))
    dist.barrier()


def main():
    assert json.loads(Path('outputs/gebco_r1_full_training_v2/stop.json').read_text())['all_evaluations_complete']
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl');assert dist.get_world_size()==2
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.set_num_threads(2);torch.manual_seed(SEED)
    model=ScaleTerrainUNet(WIDTHS).to(device='cuda',memory_format=torch.channels_last);ddp=DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True);ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True);rng=torch.Generator(device='cuda').manual_seed(SEED+rank)
    z=torch.from_numpy(np.load(BANK/'elevation_m.npy',mmap_mode='c')).cuda();q=torch.from_numpy(np.load(BANK/'quality_tid11.npy',mmap_mode='c')).cuda();assert z.shape==q.shape==(N,256,256)
    spacing=torch.tensor([[r['dx_m'],r['dy_m']] for line in (BANK/'references.jsonl').open() if (r:=json.loads(line))['split']=='train'],device='cuda',dtype=torch.float32);assert len(spacing)==N
    banks=[]
    for suf in ('','128'):
        a=torch.from_numpy(np.load(DATA/f'z{suf}.npy')).cuda();sp=torch.from_numpy(np.load(DATA/f'spacing{suf}.npy')).cuda();banks.append((a,sp));assert len(a)==len(sp)
    cases=list(dev_cases());assert len(cases)==22 and all(c['row']['split']=='dev' for c in cases)
    OUT.mkdir(parents=True,exist_ok=True);state=dict(epoch=0,step=0,history=[])
    if (OUT/'latest.pt').exists():
        ck=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['opt']);rng.set_state(ck['rng'][rank]);state=ck['state']
    if rank==0:
        protocol=dict(scope='development pilot; no sealed elevation',params=sum(p.numel() for p in model.parameters()),widths=WIDTHS,seed=SEED,epochs=EPOCHS,batch_global=2*BATCH,updates_per_epoch=TOTAL,lr=LR,warmup=WARMUP,ema=EMA,train_data={'GEBCO':N,'surveys_256':len(banks[0][0]),'surveys_128':len(banks[1][0])},survey_frequency='one additional survey batch per 10 GEBCO updates; alternates 256/128 native',scale_levels='native or exact area-average /2 /4 /8 to min 32 px; log dx and dy in FiLM',observations='same 70/15/15 fusion/SR/VF mixture, masks generated on native grid, exact full-support aggregation; project tangent CFM velocity, no extra geometry loss',milestones=MILESTONES,draws=16,steps_per_level=32,lock_sha256=sha(LOCK),training_source_audit_sha256=sha(DATA/'audit.json'),training_bank_sha256=json.loads((BANK/'audit.json').read_text())['files'],note='Teacher-forced exact next-octave parents in training; rollout error and domain shift tested on dev. 2 surveys do not constitute final broad multi-source proof.')
        if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==json.loads(json.dumps(protocol))
        else:save(OUT/'protocol.json',protocol)
    dist.barrier()
    if state['epoch'] in MILESTONES and not (OUT/f"epoch{state['epoch']:03d}"/'summary.json').exists():eval_dev(ema,cases,rank,state['epoch'])
    pm=list(model.parameters());pe=list(ema.parameters())
    for ep in range(state['epoch']+1,EPOCHS+1):
        order=torch.randperm(N,generator=torch.Generator().manual_seed(SEED+ep))[rank::2].cuda();torch.cuda.reset_peak_memory_stats();start=time.monotonic();running=torch.zeros((),device='cuda')
        def update(zy,qy,sp,level):
            opt.param_groups[0]['lr']=lr_at(state['step']);fy,my=mask_native(zy,qy,rng);m, present=fy,my  # mask and coarse-present
            size=zy.shape[-1];factor=min(level,size//32)
            if factor>1:
                yy=F.avg_pool2d(zy,factor);quality=F.avg_pool2d(qy.float(),factor)==1
                _,mask=masked_level(zy,m,factor)
            else:yy=zy;quality=qy;mask=m
            parent=F.avg_pool2d(yy,2);pv=present.expand_as(parent);parent=torch.where(pv,parent,0.)
            noise=torch.randn(yy.shape,device='cuda',generator=rng);t=torch.rand(len(yy),1,1,1,device='cuda',generator=rng)
            f,b,s,x,v=flow_training_pair(yy,mask,parent,pv,noise,t)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=ddp(x,t,f,sp*factor)
            pred=tangent(pred,mask,pv);eligible=quality&~mask;loss=((pred-v).square()*eligible).sum()/eligible.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():torch._foreach_lerp_(pe,pm,1-EMA)
            running.add_(loss.detach());state['step']+=1
            return loss
        levels=(1,1,2,2,4,8)
        for j,ix in enumerate(order.split(BATCH)):
            lv=levels[(j+ep)%len(levels)];loss=update(z[ix,None],q[ix,None],spacing[ix],lv)
            if (j+1)%SURVEY_EVERY==0:
                k=((j+1)//SURVEY_EVERY+ep)%2;zz,sp=banks[k];idx=torch.randint(len(zz),(BATCH,),device='cuda',generator=rng)
                zy=zz[idx,None];update(zy,torch.ones_like(zy,dtype=torch.bool),sp[idx],levels[(j//SURVEY_EVERY+ep)%len(levels)])
            if rank==0 and j in (0,50,100,150,200,259):print('train',ep,j,'loss',float(loss),'s',round(time.monotonic()-start,1),flush=True)
        dist.all_reduce(running);meta=[None,None];dist.all_gather_object(meta,(rng.get_state().cpu(),torch.cuda.max_memory_allocated()/2**30));state['epoch']=ep
        state['history'].append(dict(epoch=ep,step=state['step'],loss=float(running)/(2*TOTAL),lr=opt.param_groups[0]['lr'],train_s=time.monotonic()-start,peak_allocated_GiB=[x[1] for x in meta]))
        if rank==0:
            if ep in MILESTONES:save(OUT/f'ema_{ep:03d}.pt',dict(epoch=ep,widths=WIDTHS,model=ema.state_dict()))
            save(OUT/'history.json',state['history']);save(OUT/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),state=state,rng=[x[0] for x in meta]));print('epoch',ep,state['history'][-1],flush=True)
        dist.barrier()
        if ep in MILESTONES:eval_dev(ema,cases,rank,ep)
    if rank==0:save(OUT/'stop.json',dict(epoch=state['epoch'],step=state['step'],reason='pilot_complete'))
    dist.destroy_process_group()
if __name__=='__main__':main()
