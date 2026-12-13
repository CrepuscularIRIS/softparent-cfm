"""Dev-only correctable next-scale CFM. Persistent real observations, soft sampled parents.
No oracle parent is used to construct training inputs. Original V1/v2 artifacts are read-only.
"""
import copy,hashlib,json,math,os,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from learning.reliable_correctable_flow import CorrectableScaleUNet,soft_anchor,reliable_scale,training_pair,soft_step,correctable_sample,masked_level
from data_module.product_pairs import BANK,PAIRS,coarse_field
from train_gebco_unet_flow import dev_cases,save
from train_scale_progressive_v2_pilot import mask_native
from eval_gebco_method_ablation import CONDITIONS
from train_gebco_r1 import stats
from eval_gebco_sim_rf import average_rows

OUT=Path('outputs/tgrs_v21b_reliable_scale');DATA=Path('data/tgrs_v2_training_surveys');CTX=Path('data/tgrs_v21_outer_context');LOCK=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json');INIT=Path('outputs/tgrs_v2_scale_progressive_pilot/ema_020.pt')
BATCH=40;EPOCHS=100;N=12480;WARMUP=3;EMA=.995;LR=2.5e-4;SEED=1127;WIDTHS=(64,128,256,512,768);MILESTONES=(10,30,60,100)
GEBCO_STEPS=N//(2*BATCH);SURVEY_EVERY=10;TOTAL=GEBCO_STEPS+GEBCO_STEPS//SURVEY_EVERY

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lr_at(step):
    w=WARMUP*TOTAL;end=EPOCHS*TOTAL
    if step<w:return LR*(step+1)/w
    return LR*(.07+.93*(1+math.cos(math.pi*(step-w)/(end-w-1)))/2)

def approx_coarse(y,ratio,mask,rng,bias):
    native=F.avg_pool2d(y,ratio)
    if bias:
        # Synthetic low-frequency mismatch proxy, not acoustic truth: no hidden residual enters proposal.
        amp=(native.std((-2,-1),keepdim=True)*.18+2.).clamp(2.,150.)
        b=len(y);sh=native.shape[-2:];smooth=F.interpolate(torch.randn((b,1,3,3),device=y.device,generator=rng),size=sh,mode='bilinear',align_corners=False)
        const=torch.randn((b,1,1,1),device=y.device,generator=rng)
        native=native+amp*(.7*const+.8*smooth)
    return F.interpolate(native,size=y.shape[-2:],mode='bicubic',align_corners=False)

@torch.no_grad()
def propose(ema,coarse,present,fine,mask,spacing,ratio,has,rng,online,uncertain):
    # Every parent input is created using observation-only root and measured full-support aggregates.
    f,m=masked_level(fine,mask,2);c=F.avg_pool2d(coarse,2);anchor,s,_=soft_anchor(c,present,f,m);s=reliable_scale(s,spacing*2,ratio/2,present,uncertain)
    if online:
        gp=F.avg_pool2d(anchor,2);ph=(ratio>=8)&has
        noise=torch.randn(f.shape,device=f.device,generator=rng)
        p=soft_step(ema,c,present,gp,ph,f,m,spacing*2,ratio/2,noise,steps=4,uncertain=uncertain)
    else:
        b=len(f);sh=f.shape[-2:];low=F.interpolate(torch.randn((b,1,max(2,sh[0]//8),max(2,sh[1]//8)),device=f.device,generator=rng),size=sh,mode='bilinear',align_corners=False)
        med=F.interpolate(torch.randn((b,1,max(2,sh[0]//2),max(2,sh[1]//2)),device=f.device,generator=rng),size=sh,mode='bilinear',align_corners=False)
        mag=torch.rand((b,1,1,1),device=f.device,generator=rng)*1.2+.2
        p=anchor+s*mag*(.7*low+.5*med)
    return torch.where(m,f,p)

@torch.inference_mode()
def eval_dev(model,cases,rank,epoch):
    root=OUT/f'epoch{epoch:03d}';root.mkdir(exist_ok=True,parents=True)
    for i,(case,(mode,fac)) in enumerate((c,v) for c in cases for v in CONDITIONS):
        if i%2!=rank:continue
        cid=case['row']['id'];key=f'{mode}{fac}_{cid}';dst=root/(key+'.json')
        if dst.exists():continue
        z=torch.tensor(case['z'],device='cuda')[None,None];m=torch.tensor(case['m'],device='cuda')[None,None] if mode!='SR' else torch.zeros_like(z,dtype=torch.bool)
        native=torch.where(m,z,0.);factor=16 if mode=='VF' else fac;coarse=F.interpolate(F.avg_pool2d(z,factor),size=z.shape[-2:],mode='bicubic',align_corners=False) if mode!='VF' else torch.zeros_like(z)
        spacing=torch.tensor([[case['row']['dx_m'],case['row']['dy_m']]],device='cuda',dtype=torch.float32);samples=[];stage_delta=[]
        for a,n in ((0,1),(1,4),(5,4),(9,4),(13,3)):
            gen=[torch.Generator(device='cuda').manual_seed(case['seed']+10000*j) for j in range(a,a+n)]
            ex=lambda x:x.expand(n,-1,-1,-1)
            pp,ss=correctable_sample(model,ex(coarse),ex(native),ex(m),spacing.expand(n,-1),gen,factor,steps=32,coarse_present=mode!='VF')
            samples.append(pp[:,0].cpu().numpy());stage_delta.extend([float((F.avg_pool2d(t,2)-p).square().mean().sqrt()) for p,t in zip(ss,ss[1:])])
        samples=np.concatenate(samples);mask=m[0,0].cpu().numpy();assert np.isfinite(samples).all() and np.array_equal(samples[:,mask],np.broadcast_to(case['z'][mask],samples[:,mask].shape))
        cm=float(np.sqrt(np.mean((samples.reshape(16,256//factor,factor,256//factor,factor).mean((2,4))-case['z'].reshape(256//factor,factor,256//factor,factor).mean((1,3)))**2))) if mode!='VF' else None
        payload=dict(id=cid,group=case['row']['group_id'],mode=mode,factor=fac,epoch=epoch,scores=stats(case,samples,mask),known_exact=True,coarse_rmse_m=cm,parent_correction_mean_m=float(np.mean(stage_delta)))
        save(dst,payload)
        if cid in ('259fe1b1000e7f05','c7b73129be0fa077'):np.savez_compressed(root/(key+'.npz'),reference=case['z'],mask=mask,draws=samples,dx=case['row']['dx_m'],dy=case['row']['dy_m'])
        print('eval',epoch,rank,key,'meanRMSE',round(payload['scores']['mean']['rmse_m'],3),'revision',round(payload['parent_correction_mean_m'],3),flush=True)
    dist.barrier()
    if rank==0:
        rows=[json.loads(p.read_text()) for p in sorted(root.glob('*.json')) if p.name not in ('summary.json','audit.json')];assert len(rows)==110
        d={f'{m}{f}':{k:average_rows([r['scores'][k] for r in rows if (r['mode'],r['factor'])==(m,f)]) for k in ('first','mean','draw_average','probability')} for m,f in CONDITIONS}
        save(root/'summary.json',d);save(root/'audit.json',dict(cases=len(rows),known_exact=all(r['known_exact'] for r in rows),mean_parent_revision_m=float(np.mean([r['parent_correction_mean_m'] for r in rows])),coarse_rmse_max_m=max(r['coarse_rmse_m'] for r in rows if r['coarse_rmse_m'] is not None)))
        print('evaluation complete',epoch,flush=True)
    dist.barrier()


def main():
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl');assert dist.get_world_size()==2
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;torch.set_num_threads(2);torch.manual_seed(SEED)
    model=CorrectableScaleUNet(WIDTHS).to(device='cuda',memory_format=torch.channels_last);ck=torch.load(INIT,map_location='cpu',weights_only=True);model.init_from_v2(ck['model']);del ck
    ddp=DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True);ema=copy.deepcopy(model).eval().requires_grad_(False);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01,fused=True);rng=torch.Generator(device='cuda').manual_seed(SEED+rank)
    z=torch.from_numpy(np.load(BANK/'elevation_m.npy',mmap_mode='c')).cuda();q=torch.from_numpy(np.load(BANK/'quality_tid11.npy',mmap_mode='c')).cuda();assert z.shape==q.shape==(N,256,256)
    o=torch.from_numpy(np.load(CTX/'z2.npy',mmap_mode='c')).cuda();oq=torch.from_numpy(np.load(CTX/'q2.npy',mmap_mode='c')).cuda()
    rr=[json.loads(l) for l in (BANK/'references.jsonl').open()];assert len(rr)==N and all(r['split']=='train' and r['index']==i for i,r in enumerate(rr));spacing=torch.tensor([[r['dx_m'],r['dy_m']] for r in rr],device='cuda',dtype=torch.float32)
    with np.load(PAIRS/'train.npz') as a:
        assert np.array_equal(a['ids'],[r['id'] for r in rr]);nodes=torch.from_numpy(a['nodes']).cuda();offset=torch.from_numpy(a['offset']).cuda()
    banks=[]
    for su in ('','128'):
        a=torch.from_numpy(np.load(DATA/f'z{su}.npy')).cuda();sp=torch.from_numpy(np.load(DATA/f'spacing{su}.npy')).cuda();banks.append((a,sp));assert len(a)==len(sp)
    cases=list(dev_cases());assert len(cases)==22 and all(c['row']['split']=='dev' for c in cases)
    OUT.mkdir(parents=True,exist_ok=True);state=dict(epoch=0,step=0,history=[])
    if (OUT/'latest.pt').exists():
        ck=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['opt']);rng.set_state(ck['rng'][rank]);state=ck['state']
    protocol=dict(scope='dev only; 22 original dev groups; no old/test candidate elevation',params=sum(p.numel() for p in model.parameters()),widths=WIDTHS,seed=SEED,epochs=EPOCHS,batch_global=2*BATCH,updates_per_epoch=TOTAL,lr=LR,warmup=WARMUP,ema=EMA,init_sha256=sha(INIT),outer_sha256=json.loads((CTX/'audit.json').read_text())['files'],train_data={'GEBCO':N,'surveys_256':len(banks[0][0]),'surveys_128':len(banks[1][0])},scale_schedule='middle-heavy 1,2,2,4,4,8; true 512 outer /2,/4,/8 on middle stages, final native center256; 1/6 real ETOPO registered center crop branch',parent='observation-only anchor plus correlated random perturbations, every 4th eligible update online EMA 4-step proposal when ep>=2; never use hidden GT parent',root='persistent raw aligned original coarse, synthetic smooth mismatch 1/3 or actual registered ETOPO, hard projection ONLY real fine mask; explicit uncertain-source tag; source-risk numerical normalization audit' ,lock_sha256=sha(LOCK),train_source_sha256=sha(DATA/'audit.json'),milestones=MILESTONES,draws=16,steps_per_level=32)
    if rank==0:
        if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==json.loads(json.dumps(protocol))
        else:save(OUT/'protocol.json',protocol)
    dist.barrier()
    if state['epoch'] in MILESTONES and not (OUT/f"epoch{state['epoch']:03d}"/'audit.json').exists():eval_dev(ema,cases,rank,state['epoch'])
    pm=list(model.parameters());pe=list(ema.parameters());levels=(1,2,2,4,4,8);ratios=(2,4,8,4,16,8)
    for ep in range(state['epoch']+1,EPOCHS+1):
        order=torch.randperm(N,generator=torch.Generator().manual_seed(SEED+ep))[rank::2].cuda();torch.cuda.reset_peak_memory_stats();start=time.monotonic();running=torch.zeros((),device='cuda')
        def update(yy,quality,sp,ratio_val,coarse_override=None):
            opt.param_groups[0]['lr']=lr_at(state['step']);mask,present=mask_native(yy,quality,rng)
            b=len(yy);ratio=yy.new_full((b,1,1,1),ratio_val);fine=torch.where(mask,yy,0.)
            biased=coarse_override is not None or (state['step']+ep)%3==0;uncertain=torch.full_like(present,biased)
            coarse=coarse_override if coarse_override is not None else approx_coarse(yy,ratio_val,mask,rng,biased)
            coarse=torch.where(present,coarse,0.)
            # VF likewise has parent at later stages; first-stage dropout exposes parent-absent condition.
            has=torch.full_like(present,ratio_val>=4);has=has & (torch.rand((b,1,1,1),device='cuda',generator=rng)>.15)
            parent=propose(ema,coarse,present,fine,mask,sp,ratio,has,rng,online=ep>=2 and state['step']%4==0 and ratio_val>=4,uncertain=uncertain)
            noise=torch.randn(yy.shape,device='cuda',generator=rng);t=torch.rand(b,1,1,1,device='cuda',generator=rng)
            f,base,s,x,v=training_pair(yy,mask,coarse,present,parent,has,ratio,sp,uncertain,noise,t)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=ddp(x,t,f,sp)
            eligible=quality&~mask;loss=((pred-v).square()*eligible).sum()/eligible.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():torch._foreach_lerp_(pe,pm,1-EMA)
            running.add_(loss.detach());state['step']+=1;return loss.detach()
        for j,ix in enumerate(order.split(BATCH)):
            lv=levels[(j+ep)%len(levels)];real=(j+ep)%6==0
            if real:
                # Center ETOPO interpolation is a genuine distinct training product; no heldout reads.
                lv=(1,2,4)[((j+ep)//6)%3];yy=z[ix,None];quality=q[ix,None];c=coarse_field(nodes[ix],offset[ix]);sp=spacing[ix]*lv
                if lv>1:yy=F.avg_pool2d(yy,lv);quality=F.avg_pool2d(quality.float(),lv)==1;c=F.avg_pool2d(c,lv)
                loss=update(yy,quality,sp,20./lv,c)
            else:
                yy=z[ix,None] if lv==1 else o[ix,None];quality=q[ix,None] if lv==1 else oq[ix,None];sp=spacing[ix]*lv
                f=1 if lv in (1,2) else lv//2
                if f>1:yy=F.avg_pool2d(yy,f);quality=F.avg_pool2d(quality.float(),f)==1
                ratio=ratios[((j+ep)//len(levels)+j)%len(ratios)];loss=update(yy,quality,sp,ratio)
            if (j+1)%SURVEY_EVERY==0:
                k=((j+1)//SURVEY_EVERY+ep)%2;zz,sp=banks[k];idx=torch.randint(len(zz),(BATCH,),device='cuda',generator=rng);zy=zz[idx,None];f=min((1,2,2,4)[(j//SURVEY_EVERY+ep)%4],zy.shape[-1]//32);yy=F.avg_pool2d(zy,f) if f>1 else zy;update(yy,torch.ones_like(yy,dtype=torch.bool),sp[idx]*f,ratios[((j+ep)//3)%len(ratios)])
            if rank==0 and j in (0,39,79,119,GEBCO_STEPS-1):print('train',ep,j,'loss',float(loss),'s',round(time.monotonic()-start,1),flush=True)
        dist.all_reduce(running);meta=[None,None];dist.all_gather_object(meta,(rng.get_state().cpu(),torch.cuda.max_memory_allocated()/2**30));state['epoch']=ep
        state['history'].append(dict(epoch=ep,step=state['step'],loss=float(running)/(2*TOTAL),lr=opt.param_groups[0]['lr'],train_s=time.monotonic()-start,peak_allocated_GiB=[x[1] for x in meta]))
        if rank==0:
            if ep in MILESTONES:save(OUT/f'ema_{ep:03d}.pt',dict(epoch=ep,widths=WIDTHS,model=ema.state_dict()))
            save(OUT/'history.json',state['history']);save(OUT/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),state=state,rng=[x[0] for x in meta]));print('epoch',ep,state['history'][-1],flush=True)
        dist.barrier()
        if ep in MILESTONES:eval_dev(ema,cases,rank,ep)
    if rank==0:save(OUT/'stop.json',dict(epoch=state['epoch'],step=state['step'],reason='fixed_budget_complete'))
    dist.destroy_process_group()
if __name__=='__main__':main()
