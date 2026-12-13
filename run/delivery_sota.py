"""GEBCO-only native public baseline training/evaluation for TGRS delivery.
No calibration/test access permitted unless explicit final lock exists and split is requested.
"""
import argparse, copy, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data_module.product_pairs import BANK
from data_module.manifest import sha256_file
from train_gebco_unet_flow import dev_cases,save
from eval_gebco_method_ablation import score
from eval_gebco_sim_rf import probability_scores,score_pairs,average_rows
ROOT=Path('outputs/tgrs_delivery_v1')
VENDOR=Path('vendor/sota')
SEED=1127

def swin(factor):
    spec=importlib.util.spec_from_file_location('pinned_swinir',VENDOR/'SwinIR/models/network_swinir.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.SwinIR(upscale=factor,in_chans=1,img_size=256//factor,window_size=8,img_range=1.,
                      depths=[6]*6,embed_dim=180,num_heads=[6]*6,mlp_ratio=2,
                      upsampler='pixelshuffle',resi_connection='1conv')

def diffusion():
    sys.path.insert(0,str(VENDOR/'Diff-DEM'))
    from models.network import Network
    from models.guided_diffusion_modules.unet import QKVAttentionLegacy,AttentionBlock
    # Same scaled dot-product attention, fused implementation avoids explicit O(N²) matrix.
    def attention(self,qkv):
        b,w,l=qkv.shape; h=self.n_heads; c=w//(3*h)
        q,k,v=qkv.reshape(b,h,3*c,l).split(c,dim=2)
        q,k,v=[a.transpose(-1,-2).contiguous() for a in (q,k,v)]
        return F.scaled_dot_product_attention(q,k,v).transpose(-1,-2).reshape(b,h*c,l)
    QKVAttentionLegacy.forward=attention
    # Upstream custom checkpoint backward does not preserve autocast; fused attention makes it unnecessary.
    AttentionBlock.forward=AttentionBlock._forward
    net=Network(unet=dict(in_channel=2,out_channel=1,inner_channel=32,channel_mults=[1,2,4,8,8],
                         attn_res=[4,8],num_head_channels=8,res_blocks=2,dropout=.2,image_size=256),
                beta_schedule={'train':dict(schedule='linear',n_timestep=2000,linear_start=1e-6,linear_end=.01),
                               'test':dict(schedule='linear',n_timestep=1000,linear_start=1e-4,linear_end=.09)},
                module_name='guided_diffusion')
    return net

def norm(y,mask=None):
    if mask is None:
        lo=y.amin((2,3),keepdim=True);hi=y.amax((2,3),keepdim=True)
    else:
        lo=torch.where(mask,y,torch.inf).amin((2,3),keepdim=True)
        hi=torch.where(mask,y,-torch.inf).amax((2,3),keepdim=True)
        assert torch.isfinite(lo).all() and torch.isfinite(hi).all()
    return (lo+hi)/2,((hi-lo)*.75).clamp_min(100)

def vf_mask(q,rng):
    # Same oriented bands/track distribution as frozen CFM, conditioned on pure VF.
    shape=(len(q),1,1,1)
    def u():return torch.rand(shape,device=q.device,generator=rng)
    coord=torch.arange(256,device=q.device)-127.5
    angle=u()*np.pi
    across=torch.cos(angle)*coord.view(1,1,-1,1)+torch.sin(angle)*coord
    band=(across-(u()-.5)*48).abs()>(24+u()*32)
    tracks=(across+u()*70).remainder(60+u()*42)<(9+u()*17)
    return q & torch.where(u()<.5,band,tracks)

def load_model(name,factor,device='cuda'):
    model=swin(factor) if name=='swinir' else diffusion()
    model=model.to(device=device,memory_format=torch.channels_last)
    if name=='diffdem':model.set_new_noise_schedule(device=torch.device(device),phase='train')
    return model

def arm_dir(name,factor):return ROOT/'step1'/ (f'swinir_x{factor}' if name=='swinir' else 'diffdem')

@torch.no_grad()
def sr_prediction(model,z,factor):
    low=F.avg_pool2d(z,factor);center,s=norm(low)
    with torch.autocast('cuda',dtype=torch.bfloat16):p=model((low-center)/s)
    return p.float()*s+center

@torch.no_grad()
def diff_prediction(model,z,mask,seed,k=16,steps=1000):
    # Official ancestral sampler exactly, except explicit reproducible RNG, no intermediate image accumulation.
    center,s=norm(z,mask);obs=(z-center)/s
    cond=torch.where(mask,obs,-1.)
    model.set_new_noise_schedule(device=z.device,phase='test')
    assert model.num_timesteps==steps
    chunks=[]
    # Upstream reverse noise is independent across sample paths.
    for a in range(0,k,8):
        n=min(8,k-a);c=cond.expand(n,-1,-1,-1);o=obs.expand_as(c);m=mask.expand_as(c)
        rng=torch.Generator(device=z.device).manual_seed(seed+10000*a)
        y=torch.randn(c.shape,device=z.device,generator=rng)
        for i in reversed(range(steps)):
            t=torch.full((n,),i,device=z.device,dtype=torch.long)
            with torch.autocast('cuda',dtype=torch.bfloat16):mu,lv=model.p_mean_variance(y,t,True,c)
            y=mu.float()+(torch.randn(y.shape,device=y.device,generator=rng)*torch.exp(.5*lv) if i else 0)
            y=torch.where(m,o,y)
        chunks.append(torch.where(m,z.expand_as(y),y*s+center).cpu().numpy()[:,0])
    model.set_new_noise_schedule(device=z.device,phase='train')
    return np.concatenate(chunks)

@torch.no_grad()
def validation(model,name,factor,cases):
    # SwinIR native SR full-map metre RMSE; diffusion fixed-noise masked denoising objective
    # (avoids 22,000 ancestral steps each epoch; full native sampling only at frozen selection).
    model.eval();vals=[]
    if name=='swinir':
        for c in cases:
            z=torch.as_tensor(c['z'],device='cuda')[None,None];q=torch.as_tensor(c['q'],device='cuda')[None,None]
            p=sr_prediction(model,z,factor)
            vals.append(((p-z)[q].square().mean().sqrt()).item())
    else:
        from models.network import extract
        for c in cases:
            z=torch.as_tensor(c['z'],device='cuda')[None,None];q=torch.as_tensor(c['q'],device='cuda')[None,None]
            m=torch.as_tensor(c['m'],device='cuda')[None,None];center,s=norm(z,m);y=(z-center)/s
            n=8;t=torch.tensor([1,10,50,100,250,500,1000,1999],device='cuda')
            g=extract(model.gammas,t,(n,1));rng=torch.Generator(device='cuda').manual_seed(c['seed'])
            eps=torch.randn((n,1,256,256),device='cuda',generator=rng)
            noisy=model.q_sample(y,g[:,:,None,None],eps)
            cond=torch.where(m,y,-1.).expand(n,-1,-1,-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model.denoise_fn(torch.cat([cond,torch.where(m,y,noisy)],1),g)
            valid=(q&~m).expand_as(pred);vals.append(((pred.float()-eps).square()[valid]).mean().item())
    return float(np.mean(vals))

def train(name,factor,epochs,batch):
    out=arm_dir(name,factor);out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED+factor);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    model=load_model(name,factor)
    if name=='diffdem':model.init_weights()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    lr=2e-4 if name=='swinir' else 7e-5
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.,fused=True) if name=='swinir' else torch.optim.Adam(model.parameters(),lr=lr,fused=True)
    data=np.load(BANK/'elevation_m.npy',mmap_mode='c');quality=np.load(BANK/'quality_tid11.npy',mmap_mode='c')
    rows=[json.loads(x) for x in (BANK/'references.jsonl').open()]
    assert data.shape==quality.shape==(12480,256,256) and all(r['split']=='train' for r in rows)
    z=torch.from_numpy(data).cuda();q=torch.from_numpy(quality).cuda()
    cases=list(dev_cases())
    cfg=dict(name=name,factor=factor,epochs=epochs,batch=batch,seed=SEED+factor,params=sum(p.numel() for p in model.parameters()),
             lr=lr,train_windows=len(rows),train_groups=len({r['group_id'] for r in rows}),dev_groups=len(cases),
             train_data='original GEBCO train-only bank',normalization='midpoint and max(0.75*range, 100m) from observed coarse SR / visible fine VF only',
             mask='same CFM VF mixture, quality mask excludes invalid target from diffusion loss',
             diffusion='upstream architecture/gamma epsilon loss and 1000 steps native ancestral sampling, SDPA algebraically equivalent; BF16; mask known each step',
             selection='dev full SR RMSE / fixed dev epsilon MSE (diffusion, full sampler only for selected EMA)',
             ema=.995 if name=='swinir' else .9999,scope='train/development only')
    if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==cfg
    else:save(out/'protocol.json',cfg)
    hist=[];rng=torch.Generator(device='cuda').manual_seed(SEED+factor)
    if (out/'latest.pt').exists():
        st=torch.load(out/'latest.pt',map_location='cpu',weights_only=True);model.load_state_dict(st['model']);ema.load_state_dict(st['ema']);opt.load_state_dict(st['opt'])
        hist=st['history'];rng.set_state(st['rng']);torch.cuda.set_rng_state(st['cuda_rng']);del st
    start=time.monotonic();updates=sum(x['updates'] for x in hist)
    for ep in range(len(hist)+1,epochs+1):
        model.train();losses=[];sat=[]
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(SEED+ep)).cuda()
        for j,i in enumerate(order.split(batch)):
            y=z[i,None];valid=q[i,None]
            updates+=1
            if name=='swinir':
                low=F.avg_pool2d(y,factor);center,s=norm(low)
                with torch.autocast('cuda',dtype=torch.bfloat16):p=model((low-center)/s)
                loss=(p.float()-(y-center)/s).abs()[valid].mean()
                rate=lr*(.1+.9*(1+np.cos(np.pi*(updates-1)/(epochs*int(np.ceil(len(z)/batch)))))/2)
            else:
                from models.network import extract
                m=vf_mask(valid,rng);center,s=norm(y,m);target=(y-center)/s
                sat.append(((target.abs()>1)&valid).sum().detach()/valid.sum())
                cond=torch.where(m,target,-1.)
                # Exact source gamma sampling and epsilon prediction, with quality-aware loss.
                t=torch.randint(1,model.num_timesteps,(len(y),),device='cuda',generator=rng)
                g1=extract(model.gammas,t-1,(len(y),1));g2=extract(model.gammas,t,(len(y),1))
                g=g1+(g2-g1)*torch.rand((len(y),1),device='cuda',generator=rng)
                eps=torch.randn(y.shape,device='cuda',generator=rng)
                noisy=model.q_sample(target,g[:,:,None,None],eps)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    p=model.denoise_fn(torch.cat([cond,torch.where(m,target,noisy)],1),g)
                loss=(p.float()-eps).square()[valid&~m].mean()
                rate=lr*(.2+.8*min(updates/10000,1))
            for group in opt.param_groups:group['lr']=rate
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1-cfg['ema'])
            losses.append(loss.detach())
            if j%100==0:print(name,factor,'epoch',ep,'batch',j,'loss',float(loss),'elapsed',round(time.monotonic()-start,1),flush=True)
        val=validation(ema,name,factor,cases)
        row=dict(epoch=ep,updates=len(losses),total_updates=updates,loss=float(torch.stack(losses).mean()),val=val,
                 saturation=float(torch.stack(sat).mean()) if sat else None,seconds=time.monotonic()-start)
        hist.append(row)
        if row['val']==min(x['val'] for x in hist):save(out/'best_ema.pt',dict(model=ema.state_dict(),epoch=ep,val=val,config=cfg))
        save(out/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),history=hist,rng=rng.get_state(),cuda_rng=torch.cuda.get_rng_state()))
        save(out/'history.json',hist);print('complete epoch',row,flush=True)
    best=min(hist,key=lambda r:r['val'])
    save(out/'stop.json',dict(epochs=epochs,total_updates=updates,best_epoch=best['epoch'],best_val=best['val'],checkpoint_sha256=sha256_file(out/'best_ema.pt')))

def evaluate(name,factor,split,reverse=False):
    import fcntl
    from delivery_cases import get_cases
    out=arm_dir(name,factor);stop=json.loads((out/'stop.json').read_text())
    ck=torch.load(out/'best_ema.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==stop['best_epoch'] and sha256_file(out/'best_ema.pt')==stop['checkpoint_sha256']
    model=load_model(name,factor).eval();model.load_state_dict(ck['model'])
    dest=out/split;dest.mkdir(exist_ok=True)
    cases=list(get_cases(split))
    if reverse:cases.reverse()
    def one(case,blocking):
        id=case['row']['id'];path=dest/(id+'.npz')
        if path.exists():return
        # Two GPUs may assist the frozen native ancestral sampler without duplicating a case.
        with (dest/(id+'.lock')).open('a') as fd:
            try:fcntl.flock(fd,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:return
            if path.exists():return
            y=torch.as_tensor(case['z'],device='cuda')[None,None]
            m=torch.as_tensor(case['m'],device='cuda')[None,None]
            if name=='swinir':
                p=sr_prediction(model,y,factor).cpu().numpy()[0];mask=np.zeros_like(case['m'])
            else:
                p=diff_prediction(model,y,m,case['seed']);mask=case['m']
            assert np.isfinite(p).all() and np.array_equal(p[:,mask],np.broadcast_to(case['z'][mask],p[:,mask].shape))
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,draws=p,reference=case['z'],mask=mask,quality=case['q']);tmp.replace(path)
            print('eval',name,factor,split,id,flush=True)
    for c in cases:one(c,False)
    for c in cases:one(c,True)
    assert all((dest/(c['row']['id']+'.npz')).is_file() for c in cases)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','eval']);p.add_argument('name',choices=['swinir','diffdem'])
    p.add_argument('--factor',type=int,default=0);p.add_argument('--epochs',type=int,default=36);p.add_argument('--batch',type=int,default=12)
    p.add_argument('--split',choices=['dev','calibration','test'],default='dev');p.add_argument('--reverse',action='store_true');a=p.parse_args()
    if a.action=='train':train(a.name,a.factor,a.epochs,a.batch)
    else:evaluate(a.name,a.factor,a.split,a.reverse)
