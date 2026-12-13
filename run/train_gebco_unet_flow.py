"""Two-GPU training and source-only EMA selection on disjoint GEBCO groups."""
import copy
import json
import os
from pathlib import Path
import time

import numpy as np
import rasterio
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from rasterio.windows import Window

from data_module.product_pairs import BANK, SPATIAL
from learning.gebco_unet_flow import TerrainUNet, generate, observations, flow_noise
from oceanic_dual_grid_diagnostic import profiles
from train_product_flow import observe
from verify_product_flow import metrics

NOISE = os.environ.get('GEBCO_FLOW_NOISE', 'multiscale')
if NOISE not in ('iid','multiscale'): raise ValueError(NOISE)
OUT = Path('outputs/gebco_unet_flow_ema_v1' if NOISE=='multiscale' else 'outputs/gebco_unet_flow_iid_v1')
FORMAL = os.environ.get('GEBCO_FLOW_SIZE') == 'standard'
if FORMAL:
    if NOISE != 'iid': raise ValueError('The standard run uses iid Gaussian source noise')
    OUT = Path('outputs/gebco_unet_flow_standard_v1')
MODEL_ARGS = dict(widths=(32,64,128,256,384), prediction='velocity') if FORMAL else {}
PROTOCOL = dict(seed=1127, local_batch=24, ema=.995, lr=.0003, max_epochs=100, min_epochs=12,
                patience=10, min_delta=.0025, steps=32, factors=[4,8], loss='CFM only', fusion=.70, SR=.15, VF=.15)


def save(path, value):
    tmp = path.with_suffix('.tmp')
    if path.suffix == '.pt':
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def dev_cases():
    rows = [r for line in (SPATIAL/'references.jsonl').open() if (r:=json.loads(line))['split']=='dev']
    assert len(rows)==len({r['group_id'] for r in rows})==22
    band = np.ones((256,256),bool)
    band[:,80:176] = False
    for i,r in enumerate(rows):
        def load(key):
            with rasterio.open(SPATIAL/r['files'][key]['path']) as ds:
                w=Window(128,128,256,256)
                return ds.read(1,window=w), ds.window_transform(w), ds.crs
        z,transform,crs=load('elevation')
        q=load('quality')[0].astype(bool)
        m=q & band
        lanes=profiles(z,q,~band,1,r['dx_m'])
        yield dict(row=r,z=z,q=q,m=m,lanes=lanes,transform=transform,crs=crs,seed=61127+i)


def setup_case(case, factor, draws=1):
    def tensor(a):
        return torch.as_tensor(a,device='cuda')[None,None].expand(draws,-1,-1,-1)
    z=tensor(case['z'])
    mask=tensor(case['m'])
    features,base,scale,c=observations(z,torch.where(mask,z,torch.nan),mask,torch.ones_like(mask[:,:,:1,:1]),factor)
    # Independent seeded draws keep the first sample identical at any ensemble size.
    noises=[flow_noise(base[:1],torch.Generator(device='cuda').manual_seed(case['seed']+10000*i),NOISE) for i in range(draws)]
    return features,base,scale,mask,torch.cat(noises),c


def measure(case, pred):
    r=case['row']
    return metrics(pred,case['z'],case['q'],case['m'],r['dx_m'],r['dy_m'],case['lanes'],r['flat_candidate'])


@torch.inference_mode()
def validate(model, cases, factor):
    rows=[]
    for case in cases:
        f,b,s,m,n,_=setup_case(case, factor)
        a=generate(model,f,b,s,m,n,PROTOCOL['steps'])[0,0].cpu().numpy()
        assert np.isfinite(a).all() and np.array_equal(a[case['m']],case['z'][case['m']])
        rows.append((measure(case,a),measure(case,b[0,0].cpu().numpy())))
    names=('rmse_m','normal_native_deg','peak_offset_m')
    return {k:float(np.mean([a[k] for a,b in rows if k in a])/np.mean([b[k] for a,b in rows if k in a])) for k in names}


def train():
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    assert dist.get_world_size()==2
    OUT.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(PROTOCOL['seed'])
    model=TerrainUNet(**MODEL_ARGS).to(device='cuda',memory_format=torch.channels_last)
    assert all(p.requires_grad for p in model.parameters())
    ddp=DistributedDataParallel(model,device_ids=[rank],gradient_as_bucket_view=True)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=PROTOCOL['lr'],weight_decay=.01,fused=True)
    generator=torch.Generator(device='cuda').manual_seed(PROTOCOL['seed']+rank)
    z=torch.from_numpy(np.load(BANK/'elevation_m.npy',mmap_mode='c')).cuda()
    q=torch.from_numpy(np.load(BANK/'quality_tid11.npy',mmap_mode='c')).cuda()
    assert z.shape==q.shape==(12480,256,256)
    cases=list(dev_cases())
    state=dict(epoch=0,step=0,best=None,anchor=None,stale=0,history=[])
    if (OUT/'latest.pt').exists():
        ck=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt']); generator.set_state(ck['rng'][rank]);state=ck['state']
    if rank==0:
        save(OUT/'protocol.json',dict(**PROTOCOL,model_args=MODEL_ARGS,noise=NOISE,trainable=sum(p.numel() for p in model.parameters()),groups=119,
             development_groups=22,training_windows=len(z),global_batch=PROTOCOL['local_batch']*2,
             reference=str(BANK),data_sha256=json.loads((BANK/'audit.json').read_text())['files'],
             validation='96 px gap; first generated sample; mean of six group-mean/base ratios for RMSE, normal, peak position on both scales'))
    pmodel=list(model.parameters()); pema=list(ema.parameters())
    start=time.monotonic()
    while state['epoch']<PROTOCOL['max_epochs'] and not (state['epoch']>=PROTOCOL['min_epochs'] and state['stale']>=PROTOCOL['patience']):
        epoch=state['epoch']+1
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(1127+epoch))[rank::2].cuda()
        running=torch.zeros((),device='cuda')
        for j,ix in enumerate(order.split(PROTOCOL['local_batch'])):
            y=z[ix,None]; valid=q[ix,None]
            fine,m,present=observe(y,valid,generator)
            # Balance the scales at every global update; both cards see both scales.
            factor=4 if (rank+j+epoch)%2==0 else 8
            f,b,s,_=observations(y,fine,m,present,factor)
            residual=torch.where(valid,(y-b)/s,0.)
            if NOISE=='iid' and not FORMAL:
                other=torch.Generator(device='cuda')
                other.set_state(generator.get_state())
                noise=flow_noise(b,other,NOISE)
                flow_noise(b,generator,'multiscale')
            else:
                noise=flow_noise(b,generator,NOISE)*(~m)
            t=torch.rand(len(ix),1,1,1,device='cuda',generator=generator)*(1. if FORMAL else .95)
            x=noise.lerp(residual,t)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=ddp(x,t,f)
            eligible=valid & ~m
            error=(pred-(residual-noise)).square() if FORMAL else ((pred-residual)/(1-t)).square()
            loss=(error*eligible).sum()/eligible.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad(): torch._foreach_lerp_(pema,pmodel,1-PROTOCOL['ema'])
            running+=loss.detach()
            state['step']+=1
            if rank==0 and j%100==0: print('train',epoch,j,round(loss.item(),5),round(time.monotonic()-start,1),flush=True)
        dist.all_reduce(running)
        ratios=validate(ema,cases,PROTOCOL['factors'][rank])
        data=[None,None]
        dist.all_gather_object(data,(ratios,generator.get_state().cpu()))
        score=float(np.mean([list(v[0].values()) for v in data]))
        best=state['best'] is None or score<state['best']
        if best: state['best']=score; state['best_epoch']=epoch
        improved=state['anchor'] is None or score<state['anchor']-PROTOCOL['min_delta']
        if improved: state['anchor']=score
        state['stale']=0 if improved else state['stale']+1
        if state['stale'] in (4,8):
            for g in opt.param_groups:g['lr']=max(PROTOCOL['lr']/16,g['lr']*.5)
        state['epoch']=epoch
        state['history'].append(dict(epoch=epoch,step=state['step'],score=score,loss=running.item()/(2*(j+1)),
                              ratios=[a[0] for a in data],lr=opt.param_groups[0]['lr'],stale=state['stale']))
        if rank==0:
            if best: save(OUT/'best_ema.pt',dict(model=ema.state_dict(),epoch=epoch,score=score,noise=NOISE,model_args=MODEL_ARGS))
            save(OUT/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),state=state,rng=[a[1] for a in data]))
            save(OUT/'history.json',state['history'])
            print('epoch',epoch,'score',round(score,5),'best',state['best_epoch'],'stale',state['stale'],flush=True)
        dist.barrier()
    if rank==0: save(OUT/'stop.json',{k:v for k,v in state.items() if k!='history'} | {'reason':'patience' if state['stale']>=PROTOCOL['patience'] else 'max_epochs'})
    dist.destroy_process_group()


if __name__=='__main__': train()
