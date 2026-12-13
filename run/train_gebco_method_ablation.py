"""Matched single-card replicas of the standard two-shard GEBCO experiment."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data_module.manifest import sha256_file
from learning.gebco_unet_flow import TerrainUNet, generate, observations, regress
from train_gebco_unet_flow import BANK, dev_cases, measure, save, setup_case
from train_product_flow import observe

BASELINE=Path('outputs/gebco_unet_flow_standard_v1')
OUT=Path('outputs/gebco_method_ablation_v1')
LAMBDA_NORMAL=1.0


def normal_loss(height, target, quality, missing, spacing):
    losses=[]
    for stride in (1,4):
        pool=lambda a: F.avg_pool2d(a,stride) if stride!=1 else a
        good=pool(quality.float())==1
        eligible=(pool(missing.float())>0)[:,:,1:-1,1:-1]
        eligible=eligible & good[:,:,1:-1,1:-1] & good[:,:,1:-1,:-2] & good[:,:,1:-1,2:] & good[:,:,:-2,1:-1] & good[:,:,2:,1:-1]
        def normal(a):
            a=pool(a)
            gx=(a[:,:,1:-1,2:]-a[:,:,1:-1,:-2])/(2*stride*spacing[:,0,None,None,None])
            gy=(a[:,:,2:,1:-1]-a[:,:,:-2,1:-1])/(2*stride*spacing[:,1,None,None,None])
            return F.normalize(torch.cat((-gx,-gy,torch.ones_like(gx)),1),dim=1)
        # Half the squared distance of unit normals equals one minus their dot product.
        error=(normal(height)-normal(target)).square().sum(1,keepdim=True)*.5
        losses.append((error*eligible).sum()/eligible.sum().clamp_min(1))
    return sum(losses)/len(losses)


@torch.inference_mode()
def validate(model, cases, arm):
    ratios=[]
    for factor in (4,8):
        rows=[]
        for case in cases:
            f,b,s,m,n,_=setup_case(case,factor)
            a=regress(model,f,b,s,m) if arm=='regression' else generate(model,f,b,s,m,n,32)
            pred=a[0,0].cpu().numpy()
            assert np.isfinite(pred).all() and np.array_equal(pred[case['m']],case['z'][case['m']])
            rows.append((measure(case,pred),measure(case,b[0,0].cpu().numpy())))
        ratios.append({k:float(np.mean([x[k] for x,y in rows if k in x])/np.mean([y[k] for x,y in rows if k in x]))
                       for k in ('rmse_m','normal_native_deg','peak_offset_m')})
    return ratios


def train(arm):
    import train_gebco_unet_flow as original
    if original.NOISE!='iid': raise ValueError('Set GEBCO_FLOW_NOISE=iid')
    dst=OUT/arm
    dst.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((BASELINE/'protocol.json').read_text())
    schedule=json.loads((BASELINE/'history.json').read_text())
    stop=json.loads((BASELINE/'stop.json').read_text())
    assert len(schedule)==stop['epoch']==36 and stop['step']==9360
    for k,digest in cfg['data_sha256'].items(): assert sha256_file(BANK/k)==digest
    config=dict(arm=arm,baseline_config=cfg,budget=stop['step'],epochs=stop['epoch'],grad_accumulation='2 x 24',
                lr_used_each_epoch=[cfg['lr']]+[row['lr'] for row in schedule[:-1]],
                objective='masked normalized residual MSE' if arm=='regression' else 'velocity MSE plus physical endpoint normal loss',
                normal_scales=[1,4] if arm=='normal' else [],lambda_normal=LAMBDA_NORMAL if arm=='normal' else 0.,
                baseline_sha256=sha256_file(BASELINE/'best_ema.pt'))
    if (dst/'protocol.json').exists(): assert json.loads((dst/'protocol.json').read_text())==config
    save(dst/'protocol.json',config)
    torch.manual_seed(cfg['seed'])
    model=TerrainUNet(**cfg['model_args']).to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    pmodel=list(model.parameters());pema=list(ema.parameters())
    opt=torch.optim.AdamW(pmodel,lr=cfg['lr'],weight_decay=.01,fused=True)
    gens=[torch.Generator(device='cuda').manual_seed(cfg['seed']+rank) for rank in range(2)]
    z=torch.from_numpy(np.load(BANK/'elevation_m.npy',mmap_mode='c')).cuda()
    q=torch.from_numpy(np.load(BANK/'quality_tid11.npy',mmap_mode='c')).cuda()
    rows=[json.loads(l) for l in (BANK/'references.jsonl').open()]
    assert len(rows)==len(z)==12480 and all(i==r['index'] and r['split']=='train' for i,r in enumerate(rows))
    spacing=torch.tensor([[r['dx_m'],r['dy_m']] for r in rows],device='cuda')
    cases=list(dev_cases());hist=[]
    if (dst/'latest.pt').exists():
        ck=torch.load(dst/'latest.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema']);opt.load_state_dict(ck['opt'])
        hist=ck['history']
        for g,s in zip(gens,ck['rng']): g.set_state(s)
        del ck
    start=time.monotonic()
    for epoch in range(len(hist)+1,stop['epoch']+1):
        lr=config['lr_used_each_epoch'][epoch-1]
        for group in opt.param_groups: group['lr']=lr
        order=torch.randperm(len(z),generator=torch.Generator().manual_seed(cfg['seed']+epoch)).cuda()
        tot=torch.zeros(2,device='cuda')
        for j,indices in enumerate(order.split(cfg['global_batch'])):
            opt.zero_grad(set_to_none=True)
            for rank,rng in enumerate(gens):
                ix=indices[rank::2]
                y=z[ix,None]; valid=q[ix,None]
                fine,m,present=observe(y,valid,rng)
                factor=4 if (rank+j+epoch)%2==0 else 8
                f,b,s,_=observations(y,fine,m,present,factor)
                residual=torch.where(valid,(y-b)/s,0.)
                # Consume both generator streams even for regression to match every subsequent mask.
                noise=torch.randn(b.shape,device='cuda',generator=rng)*(~m)
                t=torch.rand(len(ix),1,1,1,device='cuda',generator=rng)
                if arm=='normal':
                    x=noise.lerp(residual,t)
                    with torch.autocast('cuda',dtype=torch.bfloat16): pred=model(x,t,f)
                    sq=(pred-(residual-noise)).square()
                    endpoint=torch.where(m,b,b+s*(x+(1-t)*pred))
                    geo=normal_loss(endpoint,y,valid,~m,spacing[ix])
                else:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        pred=model(torch.zeros_like(b),torch.zeros_like(t),f)
                    sq=(pred-residual).square()
                    geo=sq.new_zeros(())
                support=valid & ~m
                main=(sq*support).sum()/support.sum().clamp_min(1)
                ((main+LAMBDA_NORMAL*geo)/2).backward()
                tot+=torch.stack((main.detach(),geo.detach()))
            torch.nn.utils.clip_grad_norm_(pmodel,2.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():torch._foreach_lerp_(pema,pmodel,1-cfg['ema'])
            if j%100==0:print('train',arm,epoch,j,round(time.monotonic()-start,1),flush=True)
        ratios=validate(ema,cases,arm)
        score=float(np.mean([list(a.values()) for a in ratios]))
        record=dict(epoch=epoch,step=epoch*(j+1),score=score,ratios=ratios,lr=lr,
                    loss_terms=(tot/(2*(j+1))).tolist())
        if not hist or score<min(r['score'] for r in hist):
            save(dst/'best_ema.pt',dict(epoch=epoch,model=ema.state_dict(),model_args=cfg['model_args'],
                                       arm=arm,noise='iid',score=score))
        hist.append(record)
        save(dst/'latest.pt',dict(model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                                  history=hist,rng=[g.get_state() for g in gens]))
        save(dst/'history.json',hist)
        print('epoch',epoch,'score',round(score,5),'best',min(hist,key=lambda r:r['score'])['epoch'],flush=True)
    best=min(hist,key=lambda r:r['score'])
    save(dst/'stop.json',dict(epoch=len(hist),step=hist[-1]['step'],best_epoch=best['epoch'],
                              best_score=best['score'],reason='matched frozen baseline budget'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['normal','regression'])
    train(p.parse_args().arm)
