"""Continue both matched JiT arms and select weights on source-domain development only."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data_module.manifest import sha256_file
from evaluate_mapzen_jit import BAND,transfer_rows
from learning.mapzen_jit import ConditionalJiT,TransitionCritic,CHECKPOINT
from learning.product_flow import sample
from oceanic_dual_grid_diagnostic import profiles
from train_mapzen_jit import ROOT,OUT,coordinates,background,etopo5,train_epoch
from verify_product_flow import metrics

DEST=Path('outputs/mapzen_jit_earlystop_v1')
POLICY=dict(max_epoch=200,min_epoch=12,patience=10,min_delta=.0025,decay_after=[4,8],
            lr_decay=.5,min_lr_fraction=.0625,dev_groups=16,draws=4,ode_steps=8,
            modes=['fusion_x4','fusion_product'],seed_base=71127,
            components=['mean4_gap_rmse_m','first_draw_normal_native_deg','first_draw_peak_offset_m'],
            normalization='each metric group mean / same mode deterministic base metric group mean; equal weights')

def atomic_json(path,value):
    temp=path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)


def atomic_save(path,obj):
    temp=path.with_suffix('.pt.tmp')
    torch.save(obj,temp);os.replace(temp,path)


def dev_cases():
    cases=[]
    for i,(rid,z,q,product,dx,dy,_,_) in enumerate(transfer_rows('dev')):
        zz=torch.tensor(z,device='cuda')[None,None]
        m=q&BAND
        mask=torch.tensor(m.copy(),device='cuda')[None,None]
        fine=torch.where(mask,zz,torch.nan)
        synth=F.interpolate(F.avg_pool2d(zz,4),scale_factor=4,mode='bicubic',align_corners=False)
        lanes=profiles(z,q,~BAND,1,dx)
        cases.append((rid,z,q,m,mask,fine,(synth,torch.tensor(product,device='cuda')[None,None]),dx,dy,lanes))
    if len(cases)!=16:
        raise ValueError('expected one tile from each of 16 source development groups')
    return cases


@torch.no_grad()
def validate(model,cases):
    model.eval()
    parts=[[],[]]
    for i,(_,z,q,m,mask,fine,coarse,dx,dy,lanes) in enumerate(cases):
        for j,c in enumerate(coarse):
            def batch(t):return t.expand(POLICY['draws'],-1,-1,-1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred,b=sample(model,batch(c),batch(fine),batch(mask),torch.ones_like(mask[:,:,:1,:1]),
                              POLICY['seed_base']+i,steps=POLICY['ode_steps'])
            arr=pred[:,0].float().cpu().numpy();base=b[0,0].float().cpu().numpy()
            assert np.isfinite(arr).all() and np.all(arr[:,m]==z[m])
            point=arr.mean(0); hole=q&~m
            single=metrics(arr[0],z,q,m,dx,dy,lanes,False)
            anchor=metrics(base,z,q,m,dx,dy,lanes,False)
            keys=('normal_native_deg','peak_offset_m')
            parts[j].append(([np.sqrt(np.mean((point[hole]-z[hole])**2))]+[single.get(k,np.nan) for k in keys],
                             [anchor['rmse_m']]+[anchor.get(k,np.nan) for k in keys]))
    details={}
    for name,records in zip(POLICY['modes'],parts):
        a,b=np.nanmean(np.array(records),axis=0)
        if np.any(b<=0) or not np.isfinite(a/b).all():raise ValueError('invalid validation metrics')
        details[name]=dict(value=a.tolist(),anchor=b.tolist(),ratios=(a/b).tolist())
    score=float(np.mean([d['ratios'] for d in details.values()]))
    model.train()
    return score,details


def train(arm):
    dest=DEST/arm;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'stop.json').exists():return
    seed=1127;torch.manual_seed(seed)
    model=ConditionalJiT().cuda()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=6e-5,weight_decay=.01)
    critic=TransitionCritic().cuda() if arm=='adversarial' else None
    dop=torch.optim.AdamW(critic.parameters(),lr=1e-4,betas=(.5,.99)) if critic else None
    latest=dest/'latest.pt'
    parent=OUT/arm/'latest.pt'
    cfg=dict(arm=arm,protocol=POLICY,parent_sha256=sha256_file(parent),base_sha256=sha256_file(CHECKPOINT),
             manifest_sha256=sha256_file(ROOT/'crops.jsonl'),batch=16,seed=seed)
    if (dest/'config.json').exists():
        assert json.loads((dest/'config.json').read_text())==cfg
    else:atomic_json(dest/'config.json',cfg)
    ck=torch.load(latest if latest.exists() else parent,map_location='cpu',weights_only=True)
    assert set(ck['params'])=={k for k,p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(ck['params'],strict=False);opt.load_state_dict(ck['optimizer'])
    if critic:
        critic.load_state_dict(ck['critic']);dop.load_state_dict(ck['critic_optimizer'])
    rng=torch.Generator(device='cuda');rng.set_state(ck['rng'])
    epoch=ck['epoch'];step=ck['step'];history=ck.get('history',[])
    del ck
    rows=[r for l in (ROOT/'crops.jsonl').open() if (r:=json.loads(l))['split']=='train']
    z=torch.from_numpy(np.load(ROOT/'train.npy',mmap_mode='c')).cuda()
    assert len(z)==len(rows)==12480
    xy=coordinates(rows);grid=etopo5();cases=dev_cases();start=time.monotonic()
    if not history:
        score,details=validate(model,cases)
        history.append(dict(epoch=epoch,step=step,score=score,components=details,anchor=score,stale=0,best_epoch=epoch))
        atomic_save(dest/'best.pt',dict(params={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},
                                      epoch=epoch,step=step,score=score))
        atomic_json(dest/'history.json',history)
    while epoch<POLICY['max_epoch'] and not (epoch>=POLICY['min_epoch'] and history[-1]['stale']>=POLICY['patience']):
        lr=opt.param_groups[0]['lr']
        step,loss=train_epoch(model,opt,critic,dop,rng,z,xy,grid,16,step,start)
        epoch+=1;score,details=validate(model,cases);previous=history[-1]
        improved=score<previous['anchor']-POLICY['min_delta']
        stale=0 if improved else previous['stale']+1
        anchor=score if improved else previous['anchor']
        best_epoch=previous['best_epoch']
        params={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
        if score<min(h['score'] for h in history):
            best_epoch=epoch
            atomic_save(dest/'best.pt',dict(params=params,epoch=epoch,step=step,score=score))
        if stale in POLICY['decay_after']:
            for optimizer,initial in ((opt,6e-5),(dop,1e-4)):
                if optimizer:
                    for g in optimizer.param_groups:g['lr']=max(initial*POLICY['min_lr_fraction'],g['lr']*POLICY['lr_decay'])
        history.append(dict(epoch=epoch,step=step,loss=loss,score=score,components=details,lr=lr,
                            anchor=anchor,stale=stale,best_epoch=best_epoch,session_seconds=time.monotonic()-start))
        atomic_save(latest,dict(params=params,epoch=epoch,step=step,history=history,rng=rng.get_state(),
                                optimizer=opt.state_dict(),critic=critic.state_dict() if critic else None,
                                critic_optimizer=dop.state_dict() if dop else None))
        atomic_json(dest/'history.json',history)
        print(f'epoch={epoch} updates={step} score={score:.5f} best={best_epoch} stale={stale}',flush=True)
    reason='patience' if history[-1]['stale']>=POLICY['patience'] else 'max_epoch'
    best=min(history,key=lambda h:h['score'])
    saved=torch.load(dest/'best.pt',map_location='cpu',weights_only=True)
    assert saved['epoch']==best['epoch'] and saved['score']==best['score']
    atomic_json(dest/'stop.json',dict(reason=reason,last_epoch=epoch,total_updates=step,best_epoch=best['epoch'],
                                     best_score=best['score'],best_sha256=sha256_file(dest/'best.pt')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=['pure','adversarial']);train(p.parse_args().arm)
