"""Matched Heightmapper-source JiT/CFM and JiT/CFM + transition adversarial training."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from data_module.manifest import sha256_file
from learning.mapzen_jit import ConditionalJiT,TransitionCritic,CHECKPOINT
from learning.product_flow import ProductFlow,conditions,prior_noise
from train_product_flow import observe
from prepare_mapzen_transfer import ROOT

OUT=Path('outputs/mapzen_jit_transfer_v1')


def coordinates(rows):
    return torch.tensor([[int(r['tile'].split('_')[1])*512+r['col'],
                          int(r['tile'].split('_')[2])*512+r['row']] for r in rows],device='cuda')


def etopo5():
    return torch.from_numpy(np.fromfile('data/raw/etopo5_global/ETOPO5.DAT',dtype='>i2').astype('float32').reshape(2160,4320)).cuda()


def background(xy,grid):
    px=(xy[:,:,None]+torch.arange(256,device='cuda')+.5)/32768.
    x=((360*px[:,0]-180)*12).remainder(4320)
    lat=torch.atan(torch.sinh(torch.pi*(1-2*px[:,1])))*(180/torch.pi)
    y=(90-lat)*12
    ix=x.floor().long()[:,None,:];iy=y.floor().long()[:,:,None]
    fx=(x-x.floor())[:,None,:];fy=(y-y.floor())[:,:,None]
    return ((1-fy)*torch.lerp(grid[iy,ix],grid[iy,(ix+1)%4320],fx)+
            fy*torch.lerp(grid[iy+1,ix],grid[iy+1,(ix+1)%4320],fx))[:,None]


def train_epoch(model,opt,critic,critic_opt,rng,z,xy,grid,batch,step,start):
    count=len(z)
    batches=0
    epoch_loss=torch.zeros((),device=z.device)
    for ix in torch.randperm(count,device='cuda',generator=rng).split(batch):
        target=z[ix,None].float()
        q=torch.ones_like(target,dtype=torch.bool)
        fine,m,present=observe(target,q,rng)
        c_real=background(xy[ix],grid)
        c_synth=F.interpolate(F.avg_pool2d(target,4),scale_factor=4,mode='bicubic',align_corners=False)
        coin=torch.rand(len(ix),1,1,1,device='cuda',generator=rng)
        c=torch.where(coin<.5,c_real,c_synth)
        features,base,scale=conditions(c,fine,m,present)
        r=(target-base)/scale
        t=torch.rand(len(ix),1,1,1,device='cuda',generator=rng)*.95
        n=prior_noise(target,rng)*(~m)
        x=n.lerp(r,t)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            endpoint=model(x,t,features)
            loss=(((endpoint-r)/(1-t)).square()*(~m)).sum()/(~m).sum().clamp_min(1)
            if critic:
                fraction=(.125/(1-t)).clamp(max=1)
                real=x.lerp(r,fraction)
                fake=x.lerp(endpoint*(~m),fraction)
                critic.requires_grad_(True)
                dr=critic(x,real,t,features,~m)
                df=critic(x,fake.detach(),t,features,~m)
                disc_loss=F.softplus(-dr).mean()+F.softplus(df).mean()
                critic_opt.zero_grad(set_to_none=True);disc_loss.backward();critic_opt.step()
                critic.requires_grad_(False)
                adv=F.softplus(-critic(x,fake,t,features,~m)).mean()
                loss=loss+.05*adv
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step()
        epoch_loss += loss.detach()
        batches += 1
        step+=1
        if step%100==0 or step==1:
            print(step,float(loss.detach()),time.monotonic()-start,flush=True)
    return step,epoch_loss.item()/batches


def run(args):
    out=OUT/args.arm
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1127)
    model=(ProductFlow('unet') if args.arm=='local' else ConditionalJiT()).cuda()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=6e-5,weight_decay=.01)
    critic=TransitionCritic().cuda() if args.arm=='adversarial' else None
    critic_opt=torch.optim.AdamW(critic.parameters(),lr=1e-4,betas=(.5,.99)) if critic else None
    rng=torch.Generator(device='cuda').manual_seed(1127)
    rows=[r for l in (ROOT/'crops.jsonl').open() if (r:=json.loads(l))['split']=='train']
    z=torch.from_numpy(np.load(ROOT/'train.npy',mmap_mode='c')).cuda()
    xy=coordinates(rows);grid=etopo5()
    count=len(z)
    assert count==len(rows)
    config=dict(arm=args.arm,source='random-local-unet' if args.arm=='local' else sha256_file(CHECKPOINT),epochs=args.epochs,batch=args.batch,
                training_crops=count,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                seed=1127,adjacent_dt=.125,adversarial_weight=.05 if critic else 0,synthetic_coarse_fraction=.5)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    start=time.monotonic();step=0
    for epoch in range(args.epochs):
        step,_=train_epoch(model,opt,critic,critic_opt,rng,z,xy,grid,args.batch,step,start)
        state={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
        torch.save(dict(params=state,epoch=epoch+1,step=step,critic=critic.state_dict() if critic else None,
                        optimizer=opt.state_dict(),critic_optimizer=critic_opt.state_dict() if critic else None,
                        rng=rng.get_state()),out/'latest.tmp')
        (out/'latest.tmp').replace(out/'latest.pt')
        print('saved',epoch+1,step,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('pure','adversarial','local'),required=True)
    p.add_argument('--epochs',default=1,type=int);p.add_argument('--batch',default=16,type=int)
    run(p.parse_args())
