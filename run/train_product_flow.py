"""Train one formal cross-product input arm. Run from VF-Destriping with PYTHONPATH=src."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data_module.product_pairs import BANK,PAIRS,coarse_field
from learning.product_flow import ProductFlow,conditions,prior_noise


def observe(z,q,rng):
    shape=(len(z),1,1,1)
    def uniform():
        return torch.rand(shape,device=z.device,generator=rng)
    coords=torch.arange(256,device=z.device)-127.5
    angle=uniform()*np.pi
    across=torch.cos(angle)*coords.view(1,1,-1,1)+torch.sin(angle)*coords
    band=(across-(uniform()-.5)*48).abs()>(24+uniform()*32)
    tracks=(across+uniform()*70).remainder(60+uniform()*42)<(9+uniform()*17)
    coverage=torch.where(uniform()<.5,band,tracks)
    mode=uniform()
    mask=q & coverage & (mode>=.15)
    return torch.where(mask,z,torch.nan),mask,mode<.85


def train(args):
    out=args.out/args.arch
    out.mkdir(parents=True,exist_ok=False)
    model=ProductFlow(args.arch).cuda().to(memory_format=torch.channels_last)
    rng=torch.Generator(device='cuda').manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00008)
    first=1
    if args.resume:
        ck=torch.load(args.resume,weights_only=True,map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        rng.set_state(ck['rng'])
        first=ck['epoch']+1
        if args.epochs<first:
            raise ValueError('Total epoch budget must exceed the checkpoint epoch')
        # Keep the last learning rate from the completed first schedule.
        for g in opt.param_groups:g['initial_lr']=g['lr']
        scheduler=torch.optim.lr_scheduler.ConstantLR(opt,factor=1.,total_iters=args.epochs-first+1)
    z=torch.from_numpy(np.load(BANK/'elevation_m.npy',mmap_mode='c')).cuda()
    q=torch.from_numpy(np.load(BANK/'quality_tid11.npy',mmap_mode='c')).cuda()
    with np.load(PAIRS/'train.npz') as pair:
        nodes=torch.from_numpy(pair['nodes']).cuda()
        offsets=torch.from_numpy(pair['offset']).cuda()
    assert len(z)==len(nodes)==12480
    config=dict(arch=args.arch,params=sum(p.numel() for p in model.parameters()),epochs=args.epochs,
                batch=args.batch,seed=args.seed,source=json.loads((PAIRS/'audit.json').read_text()),
                start_epoch=first,resume=str(args.resume) if args.resume else None,fusion=.70,VF=.15,SR=.15,init='random',loss='CFM velocity MSE',
                time_sampling='uniform [0,0.95)',noise='multiscale Gaussian',geometry_loss=False)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    start=time.monotonic()
    for epoch in range(first,args.epochs+1):
        running=torch.zeros((),device='cuda')
        for j,ix in enumerate(torch.randperm(len(z),device='cuda',generator=rng).split(args.batch)):
            target=z[ix,None]; quality=q[ix,None]
            c=coarse_field(nodes[ix],offsets[ix])
            fine,mask,present=observe(target,quality,rng)
            features,base,scale=conditions(c,fine,mask,present)
            residual=(target-base)/scale
            noise=prior_noise(base,rng)*(~mask)
            t=torch.rand(len(ix),1,1,1,device='cuda',generator=rng)*.95
            x=noise.lerp(residual,t)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(x,t,features)
            # (v_pred - v_target) = (endpoint_pred - endpoint_target) / (1-t).
            error=(pred.float()-residual)/(1-t)
            valid=quality & ~mask
            loss=(error.square()*valid).sum()/valid.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step();running+=loss.detach()
            if j%100==0:print(epoch,j,loss.item(),time.monotonic()-start,flush=True)
        scheduler.step()
        record=dict(epoch=epoch,loss=running.item()/(j+1),seconds=time.monotonic()-start)
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),schedule=scheduler.state_dict(),
                        rng=rng.get_state(),**record),out/'checkpoint.tmp')
        (out/'checkpoint.tmp').replace(out/'latest.pt')
        with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print(record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arch',choices=['unet','global'],required=True)
    p.add_argument('--out',type=Path,default=Path('outputs/etopo5_flow_v1'))
    p.add_argument('--epochs',type=int,default=4)
    p.add_argument('--resume',type=Path)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--seed',type=int,default=1127)
    args=p.parse_args();torch.manual_seed(args.seed);train(args)
