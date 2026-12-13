"""Export a complete selected model, or predict a 256x256 georeferenced elevation tile."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import torch

from data_module.manifest import sha256_file
from learning.mapzen_jit import ConditionalJiT,CHECKPOINT
from learning.product_flow import sample


def export(arm_dir):
    stop=json.loads((arm_dir/'stop.json').read_text())
    config=json.loads((arm_dir/'config.json').read_text())
    assert stop['best_sha256']==sha256_file(arm_dir/'best.pt')
    assert config['base_sha256']==sha256_file(CHECKPOINT)
    model=ConditionalJiT()
    best=torch.load(arm_dir/'best.pt',map_location='cpu',weights_only=True)
    assert best['epoch']==stop['best_epoch']
    assert set(best['params'])=={k for k,p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(best['params'],strict=False)
    weight=arm_dir/'model.pt'
    temp=arm_dir/'model.pt.tmp'
    torch.save(dict(model=model.state_dict(),arm=config['arm'],epoch=best['epoch'],
                    selected_checkpoint=stop['best_sha256']),temp)
    os.replace(temp,weight)
    (arm_dir/'model.sha256').write_text(sha256_file(weight)+'  model.pt\n')


def field(ds):
    if ds.count!=1 or ds.crs is None:raise ValueError('Expected single-band georeferenced elevations in metres.')
    return ds.read(1,masked=True).astype('float32').filled(np.nan)


def read_inputs(coarse_path,fine_path,template_path,mask_path=None):
    if fine_path is None and coarse_path is None:raise ValueError('A fine or coarse observation is required.')
    target=template_path or fine_path
    if not target:raise ValueError('Supply a target-grid template for coarse-only super-resolution.')
    with rasterio.open(target) as grid:
        shape=grid.shape;transform=grid.transform;crs=grid.crs
    if shape!=(256,256) or crs is None:raise ValueError('The target must be a 256x256 georeferenced tile.')
    def assert_grid(d):
        if d.shape!=shape or d.transform!=transform or d.crs!=crs:
            raise ValueError('Fine observations and explicit mask must match the target grid exactly.')
    fine=np.full(shape,np.nan,np.float32)
    if fine_path:
        with rasterio.open(fine_path) as d:
            assert_grid(d);fine=field(d)
    valid=np.isfinite(fine)
    if mask_path:
        if not fine_path:raise ValueError('A fine observation is required with a fine mask.')
        with rasterio.open(mask_path) as d:
            assert_grid(d)
            m=d.read(1,masked=True).filled(0)
        valid &= (m!=0)&np.isfinite(m)
        fine[~valid]=np.nan
    if not coarse_path and not valid.any():raise ValueError('No valid input heights.')
    coarse=np.zeros(shape,np.float32)
    if coarse_path:
        with rasterio.open(coarse_path) as d:
            src=field(d)
            if (d.shape,d.transform,d.crs)==(shape,transform,crs):
                coarse=src
            else:
                reproject(src,coarse,src_transform=d.transform,src_crs=d.crs,
                          dst_transform=transform,dst_crs=crs,src_nodata=np.nan,dst_nodata=np.nan,
                          resampling=Resampling.bilinear)
            if not np.isfinite(coarse).all():raise ValueError('Coarse field must cover the target tile.')
    return coarse,fine,valid,transform,crs


@torch.inference_mode()
def restore(args):
    if args.draws<2 or args.steps<1:raise ValueError('Use at least two draws for sample SD and at least one solver step.')
    c,f,m,tr,crs=read_inputs(args.coarse,args.fine,args.template,args.mask)
    model=ConditionalJiT(base_checkpoint=None).cuda().eval()
    payload=torch.load(args.model,mmap=True,map_location='cpu',weights_only=True)
    model.load_state_dict(payload['model'],strict=True)
    def batch(a):
        return torch.tensor(a,device='cuda')[None,None].expand(args.draws,-1,-1,-1)
    present=torch.tensor(bool(args.coarse),device='cuda').reshape(1,1,1,1)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        sims,_=sample(model,batch(c),batch(f),batch(m),present,args.seed,args.steps)
    samples=sims[:,0].cpu().numpy()
    if not np.isfinite(samples).all() or not np.all(samples[:,m]==f[m]):raise ValueError('Invalid generation.')
    mean=samples.mean(0);sd=samples.std(0,ddof=1)
    mean[m]=f[m];sd[m]=0.
    args.out.mkdir(parents=True,exist_ok=False)
    for name,h in [('draw',samples[0]),('mean',mean),('sigma',sd)]:
        with rasterio.open(args.out/f'{name}.tif','w',driver='GTiff',width=256,height=256,count=1,
                           dtype='float32',crs=crs,transform=tr,nodata=np.nan,compress='deflate') as dst:
            dst.write(h,1);dst.set_band_unit(1,'m')
    (args.out/'inference.json').write_text(json.dumps(dict(arm=payload['arm'],epoch=payload['epoch'],
            model_sha256=sha256_file(args.model),seed=args.seed,draws=args.draws,steps=args.steps,
            observed_pixels=int(m.sum()),has_coarse=bool(args.coarse)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest='operation',required=True)
    ex=commands.add_parser('export');ex.add_argument('arm_dir',type=Path)
    pred=commands.add_parser('predict')
    for name in ['coarse','fine','template','mask','model','out']:
        pred.add_argument('--'+name,type=Path,required=name in ('model','out'))
    pred.add_argument('--seed',type=int,default=61127);pred.add_argument('--draws',type=int,default=16)
    pred.add_argument('--steps',type=int,default=8)
    args=parser.parse_args()
    if args.operation=='export':export(args.arm_dir)
    else:restore(args)
