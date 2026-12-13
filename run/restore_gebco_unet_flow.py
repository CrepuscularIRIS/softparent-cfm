"""Apply a selected convolutional EMA to coarse and/or fine georeferenced observations."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from affine import Affine

from data_module.manifest import sha256_file
import rasterio
from learning.gebco_unet_flow import TerrainUNet, generate, prepare_inputs, flow_noise, regress
from restore_mapzen_tiff import read_inputs, field
from train_gebco_unet_flow import OUT, save


def write_map(path,array,transform,crs):
    with rasterio.open(path,'w',driver='GTiff',width=array.shape[1],height=array.shape[0],count=1,dtype='float32',
                       transform=transform,crs=crs,nodata=np.nan,compress='deflate') as dst:
        dst.write(array,1)
        dst.set_band_unit(1,'m')


@torch.inference_mode()
def predict(args):
    c,f,m,transform,crs=read_inputs(args.coarse,args.fine,args.template,args.mask)
    if args.coarse:
        with rasterio.open(args.coarse) as ds:
            if ds.shape != (256,256) or ds.transform != transform or ds.crs != crs:
                native=256//args.factor
                if (ds.shape!=(native,native) or ds.crs!=crs or
                        not ds.transform.almost_equals(transform*Affine.scale(args.factor))):
                    raise ValueError('Supply a registered native coarse tile or prealign it to the target grid.')
                low=torch.as_tensor(field(ds),device='cuda')[None,None]
                if not torch.isfinite(low).all(): raise ValueError('Native coarse grid must cover the tile.')
                c=F.interpolate(low,size=(256,256),mode='bicubic',align_corners=False)[0,0].cpu().numpy()
    state=torch.load(args.model,map_location='cpu',weights_only=True)
    model=TerrainUNet(**state.get('model_args',{})).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(state['model'])
    def tensor(a):return torch.as_tensor(a,device='cuda')[None,None]
    mask=tensor(m)
    features,base,scale=prepare_inputs(tensor(c),tensor(f),mask,torch.full_like(mask[:,:,:1,:1],bool(args.coarse)),args.factor)
    deterministic=state.get('arm')=='regression'
    if deterministic and args.draws!=1:
        raise ValueError('Use --draws 1 for the deterministic regression checkpoint.')
    draws=[regress(model,features,base,scale,mask)[0,0].cpu().numpy()] if deterministic else []
    for i in range(0 if deterministic else args.draws):
        noise=flow_noise(base,torch.Generator(device='cuda').manual_seed(args.seed+10000*i),state.get('noise','multiscale'))
        draws.append(generate(model,features,base,scale,mask,noise,32)[0,0].cpu().numpy())
    arr=np.stack(draws)
    assert np.isfinite(arr).all() and (arr[:,m]==f[m]).all()
    args.out.mkdir(parents=True,exist_ok=False)
    write_map(args.out/'draw.tif',arr[0],transform,crs)
    if len(arr)>1:
        mu=arr.mean(0);sd=arr.std(0,ddof=1)
        mu[m]=f[m];sd[m]=0.
        write_map(args.out/'mean.tif',mu,transform,crs)
        write_map(args.out/'sigma.tif',sd,transform,crs)
    save(args.out/'inference.json',dict(checkpoint_sha256=sha256_file(args.model),epoch=state['epoch'],factor=args.factor,
                                       seed=None if deterministic else args.seed,steps=1 if deterministic else 32,draws=args.draws))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    for key in ('coarse','fine','template','mask','out'):
        p.add_argument('--'+key,type=Path,required=key=='out')
    p.add_argument('--factor',type=int,choices=[4,8],required=True)
    p.add_argument('--draws',type=int,default=1)
    p.add_argument('--seed',type=int,default=61127)
    args=p.parse_args()
    if args.draws<1:p.error('at least one draw is required')
    predict(args)
