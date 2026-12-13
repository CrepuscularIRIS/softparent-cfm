"""Generate georeferenced outputs before measuring them; select examples by frozen IDs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
import torch

from data_module.product_pairs import PAIRS,SPATIAL,coarse_field
from learning.product_flow import ProductFlow,sample
from oceanic_dual_grid_diagnostic import write_tif

RUN=Path('outputs/etopo5_flow_v1')
TEMPLATES=('mid_atlantic_ridge','open_ocean')


def geo_masks():
    masks={}
    for key in TEMPLATES:
        path=Path('data/bathymetry_pilot_v0')/key/'topo-mask.tif'
        with rasterio.open(path) as d:
            a=d.read(1,out_shape=(256,256),masked=True,resampling=Resampling.nearest)
        masks[key]=np.isfinite(a.filled(np.nan)) & (a.filled(np.nan)<0)
    return masks


def relief(h,dx,dy):
    gy,gx=np.gradient(h,dy,dx)
    return (.7071+.5*gx-.5*gy)/np.sqrt(1+gx*gx+gy*gy)


def plot(path,category,case,c,fine,base,single,avg,z,dx,dy):
    fields=[c,fine,base,single,avg,z]
    fig,ax=plt.subplots(2,6,figsize=(15,5.7),layout='constrained')
    observed=np.isfinite(fine)
    for j,(h,name) in enumerate(zip(fields,['ETOPO5','Fine coverage','Fusion base','One generation','Mean of four','GEBCO reference'])):
        im=ax[0,j].imshow(h,vmin=z.min(),vmax=z.max(),cmap='viridis',interpolation='nearest')
        ax[0,j].set_title(name,fontsize=10)
        shading=relief(h,dx,dy)
        lo,hi=np.quantile(relief(z,dx,dy),[.015,.985])
        ax[1,j].imshow(shading,vmin=lo,vmax=hi,cmap='gray',interpolation='nearest')
        for a in ax[:,j]:
            a.contour(observed,levels=[.5],colors='#f6924b',linewidths=.4)
            a.axis('off')
    fig.colorbar(im,ax=list(ax[0]),shrink=.76,label='Elevation (m)')
    fig.suptitle(f'{category}  |  {case.replace("_"," ")}  |  orange: fine-coverage boundary')
    fig.savefig(path,dpi=145);plt.close(fig)
    # Centre profile is fixed before inspecting predictions.
    line=128; km=np.arange(256)*dx/1000
    fig,ax=plt.subplots(2,1,figsize=(10,5.2),layout='constrained',sharex=True)
    for a in ax:
        a.fill_between(km,0,1,where=~observed[line],transform=a.get_xaxis_transform(),color='.9',step='mid')
    for h,label in zip((c,base,single,avg,z),('ETOPO5','Fusion base','One generation','Mean of four','Reference')):
        ax[0].plot(km,h[line],label=label,lw=1.2)
        ax[1].plot(km,(h-base)[line],lw=1.2)
    ax[0].legend(ncol=5,fontsize=8);ax[0].set_ylabel('Elevation (m)')
    ax[1].set_ylabel('Difference from base (m)');ax[1].set_xlabel('Distance along central transect (km)')
    fig.savefig(path.with_name(path.stem+'_profile.png'),dpi=140);plt.close(fig)


def generate(args):
    out=args.run/args.arch
    gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    cache=out/'predictions';cache.mkdir(exist_ok=True)
    model=ProductFlow(args.arch).cuda().eval()
    ck=torch.load(out/'latest.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['model'])
    examples=json.loads(Path('outputs/oceanic_dual_grid_diagnostic_v1/protocol.json').read_text())['examples']
    dev={r['id']:r for line in (SPATIAL/'references.jsonl').open() if (r:=json.loads(line))['split']=='dev'}
    masks=geo_masks()
    band=np.ones((256,256),bool);band[:,80:176]=False
    pair=np.load(PAIRS/'dev.npz')
    for i,rid in enumerate(pair['ids']):
        r=dev[rid]
        with rasterio.open(SPATIAL/r['files']['elevation']['path']) as d:
            z=d.read(1)[128:384,128:384]; transform=d.transform*Affine.translation(128,128)
        with rasterio.open(SPATIAL/r['files']['quality']['path']) as d:
            q=d.read(1)[128:384,128:384].astype(bool)
        c=coarse_field(torch.tensor(pair['nodes'][i:i+1]).cuda(),torch.tensor(pair['offset'][i:i+1]).cuda())
        coarse=c[0,0].cpu().numpy()
        for name,cover in [('band',band),*masks.items(),('VF',band),('SR',np.zeros_like(band)),('clean',q)]:
            present=torch.tensor([name!='VF'],device='cuda').view(1,1,1,1)
            m=q & cover; fine=np.where(m,z,np.nan)
            def batch(a):return torch.from_numpy(a)[None,None].cuda().expand(4,-1,-1,-1)
            seeds=61200+i
            with torch.autocast('cuda',dtype=torch.bfloat16):
                draws,base=sample(model,c.expand(4,-1,-1,-1),batch(fine),batch(m),present,seeds)
            vals=draws[:,0].float().cpu().numpy()
            base=base[0,0].float().cpu().numpy()
            assert np.isfinite(vals).all() and np.array_equal(vals[:,m],np.broadcast_to(z[m],vals[:,m].shape))
            if name=='clean':continue
            avg=vals.mean(0); assert np.array_equal(avg[m],z[m])
            np.savez_compressed(cache/f'{rid}_{name}.npz',reference=z,quality=q,mask=m,coarse=coarse,
                                base=base,draw=vals[0],mean4=avg,dx=r['dx_m'],dy=r['dy_m'],
                                nodes=pair['nodes'][i],offset=pair['offset'][i],flat=r['flat_candidate'])
            if rid in examples and name in ('band','mid_atlantic_ridge'):
                stem=examples[rid]+'_'+name
                for k,v in [('sample',vals[0]),('mean4',avg),('base',base),('reference',z),('coarse',coarse),('fine',fine)]:
                    write_tif(gallery/(stem+'_'+k+'.tif'),v,transform)
                plot(gallery/(stem+'.png'),examples[rid],name,coarse,fine,base,vals[0],avg,z,r['dx_m'],r['dy_m'])
    (out/'generation.json').write_text(json.dumps(dict(arch=args.arch,epoch=ck['epoch'],groups=len(dev),
                  scored_cases=len(dev)*5,clean_observed_max_m=0.,solver='Euler',steps=8,K=4,examples=examples),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arch',required=True);p.add_argument('--run',type=Path,default=RUN)
    generate(p.parse_args())
