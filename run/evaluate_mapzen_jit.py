"""Freeze both generators before evaluating conditional restoration and interval transfer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import rasterio
import torch
from affine import Affine
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr
from torch.nn import functional as F

from data_module.product_pairs import PAIRS,SPATIAL,coarse_field
from generate_product_gallery import geo_masks
from learning.mapzen_jit import ConditionalJiT
from learning.product_flow import ProductFlow,sample
from oceanic_dual_grid_diagnostic import profiles
from prepare_mapzen_transfer import ROOT,CACHE
from train_mapzen_jit import OUT,coordinates,background,etopo5
from verify_product_flow import metrics

K=16
BAND=np.broadcast_to(np.abs(np.arange(256)-127.5)>=48,(256,256))
MODES=('fusion_x4','fusion_product','fusion_gmrt_shape','VF','SR')
EXAMPLE='259fe1b1000e7f05'


def transfer_rows(split):
    if split in ('cal','dev'):
        arr=np.load(ROOT/(split+'.npy'),mmap_mode='r')
        grid=etopo5()
        for line in (ROOT/'crops.jsonl').open():
            r=json.loads(line)
            if r['split']!=split:continue
            c=background(coordinates([r]),grid)[0,0].cpu().numpy()
            with rasterio.open(CACHE/(r['tile']+'.tif')) as d:
                transform=d.transform*Affine.translation(r['col'],r['row'])
            z=arr[r['index']].astype(np.float32)
            y=(transform*(128,128))[1]
            dx=abs(transform.a)/math.cosh(y/6378137)
            yield r['tile'],z,np.ones_like(BAND),c,dx,dx,transform,3857
    elif split=='gebco':
        rows={r['id']:r for line in (SPATIAL/'references.jsonl').open() if (r:=json.loads(line))['split']=='dev'}
        pairs=np.load(PAIRS/'dev.npz')
        for i,rid in enumerate(pairs['ids']):
            r=rows[rid]
            with rasterio.open(SPATIAL/r['files']['elevation']['path']) as d:
                z=d.read(1)[128:384,128:384];transform=d.transform*Affine.translation(128,128)
            with rasterio.open(SPATIAL/r['files']['quality']['path']) as d:q=d.read(1)[128:384,128:384].astype(bool)
            c=coarse_field(torch.tensor(pairs['nodes'][i:i+1]),torch.tensor(pairs['offset'][i:i+1]))[0,0].numpy()
            yield rid,z,q,c,r['dx_m'],r['dy_m'],transform,4326
    else:
        root=Path('data/bathymetry_pilot_v0')
        for l in (root/'fixtures.jsonl').open():
            r=json.loads(l)
            if r['region']!='east_pacific_rise' or r['role']!='pilot_train':continue
            with np.load(root/r['path']) as f:z=f['Z'].astype(np.float32)
            tr=Affine(*r['transform']);lat=(tr*(128,128))[1]
            yield Path(r['path']).stem,z,np.ones_like(BAND),None,abs(tr.a)*111319.49*math.cos(math.radians(lat)),abs(tr.e)*111319.49,tr,4326


def interval_values(samples,z,eligible):
    mean=samples.mean(0)
    std=samples.std(0,ddof=1)
    lo,hi=np.quantile(samples,[.05,.95],axis=0)
    ratio=np.abs(z-mean)/np.maximum(std,1.)
    e=np.abs(mean-z)[eligible]
    rho=spearmanr(e,std[eligible]).statistic if np.ptp(std[eligible])>0 and np.ptp(e)>0 else None
    return mean,std,ratio,dict(raw_picp90=float(np.mean(((lo<=z)&(z<=hi))[eligible])),
                 raw_mpiw90_m=float(np.mean((hi-lo)[eligible])),rho_abs_error_std=float(rho) if rho is not None else None)


def group_factor(scores):
    rank=math.ceil(.9*(len(scores)+1))
    if rank>len(scores):raise ValueError('Insufficient calibration groups for the declared rank')
    return float(sorted(scores)[rank-1])


def write_map(path,h,transform,epsg):
    with rasterio.open(path,'w',driver='GTiff',width=256,height=256,count=1,dtype='float32',crs=f'EPSG:{epsg}',
                       transform=transform,nodata=np.nan,compress='deflate') as dst:
        dst.write(h.astype(np.float32),1);dst.set_band_unit(1,'m')


def evaluate(args):
    out=args.run_dir/args.arm
    gallery=out/'gallery';gallery.mkdir(exist_ok=True)
    model=(ProductFlow('unet') if args.arm=='local' else ConditionalJiT()).cuda().eval()
    ck=torch.load(out/args.checkpoint,map_location='cpu',weights_only=True)
    assert set(ck['params'])=={k for k,v in model.named_parameters() if v.requires_grad}
    model.load_state_dict(ck['params'],strict=False)
    del ck
    template=geo_masks()['mid_atlantic_ridge']
    cal={m:[] for m in MODES};factors={};rows=[]
    splits=('cal','dev','gebco','gmrt')
    if args.gmrt_recheck:
        factors=json.loads((out/'mapzen_calibration.json').read_text())['factors']
        rows=[row for line in (out/'case_metrics.jsonl').open() if (row:=json.loads(line))['split']!='gmrt']
        splits=('gmrt',)
    for split in splits:
        for i,(rid,z,q,product,dx,dy,tr,epsg) in enumerate(transfer_rows(split)):
            zz=torch.tensor(z[None,None],device='cuda')
            synth=F.interpolate(F.avg_pool2d(zz,4),scale_factor=4,mode='bicubic',align_corners=False)
            for mode in MODES:
                if product is None and mode in ('fusion_product','fusion_gmrt_shape'):continue
                observed=template if mode=='fusion_gmrt_shape' else BAND
                m=q&observed if mode!='SR' else np.zeros_like(q)
                c=torch.tensor(product[None,None],device='cuda') if mode in ('fusion_product','fusion_gmrt_shape') else synth
                present=torch.tensor([mode!='VF'],device='cuda').view(1,1,1,1)
                fine=np.where(m,z,np.nan)
                def replicas(a):return a.expand(K,-1,-1,-1)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    draws,b=sample(model,replicas(c),replicas(torch.tensor(fine[None,None],device='cuda')),
                                   replicas(torch.tensor(m[None,None],device='cuda')),present,seed=61127+i,steps=8)
                a=draws[:,0].float().cpu().numpy()
                assert np.isfinite(a).all() and np.array_equal(a[:,m],np.broadcast_to(z[m],a[:,m].shape))
                eligible=q&~m
                mu,sd,ratio,uq=interval_values(a,z,eligible)
                # All draws reproduce the observed float32 value exactly. Preserve that
                # identity when reducing non-integer GMRT values in float32.
                mu[m]=fine[m]
                sd[m]=0.
                if split=='cal':
                    cal[mode].append(float(np.quantile(ratio[eligible],.90)))
                    continue
                width=2*factors[mode]*np.maximum(sd,1)
                uq.update(calibrated_picp90=float(np.mean(ratio[eligible]<=factors[mode])),
                          calibrated_mpiw90_m=float(np.mean(width[eligible])),
                          std_m=float(sd[eligible].mean()))
                if m.any():
                    dist=distance_transform_edt(~m,sampling=(dy,dx))
                    for label,where in [('near',dist<10000),('far',dist>=10000)]:
                        v=eligible&where
                        if v.any():uq['picp90_'+label]=float(np.mean(ratio[v]<=factors[mode]))
                base=b[0,0].float().cpu().numpy()
                lanes=profiles(z,q,~BAND,1,dx) if mode in ('fusion_x4','fusion_product','VF') else []
                for method,h in [('draw',a[0]),('mean',mu),('base',base)]:
                    met=metrics(h,z,q,m,dx,dy,lanes,False)
                    if mode in ('fusion_x4','SR'):
                        met['coarse_rmse_m']=float(np.sqrt(np.mean((h.reshape(64,4,64,4).mean((1,3))-z.reshape(64,4,64,4).mean((1,3)))**2)))
                    if method=='mean':met.update(uq)
                    rows.append(dict(split=split,id=str(rid),mode=mode,method=method,**met))
                if (i==0 and split in ('dev','gmrt') or rid==EXAMPLE) and mode in ('fusion_product','fusion_x4','fusion_gmrt_shape'):
                    stem=f'{split}_{mode}'
                    for key,h in [('draw',a[0]),('mean',mu),('sigma',sd),('reference',z),('fine',fine),('coarse',c[0,0].cpu().numpy()),('base',base)]:
                        write_map(gallery/f'{stem}_{key}.tif',h,tr,epsg)
            if i%8==0:print(split,i,flush=True)
        if split=='cal':
            factors={k:group_factor(v) for k,v in cal.items()}
            (out/'mapzen_calibration.json').write_text(json.dumps(dict(scores=cal,factors=factors,K=K,nominal=.9),indent=2))
    (out/'case_metrics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    summary={}
    for split,mode,method in sorted({(r['split'],r['mode'],r['method']) for r in rows}):
        subset=[r for r in rows if (r['split'],r['mode'],r['method'])==(split,mode,method)]
        metrics_out={}
        for k in set.union(*(set(r) for r in subset))-{'split','mode','method','id'}:
            v=[r[k] for r in subset if r.get(k) is not None]
            if v:metrics_out[k]=float(np.mean(v))
        summary.setdefault(split,{}).setdefault(mode,{})[method]=dict(n=len(subset),**metrics_out)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['pure','adversarial','local'],required=True)
    p.add_argument('--run-dir',type=Path,default=OUT)
    p.add_argument('--checkpoint',default='latest.pt')
    p.add_argument('--gmrt-recheck',action='store_true')
    evaluate(p.parse_args())
