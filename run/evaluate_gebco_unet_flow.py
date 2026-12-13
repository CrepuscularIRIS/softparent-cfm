"""Assess the frozen EMA on both scales; keep fixed single draws distinct from ensemble means."""
import argparse
import json

import numpy as np
import torch
from affine import Affine
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter, binary_erosion

from evaluate_mapzen_jit import interval_values, write_map
from learning.gebco_unet_flow import TerrainUNet, generate
from learning.mapzen_jit import ConditionalJiT
from learning.product_flow import sample
from train_gebco_unet_flow import OUT, dev_cases, setup_case, measure, save
from train_mapzen_earlystop import DEST as OLD
from restore_gebco_unet_flow import write_map as write_native

RIDGE='259fe1b1000e7f05'
FLAT='c7b73129be0fa077'

def patch_edge_error(pred,truth,valid,period=16):
    """Excess error-gradient amplitude at aligned patch boundaries relative to their neighbours."""
    excess=[]
    for a,z,q in ((pred,truth,valid),(pred.T,truth.T,valid.T)):
        err=np.abs(np.diff(a-z,axis=1))
        ok=q[:,:-1] & q[:,1:]
        for k in range(period-1,err.shape[1]-1,period):
            use=ok[:,k-1:k+2].all(1)
            if use.any():
                excess.append(err[use,k] - .5*(err[use,k-1]+err[use,k+1]))
    return float(np.concatenate(excess).mean())


@torch.inference_mode()
def evaluate(factor):
    if not (OUT/'stop.json').is_file(): raise ValueError('Select only after training stops.')
    best=torch.load(OUT/'best_ema.pt',weights_only=True,map_location='cpu')
    assert best['epoch']==json.loads((OUT/'stop.json').read_text())['best_epoch']
    model=TerrainUNet(**best.get('model_args',{})).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(best['model'])
    old=ConditionalJiT(base_checkpoint=None).cuda().eval()
    old.load_state_dict(torch.load(OLD/'adversarial'/'model.pt',weights_only=True,map_location='cpu',mmap=True)['model'])
    gallery=OUT/f'x{factor}'
    gallery.mkdir(exist_ok=True)
    rows=[]
    for case in dev_cases():
        r=case['row']
        f,b,s,m,n,c=setup_case(case,factor,16)
        def draw(sl,steps):
            return generate(model,f[sl],b[sl],s[sl],m[sl],n[sl],steps)[:,0].cpu().numpy()
        first=draw(slice(1),32)
        eight=draw(slice(1),8)[0]
        samples=np.concatenate([first,*[draw(slice(i,min(i+4,16)),32) for i in range(1,16,4)]])
        valid=case['q'] & ~case['m']
        interior=binary_erosion(valid,iterations=8)
        target_detail=(case['z']-gaussian_filter(case['z'],2))[interior].astype(float)
        mu,sd,_,uq=interval_values(samples,case['z'],valid)
        assert np.isfinite(samples).all() and (samples[:,case['m']]==case['z'][case['m']]).all()
        mu[case['m']]=case['z'][case['m']]
        sd[case['m']]=0
        z=torch.as_tensor(case['z'],device='cuda')[None,None]
        fine=torch.where(m[:1],z,torch.nan)
        preds={'base':b[0,0].cpu().numpy(),'coarse':c[0,0].cpu().numpy(),'draw32':first[0],'draw8':eight,'mean16':mu}
        for steps in (8,32):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a,_=sample(old,c[:1],fine,m[:1],torch.ones_like(m[:1,:,:1,:1]),case['seed'],steps)
            preds[f'old_jit{steps}']=a[0,0].cpu().numpy()
        for name,p in preds.items():
            met=measure(case,p)
            met['patch16_excess_edge_error_m']=patch_edge_error(p,case['z'],valid)
            detail=(p-gaussian_filter(p,2))[interior].astype(float)
            if target_detail.size and target_detail.std()>0 and detail.std()>0:
                met['detail_std_ratio']=float(detail.std()/target_detail.std())
                met['detail_correlation']=float(np.corrcoef(detail,target_detail)[0,1])
            block=lambda a:a.reshape(256//factor,factor,256//factor,factor).mean((1,3))
            met['coarse_consistency_m']=float(np.sqrt(np.mean((block(p)-block(case['z']))**2)))
            if name=='mean16':met.update(uq)
            rows.append(dict(id=r['id'],group=r['group_id'],method=name,**met))
        if r['id'] in (RIDGE,FLAT):
            low=F.avg_pool2d(z,factor)[0,0].cpu().numpy()
            write_native(gallery/f"{r['id']}_native_coarse.tif",low,
                         case['transform']*Affine.scale(factor),case['crs'])
            fields=dict(**preds,reference=case['z'],sigma=sd,fine=fine[0,0].cpu().numpy())
            for name,field in fields.items():
                write_map(gallery/f"{r['id']}_{name}.tif",field,case['transform'],case['crs'].to_epsg())
    save(gallery/'cases.json',rows)
    agg={}
    for name in preds:
        subset=[r for r in rows if r['method']==name]
        agg[name]={k:float(np.mean([r[k] for r in subset if r.get(k) is not None]))
                   for k in set.union(*(set(r) for r in subset))-{'id','group','method'} if any(r.get(k) is not None for r in subset)}
    save(gallery/'metrics.json',agg)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('factor',type=int,choices=[4,8])
    evaluate(parser.parse_args().factor)
