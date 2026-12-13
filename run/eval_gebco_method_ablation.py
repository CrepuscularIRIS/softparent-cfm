"""Freeze each checkpoint and evaluate matched information conditions on development groups."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion, gaussian_filter

from data_module.manifest import sha256_file
from evaluate_gebco_unet_flow import RIDGE, FLAT
from evaluate_mapzen_jit import interval_values
from learning.gebco_unet_flow import TerrainUNet, flow_noise, generate, observations
from restore_gebco_unet_flow import write_map
from train_gebco_method_ablation import BASELINE, OUT, regress
from train_gebco_unet_flow import dev_cases, save
from verify_product_flow import metrics

CONDITIONS=(('fusion',4),('fusion',8),('VF',0),('SR',4),('SR',8))


def inputs(case,mode,factor):
    z=torch.tensor(case['z'],device='cuda')[None,None]
    mask=torch.tensor(case['m'],device='cuda')[None,None]
    if mode=='SR': mask=torch.zeros_like(mask)
    fine=torch.where(mask,z,torch.nan)
    present=torch.full_like(mask[:,:,:1,:1],mode!='VF')
    f,b,s,_=observations(z,fine,mask,present,factor or 4)
    return f,b,s,mask


def score(case,p,mask):
    r=case['row'];q=case['q'];z=case['z']
    v=metrics(p,z,q,mask,r['dx_m'],r['dy_m'],case['lanes'],r['flat_candidate'])
    hole=q&~case['m']
    err=(p-z)[hole].astype(float)
    v['common_band_rmse_m']=float(np.sqrt(np.mean(err**2)))
    interior=binary_erosion(q&~mask,iterations=8)
    true=(z-gaussian_filter(z,2))[interior].astype(float)
    detail=(p-gaussian_filter(p,2))[interior].astype(float)
    if detail.size and true.std()>0:
        v['detail_std_ratio']=float(detail.std()/true.std())
        if detail.std()>0:v['detail_correlation']=float(np.corrcoef(detail,true)[0,1])
    return v


@torch.inference_mode()
def evaluate(arm):
    path=BASELINE if arm=='baseline' else OUT/arm
    ck=torch.load(path/'best_ema.pt',map_location='cpu',weights_only=True)
    assert ck['epoch']==json.loads((path/'stop.json').read_text())['best_epoch']
    if arm=='baseline':assert sha256_file(path/'best_ema.pt')==json.loads((path/'replay_check.json').read_text())['model_sha256']
    model=TerrainUNet(**ck['model_args']).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(ck['model'])
    dst=OUT/arm
    gallery=dst/'gallery'; gallery.mkdir(exist_ok=True,parents=True)
    rows=[]
    for case in dev_cases():
        r=case['row']
        for mode,factor in CONDITIONS:
            f,b,s,m=inputs(case,mode,factor)
            support=m[0,0].cpu().numpy()
            base=b[0,0].cpu().numpy()
            sigma=None
            if arm=='regression':
                pred=regress(model,f,b,s,m)[0,0].cpu().numpy()
                preds={'regression':pred}
            else:
                noises=[flow_noise(b,torch.Generator(device='cuda').manual_seed(case['seed']+10000*i),'iid') for i in range(16)]
                def draw(offset,count):
                    args=[a.expand(count,-1,-1,-1) for a in (f,b,s,m)]
                    n=torch.cat(noises[offset:offset+count])
                    return generate(model,*args,n,32)[:,0].cpu().numpy()
                samples=np.concatenate([draw(0,1)]+[draw(i,min(4,16-i)) for i in range(1,16,4)])
                assert np.isfinite(samples).all() and (samples[:,support]==case['z'][support]).all()
                mean,sigma,_,uq=interval_values(samples,case['z'],case['q']&~support)
                mean[support]=case['z'][support];sigma[support]=0
                preds={'draw32':samples[0],'mean16':mean}
                if arm=='baseline':preds['base']=base
            for method,p in preds.items():
                assert np.isfinite(p).all() and np.array_equal(p[support],case['z'][support])
                met=score(case,p,support)
                if method=='mean16': met.update(uq)
                rows.append(dict(id=r['id'],group=r['group_id'],mode=mode,factor=factor,method=method,**met))
            if r['id'] in (RIDGE,FLAT):
                fields=dict(preds)
                if arm=='baseline':fields['reference']=case['z']
                if sigma is not None:fields['sigma']=sigma
                for key,arr in fields.items():
                    write_map(gallery/f"{mode}{factor}_{r['id']}_{key}.tif",arr,case['transform'],case['crs'])
        print(arm,r['id'],flush=True)
    save(dst/'dev_cases.json',rows)
    if arm=='baseline':
        check={}
        for factor in (4,8):
            original={(r['id'],r['method']):r for r in json.loads((BASELINE/f'x{factor}/cases.json').read_text())}
            for k in ('rmse_m','normal_native_deg','peak_offset_m'):
                diff=max(abs(row[k]-original[row['id'],row['method']][k]) for row in rows if row['mode']=='fusion' and row['factor']==factor)
                check[f'x{factor}_{k}']=diff
        save(dst/'baseline_recheck.json',dict(sha256=sha256_file(path/'best_ema.pt'),maximum_case_differences=check))
        if max(check.values())>1e-5: raise ValueError(f'Investigate baseline replay: {check}')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['baseline','normal','regression']);evaluate(p.parse_args().arm)
