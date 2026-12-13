"""Frozen original CFM and deterministic comparator, common observations. No retraining."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from delivery_cases import get_cases,ROOT
from eval_gebco_method_ablation import inputs
from eval_gebco_sim_rf import (models,construct,estimate,basis,flow_samples,reg_samples,residual_simulation,
                              inputs as fusion_inputs)
from learning.gebco_unet_flow import generate,flow_noise,regress

SIM=Path('outputs/gebco_sim_rf_phase2_v1/samples')

def noises(case,z):
    return torch.cat([flow_noise(z,torch.Generator(device='cuda').manual_seed(case['seed']+10000*i),'iid') for i in range(16)])

@torch.inference_mode()
def cfm_draws(model,inputs,ns):
    out=[]
    for a,b in ((0,1),(1,9),(9,16)):
        f,base,s,m=[x.expand(b-a,-1,-1,-1) for x in inputs]
        out.append(generate(model,f,base,s,m,ns[a:b],32)[:,0].cpu().numpy())
    return np.concatenate(out)

def save_npz(path,fields):
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**fields);tmp.replace(path)

@torch.inference_mode()
def run(split):
    torch.set_num_threads(2);(flow,reg),_=models()
    out=ROOT/'core'/split;out.mkdir(parents=True,exist_ok=True)
    for case in get_cases(split):
        id=case['row']['id'];z=case['z'];q=case['q'];m=case['m'];dx=case['row']['dx_m'];dy=case['row']['dy_m']
        y=torch.as_tensor(z,device='cuda')[None,None];ns=noises(case,y)
        fine=np.where(m,z,np.nan).astype(np.float32)
        for mode,factor in (('VF',0),('SR',4),('SR',8)):
            dst=out/f'{mode}{factor}_{id}.npz'
            if dst.exists():continue
            args=inputs(case,mode,factor);mask=args[3][0,0].cpu().numpy()
            pred=cfm_draws(flow,args,ns);rr=regress(reg,*args)[:,0].cpu().numpy()
            fields=dict(cfm=pred,regression=rr,reference=z,quality=q,mask=mask)
            if mode=='SR':
                fields['bicubic']=F.interpolate(F.avg_pool2d(y,factor),size=(256,256),mode='bicubic',align_corners=False).cpu().numpy()[:,0]
            for p in (pred,rr):assert np.isfinite(p).all() and np.array_equal(p[:,mask],np.broadcast_to(z[mask],p[:,mask].shape))
            save_npz(dst,fields)
        for s in (4,8):
            for scenario in ('zero','smooth'):
                dst=out/f'fusion{s}_{scenario}_{id}.npz'
                if dst.exists():continue
                low=F.avg_pool2d(y,s)[0,0].cpu().numpy()
                low,_,_=construct(low,s,dx,dy,case['seed'],scenario)
                mu,_,_,audit=estimate(low,fine,m,s,dx,dy,case['seed'])
                B,_,_=basis(s,dx,dy);corrected=(low-B@mu).astype(np.float32)
                historical=SIM/f'x{s}_{id}_{scenario}.npz'
                if split=='dev' and historical.exists():
                    with np.load(historical) as hist:
                        assert np.array_equal(hist['reference'],z) and np.array_equal(hist['coarse'],low)
                        assert np.array_equal(hist['corrected'],corrected)
                        orig=hist['original_cfm'];cor=hist['corrected_cfm'];rr=hist['original_regression'];rc=hist['corrected_regression']
                else:
                    orig=flow_samples(flow,low,fine,m,s,ns);rr=reg_samples(reg,low,fine,m,s)
                    cor=orig if np.array_equal(corrected,low) else flow_samples(flow,corrected,fine,m,s,ns)
                    rc=rr if np.array_equal(corrected,low) else reg_samples(reg,corrected,fine,m,s)
                sim,sim_audit=residual_simulation(reg,corrected,np.repeat(corrected[None],4,axis=0),fine,m,s,dx,dy,case['seed'])
                coarse=F.interpolate(torch.as_tensor(low,device='cuda')[None,None],size=(256,256),mode='bicubic',align_corners=False)[0,0].cpu().numpy()
                bic=np.where(m,z,coarse)[None]
                base=fusion_inputs(low,fine,m,s)[1][:,0].cpu().numpy()
                corbase=fusion_inputs(corrected,fine,m,s)[1][:,0].cpu().numpy()
                fields=dict(reference=z,quality=q,mask=m,bicubic_anchor=bic,srtm15_style=base,
                            srtm15_style_corrected=corbase,regression=rr,corrected_regression=rc,
                            regression_simulation=sim,original_cfm=orig,cfm=cor,coarse=coarse)
                for key,p in fields.items():
                    if p.ndim==3:assert np.isfinite(p).all() and np.array_equal(p[:,m],np.broadcast_to(z[m],p[:,m].shape)),key
                save_npz(dst,fields)
                dst.with_suffix('.json').write_text(json.dumps(dict(estimator=audit,residual_simulation=sim_audit),ensure_ascii=False,indent=2))
        print('core',split,id,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['dev','calibration','test'],required=True);run(p.parse_args().split)
