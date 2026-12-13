"""Frozen cross-survey benchmark. No GEBCO held-out raster reads, no fitting model weights."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import rasterio
from scipy.ndimage import gaussian_filter,binary_erosion,distance_transform_edt
from scipy.spatial.distance import pdist
from scipy.optimize import nnls
from learning.gebco_unet_flow import prepare_inputs,regress,generate,flow_noise
from eval_gebco_sim_rf import models
from delivery_sota import load_model,diff_prediction,sr_prediction,arm_dir
from data_module.manifest import sha256_file
from train_gebco_unet_flow import save
from delivery_core_eval import cfm_draws
from restore_gebco_unet_flow import write_map
from delivery_cases import ROOT as LOCKROOT
D=Path('data/external_survey_v1');OUT=Path('outputs/tgrs_external_survey_v1');K=16
CONDS=('fusion4','fusion8','SR4','SR8','VF','fusion8_real_mask','VF_real_mask')

def load_arm(name,factor,lock):
    p=arm_dir(name,factor)/'best_ema.pt'
    assert sha256_file(p)==lock['checkpoint_sha256'][str(p)]
    m=load_model(name,factor).eval();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model']);return m

def args_for(z,mask,s,has_coarse):
    m=torch.as_tensor(mask,device='cuda')[None,None]
    fine=torch.where(m,z,torch.nan)
    c=F.interpolate(F.avg_pool2d(z,s),size=z.shape[-2:],mode='bicubic',align_corners=False) if has_coarse else torch.zeros_like(z)
    f,b,a=prepare_inputs(c,fine,m,torch.full_like(m[:,:,:1,:1],has_coarse),s)
    return f,b,a,m,c

def model_draws(flow,reg,z,mask,s,has_coarse,seed):
    f,b,a,m,c=args_for(z,mask,s,has_coarse)
    ns=torch.cat([flow_noise(z,torch.Generator(device='cuda').manual_seed(seed+10000*i),'iid') for i in range(K)])
    ans=cfm_draws(flow,(f,b,a,m),ns)
    rr=regress(reg,f,b,a,m)[:,0].cpu().numpy()
    return dict(cfm=ans,regression=rr,base=b[:,0].cpu().numpy(),bicubic=c[:,0].cpu().numpy())

def regsim(reg,z,mask,s,center,seed):
    n=len(mask);pseudo=mask.copy();pseudo[:,int(n*.11):int(n*.20)]=False;pseudo[:,int(n*.80):int(n*.89)]=False
    hold=mask&~pseudo
    if hold.sum()<128:return None
    f,b,a,m,_=args_for(z,pseudo,s,True)
    pred=regress(reg,f,b,a,m)[0,0].cpu().numpy();ref=z[0,0].cpu().numpy()
    e=np.where(hold,ref-pred,0).astype(float);variance=float((e[hold]**2).mean())
    scales=np.array([.65,1.5,3.,6.,12.,24.]);weights=[]
    for axis in (0,1):
        rs=[];lags=[]
        for l in (1,2,4,8,12,16):
            a,b=(e[:-l,:],e[l:,:]) if axis==0 else (e[:,:-l],e[:,l:])
            ma,mb=(hold[:-l,:],hold[l:,:]) if axis==0 else (hold[:,:-l],hold[:,l:])
            valid=ma&mb
            if valid.sum()>20:rs.append(float((a[valid]*b[valid]).mean()/max(variance,1e-9)));lags.append(l)
        if not len(lags):return None
        mat=np.exp(-np.array(lags)[:,None]**2/(4*scales[None,:]**2))
        w,_=nnls(np.vstack((mat,np.ones((1,len(scales)))*2)),np.r_[np.clip(rs,0,1),2.])
        weights.append(w/max(w.sum(),1e-9))
    rng=np.random.default_rng(seed+319001+s);taper=np.minimum(distance_transform_edt(~mask)/4.,1.);out=[]
    for _ in range(K):
        v=np.zeros_like(ref,dtype=float)
        for j,wy in enumerate(weights[0]):
            for l,wx in enumerate(weights[1]):
                a=wy*wx
                if a<1e-5:continue
                g=gaussian_filter(rng.standard_normal(ref.shape),(scales[j],scales[l]),mode='reflect')
                v+=np.sqrt(a)*g/max(g.std(),1e-9)
        p=(center[0]+v*np.sqrt(variance)/max(v.std(),1e-9)*taper).astype(np.float32);p[mask]=ref[mask];out.append(p)
    return np.stack(out)

def native_metrics(a,z,m,dx,dy,band):
    u=~m;d=(a-z)[u].astype(float);r={'rmse_m':float(np.sqrt((d*d).mean()))}
    def normals(v):
        gy,gx=np.gradient(v.astype(float),dy,dx);t=np.stack((-gx,-gy,np.ones_like(gx)),axis=-1);return t/np.linalg.norm(t,axis=-1,keepdims=True)
    r['normal_deg']=float(np.degrees(np.arccos(np.clip((normals(a)*normals(z)).sum(-1),-1,1)))[u].mean())
    inner=binary_erosion(u,iterations=4)
    if inner.any():
        aa=(a-gaussian_filter(a,2))[inner];bb=(z-gaussian_filter(z,2))[inner]
        if aa.std()>0 and bb.std()>0:r.update(hf_ratio=float(aa.std()/bb.std()),hf_corr=float(np.corrcoef(aa,bb)[0,1]))
    if band:
        offsets=[];n=len(z);lo,hi=40,88
        for row in range(8,n-8,8):
            p=z[row,lo-1:hi+1];v=a[row,lo-1:hi+1];trend=np.linspace(p[0],p[-1],len(p))
            d=p-trend;ix=np.argmax(np.abs(d[1:-1]))
            if abs(d[1+ix])<10:continue
            j=np.argmax(np.sign(d[1+ix])*(v-trend)[1:-1]);offsets.append(abs(j-ix)*dx)
        if offsets:r['peak_offset_m']=float(np.mean(offsets))
    r['known_max_m']=float(abs((a-z)[m]).max()) if m.any() else 0.
    return r

def probability(a,z,support,seed):
    x=a.reshape(len(a),-1).astype(float);ref=z.ravel().astype(float);v=support.ravel();xv=x[:,v];rv=ref[v]
    es=float(np.sqrt(np.mean((xv-rv)**2,axis=1)).mean())
    if len(a)>1:es-=float(pdist(xv).sum()/(len(a)**2*np.sqrt(v.sum())))
    n=len(z);rng=np.random.default_rng(seed+390621);vs=[]
    for axis in (0,1):
        for lag in (2,8,24):
            left,right=(support[:-lag],support[lag:]) if axis==0 else (support[:,:-lag],support[:,lag:])
            y,c=np.where(left&right)
            if not len(y):continue
            i=rng.choice(len(y),min(256,len(y)),False);y,c=y[i],c[i]
            a0=y*n+c;b0=(y+lag)*n+c if axis==0 else y*n+c+lag
            vs.append(float((np.sqrt(np.abs(x[:,a0]-x[:,b0])).mean(0)-np.sqrt(np.abs(ref[a0]-ref[b0]))) .__pow__(2).mean()))
    return {'energy_score_m':es,'variogram_score':float(np.mean(vs))}

def record(draws,z,mask,dx,dy,seed,band,cal=None):
    assert np.isfinite(draws).all() and np.array_equal(draws[:,mask],np.broadcast_to(z[mask],draws[:,mask].shape))
    mu=draws.mean(0);mu[mask]=z[mask];u=~mask
    r={'k':len(draws),'first':native_metrics(draws[0],z,mask,dx,dy,band),'mean':native_metrics(mu,z,mask,dx,dy,band),
       'probability':probability(draws,z,u,seed)}
    if len(draws)>1:
        lo,hi=np.quantile(draws,[.05,.95],axis=0);scale=np.maximum(draws.std(0,ddof=1),10.)
        r['raw_picp90']=float(((z>=lo)&(z<=hi))[u].mean());r['raw_width_m']=float((hi-lo)[u].mean())
        if cal is not None:
            lower=lo-cal*scale;upper=hi+cal*scale
            r['transfer_picp90']=float(((z>=lower)&(z<=upper))[u].mean());r['transfer_width_m']=float((upper-lower)[u].mean())
    return r

@torch.inference_mode()
def run(rank):
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True,parents=True)
    lock=json.loads((LOCKROOT/'FINAL_LOCK.json').read_text());cal=json.loads((LOCKROOT/'step4/calibration.json').read_text())['multipliers']
    for p,h in lock['checkpoint_sha256'].items():assert sha256_file(Path(p))==h
    (flow,reg),_=models();swin={s:load_arm('swinir',s,lock) for s in (4,8)};diff=load_arm('diffdem',0,lock)
    rows=json.loads((D/'manifest.json').read_text())['cases'];donor=np.load(D/'real_mask.npy')
    for row in rows[rank::2]:
        path=D/'cases'/(row['id']+'.tif');assert sha256_file(path)==row['reference_sha256']
        with rasterio.open(path) as ds:z=ds.read(1).astype(np.float32);tr=ds.transform;crs=ds.crs
        assert z.shape==(128,128) and np.isfinite(z).all() and (z<0).all()
        y=torch.tensor(z,device='cuda')[None,None];band=np.ones_like(z,bool);band[:,40:88]=False
        dst=OUT/'cases'/row['id'];dst.mkdir(parents=True,exist_ok=True)
        for cond in CONDS:
            output=dst/(cond+'.npz');report=dst/(cond+'.json')
            if output.exists() and report.exists():continue
            real='real_mask' in cond;sr=cond.startswith('SR');vf=cond.startswith('VF');s=4 if '4' in cond else 8
            mask=np.zeros_like(band) if sr else donor if real else band
            d=model_draws(flow,reg,y,mask,s,not vf,row['seed'])
            fields={k:v for k,v in d.items() if k!='bicubic'}
            if sr:
                fields['bicubic']=d['bicubic'];fields['SwinIR']=sr_prediction(swin[s],y,s).cpu().numpy()[0]
            elif vf:
                fields['Diff-DEM']=diff_prediction(diff,y,torch.tensor(mask,device='cuda')[None,None],row['seed'])
            else:
                fields['bicubic_anchor']=np.where(mask,z,d['bicubic'][0])[None]
                sim=regsim(reg,y,mask,s,d['regression'],row['seed'])
                if sim is not None:fields['regression_simulation']=sim
            calkey='VF0' if vf else cond if sr else f'fusion{s}_zero'
            records={}
            for name,a in fields.items():
                mult=cal.get(calkey,{}).get(name)
                records[name]=record(a,z,mask,row['dx_m'],row['dy_m'],row['seed'],not real,mult)
            tmp=output.with_suffix('.tmp.npz');np.savez_compressed(tmp,reference=z,mask=mask,**fields);tmp.replace(output)
            save(report,dict(case=row,condition=cond,metrics=records,calibration='frozen GEBCO factors transferred, descriptive under distribution shift'))
            print(row['id'],cond,'cfm mean',round(records['cfm']['mean']['rmse_m'],3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int,choices=[0,1],required=True);run(p.parse_args().rank)
