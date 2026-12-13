"""Fixed-source benchmark and fair probabilistic regression/Diff-DEM comparisons.
No training or test-driven model selection. Run calibration roles before test roles.
"""
import argparse,json,math,time,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt,gaussian_filter,zoom
from scipy.optimize import nnls
from affine import Affine
from final_v231_eval import tensor,score,save_npz,load_all,draw
import final_v231_eval as EV
from final_v231_prepare import sha
from learning.gebco_unet_flow import prepare_inputs,regress
from learning.reliable_correctable_flow import correctable_sample,CorrectableScaleUNet
from delivery_sota import diff_prediction
from train_gebco_unet_flow import save,dev_cases
from eval_v231 import ETO,load_npz
O=Path('outputs/tgrs_benchmark_p0_v1');B=O/'benchmark';FINAL=Path('outputs/tgrs_v231_final')
MASKS=B/'masks';K=16
SPECS=[
 ('miss20_real',.20,'nested','real',0),
 ('miss40_real',.40,'nested','real',0),
 ('miss60_real',.60,'nested','real',0),
 ('miss80_real',.80,'nested','real',0),
 ('junction40_x4',.40,'06d750f7b59cf1','exact',4),
 ('irregular60_x8',.60,'c05b18d383e4f4','exact',8),
 ('swath20_x2',.20,'693cfab08ee878','exact',2),
 ('junction60_VF',.60,'06d750f7b59cf1','VF',16),
 ('band40_real',.40,'band','real',0)]
def rd(p):return json.loads(Path(p).read_text())
def mask_for(shape,missing,donor,seed):
 n,h=shape;assert n==h
 if donor=='nested':donor=['693cfab08ee878','06d750f7b59cf1','c05b18d383e4f4'][seed%3]
 if donor=='band':
  m=np.ones(shape,bool);w=round(n*missing);m[:,(n-w)//2:(n-w)//2+w]=False;return m
 source=np.load(MASKS/(donor+'.npy'));a=zoom(source.astype('uint8'),n/128,order=0).astype(bool);assert a.shape==shape
 # Signed distances thicken/thin actual native coverage exactly to desired fraction; seeded tie order.
 s=distance_transform_edt(a)-distance_transform_edt(~a);rng=np.random.default_rng(seed);order=np.lexsort((rng.random(s.size),-s.ravel()));m=np.zeros(s.size,bool);m[order[:round((1-missing)*s.size)]]=True;return m.reshape(shape)
def inputs(z,m,c,ratio,present):
 y=tensor(z);mask=tensor(m);co=tensor(c);f,b,s=prepare_inputs(co,torch.where(mask,y,torch.nan),mask,torch.full_like(mask[:,:,:1,:1],present),int(min(8,max(2,round(ratio)))));return f,b,s,mask
@torch.inference_mode()
def regression(model,z,m,c,ratio,present):
 f,b,s,mask=inputs(z,m,c,ratio,present);p=regress(model,f,b,s,mask)[0,0].cpu().numpy();return p,b[0,0].cpu().numpy(),float(s.mean())
SCALES=np.array([.65,1.5,3.,6.,12.,24.])
def fit_corr(e,hold,var):
 weights=[]
 for axis in (0,1):
  rs=[];lags=[]
  for lag in (1,2,4,8,12,16):
   a,b=(e[:-lag,:],e[lag:,:]) if axis==0 else (e[:,:-lag],e[:,lag:]);ma,mb=(hold[:-lag,:],hold[lag:,:]) if axis==0 else (hold[:,:-lag],hold[:,lag:]);v=ma&mb
   if v.sum()>20:rs.append(float((a[v]*b[v]).mean()/max(var,1e-9)));lags.append(lag)
  if len(lags)<2:return None
  mat=np.exp(-np.array(lags)[:,None]**2/(4*SCALES[None,:]**2));w,_=nnls(np.vstack((mat,np.ones((1,len(SCALES)))*2)),np.r_[np.clip(rs,0,1),2.]);weights.append(w/max(w.sum(),1e-9))
 return weights
def regime(present,uncertain,m):return 'VF' if not present else 'real' if uncertain else 'SR' if not m.any() else 'fusion'
@torch.inference_mode()
def fit_prior(model):
 path=O/'REGSIM_DEV_PRIOR.json'
 if path.exists():return rd(path)
 rows=[]
 for a in dev_cases():
  z=a['z'];q=a['q'];m0=a['m'];cid=a['row']['id']
  for tag,m,f,real in [('fusion',m0,4,False),('fusion',m0,8,False),('SR',np.zeros_like(m0),4,False),('SR',np.zeros_like(m0),8,False),('VF',m0,16,False),('real',m0,20,True)]:
   co=load_npz(ETO/(cid+'.npz'))['corrected_coarse'] if real else np.zeros_like(z) if tag=='VF' else F.interpolate(F.avg_pool2d(tensor(z),f),size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy()
   p,_,s=regression(model,z,m,co,f,tag!='VF');u=q&~m;e=z-p;var=float((e[u]**2).mean());w=fit_corr(e,u,var)
   if w is not None:rows.append(dict(id=cid,regime=tag,factor=f,normalized_sd=math.sqrt(var)/max(s,1e-6),weights=[x.tolist() for x in w]))
 result={}
 for key in ('fusion','SR','VF','real'):
  a=[r for r in rows if r['regime']==key];assert len(a)>=22
  w=np.mean([r['weights'] for r in a],axis=0);result[key]=dict(normalized_sd=float(np.median([r['normalized_sd'] for r in a])),weights=(w/w.sum(1,keepdims=True)).tolist(),n=len(a))
 save(path,dict(scope='fallback fit only 22 original development groups, never new held test; local observed-only pseudo-holdout preferred',prior=result,rows=rows));return rd(path)

def regsim(model,z,q,m,c,ratio,present,uncertain,seed,prior,center=None):
 pred,base,s=regression(model,z,m,c,ratio,present)
 if center is not None:assert np.max(abs(pred-center))<.1,(float(np.max(abs(pred-center))),seed)
 # Deterministic block holdout on observed support, retaining 70% of visible area.
 rng=np.random.default_rng(seed+731);n=len(z);block=max(4,n//16);r=rng.random((math.ceil(n/block),math.ceil(n/block)));hold=m&(np.repeat(np.repeat(r,block,0),block,1)[:n,:n]<.30);pseudo=m&~hold
 w=None;var=0
 if hold.sum()>=128 and pseudo.sum()>=128:
  p,_,_=regression(model,z,pseudo,c,ratio,present);e=np.where(hold,z-p,0.);var=float((e[hold]**2).mean());w=fit_corr(e,hold,var)
 used='within_observed_pseudo_holdout'
 if w is None:
  d=prior['prior'][regime(present,uncertain,m)];var=(d['normalized_sd']*s)**2;w=np.asarray(d['weights']);used='dev_only_fallback'
 taper=distance_transform_edt(~m)/4 if m.any() else np.ones(m.shape);taper=np.minimum(taper,1.);rng=np.random.default_rng(seed+319001);out=[]
 for _ in range(K):
  g=np.zeros_like(z,dtype=np.float64)
  for j,wy in enumerate(w[0]):
   for l,wx in enumerate(w[1]):
    a=wy*wx
    if a<1e-5:continue
    v=gaussian_filter(rng.standard_normal(z.shape),(SCALES[j],SCALES[l]),mode='reflect');g+=np.sqrt(a)*v/max(v.std(),1e-9)
  v=(pred+g*np.sqrt(max(var,1e-9))/max(g.std(),1e-9)*taper).astype(np.float32);v[m]=z[m];out.append(v)
 return np.stack(out),pred[None],base[None],dict(source=used,variance_m2=var,hold_count=int(hold.sum()))
@torch.inference_mode()
def selected_draw(model,z,m,c,ratio,sp,seed,present,uncertain,K=16):
 # True coarse ratio kept in normalization; cap stage count only to ensure first U-Net grid >=16 pixels.
 y=tensor(z);ma=tensor(m);co=tensor(c);fine=torch.where(ma,y,0.);spacing=torch.tensor([sp],device='cuda',dtype=torch.float32);fac=min(max(2,2**int(math.floor(math.log2(ratio)))) if present else 16,len(z)//8);assert fac>=2
 start=time.perf_counter();vs=[]
 for i in range(0,K,4):
  k=min(4,K-i);ex=lambda x:x.expand(k,-1,-1,-1);gs=[torch.Generator(device='cuda').manual_seed(seed+10000*j) for j in range(i,i+k)];v,_=correctable_sample(model,ex(co),ex(fine),ex(ma),spacing.expand(k,-1),gs,fac,actual_ratio=ratio,steps=32,coarse_present=present,coarse_uncertain=uncertain);vs.append(v[:,0].cpu().numpy())
 torch.cuda.synchronize();return np.concatenate(vs),time.perf_counter()-start
def metrics(a,z,q,m,sp,seed):
 d=score(a,z,q,m,sp,seed)
 for key,p in [('first',a[0]),('mean',a.mean(0))]:
  gy,gx=np.gradient(z.astype(float),sp[1],sp[0]);py,px=np.gradient(p.astype(float),sp[1],sp[0]);d[key]['slope_mae_deg']=float(abs(np.degrees(np.arctan(np.hypot(gy,gx)))-np.degrees(np.arctan(np.hypot(py,px))))[q&~m].mean())
 return d
def registered_actual(c,z,sp,v):
 old=FINAL/'data'/(c['id']+'_actual_coarse.npz')
 if old.exists():
  a=np.load(old);return a['coarse'],float(a['ratio'])
 EV.D=B/'actual_coarse';EV.D.mkdir(exist_ok=True)
 return EV.actual_coarse(c,z,sp,Affine(*v['transform'][:6]),str(v['crs']))
def exact(z,f):return F.interpolate(F.avg_pool2d(tensor(z),f),size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy()
def store_case(out,c,cond,z,q,m,co,sp,ratio,present,uncertain,prior,models,old=None,diff=False,role='test'):
 p=out/(c['id']+'_'+cond+'.npz');j=p.with_suffix('.json')
 if p.exists() and j.exists():return
 seed=int(c['seed']);rs,rr,srtm,meta=regsim(models['regression'],z,q,m,co,ratio,present,uncertain,seed,prior,center=old['regression'][0] if old is not None and 'regression' in old else None)
 if old is not None and 'v231' in old:cf=old['v231'];t=None
 else:cf,t=selected_draw(models['v231'],z,m,co,ratio,sp,seed,present,uncertain)
 preds=dict(v231=cf,regsim=rs,regression=rr,srtm_style=srtm)
 if not present and diff:
  start=time.perf_counter();dd=diff_prediction(models['diffdem'],tensor(z),tensor(m),seed,k=16,steps=1000);torch.cuda.synchronize();td=time.perf_counter()-start;preds['diffdem']=dd
 else:td=None
 ss={k:metrics(a,z,q,m,sp,seed) for k,a in preds.items()}
 if 'diffdem' in preds:
  ss['v231_K4']=metrics(cf[:4],z,q,m,sp,seed);ss['diffdem_K4']=metrics(preds['diffdem'][:4],z,q,m,sp,seed)
 save_npz(p,reference=z,quality=q,mask=m,coarse=co,dx=sp[0],dy=sp[1],**preds)
 save(j,dict(id=c['id'],group=c['group'],source=c['source'],condition=cond,role=role,ratio=ratio,seed=seed,regsim=meta,timing=dict(v231_K16_s=t,diffdem_K16_s=td),metrics=ss,missing=float((~m).mean())))
 print('DONE',role,c['id'],cond,round(ss['v231']['mean']['rmse'],2),round(ss['regsim']['mean']['rmse'],2),flush=True)
def run(role,rank):
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;models=load_all()
 if role=='prior':fit_prior(models['regression']);return
 if role=='timing':
  a=next(dev_cases());z,m=a['z'],a['m'];sp=(a['row']['dx_m'],a['row']['dy_m']);seed=a['seed'];co=np.zeros_like(z);v={}
  for k in (4,16):
   _,t=selected_draw(models['v231'],z,m,co,16.,sp,seed,False,False,k)
   start=time.perf_counter();p=diff_prediction(models['diffdem'],tensor(z),tensor(m),seed,k=k,steps=1000);torch.cuda.synchronize();v[str(k)]=dict(cfm_s=t,diffdem_s=time.perf_counter()-start,cfm_steps_per_stage=32,diffdem_steps=1000)
  save(O/'P1_MATCHED_TIMING.json',dict(scope='one fixed original GEBCO dev 256-pixel pure VF tile, native sampling settings, wall time not matched FLOPs',results=v));return
 prior=rd(O/'REGSIM_DEV_PRIOR.json');out=O/role;out.mkdir(exist_ok=True)
 doc=rd(FINAL/'data/FINAL_CASES.json');ext=rd(FINAL/'data/EXTERNAL_STRICT_CASES.json')['cases'];cal=[c for c in doc['GEBCO'] if c['role']=='calibration'];tests=[c for c in doc['GEBCO'] if c['role']=='test']+doc['external']+ext
 if role in ('old_cal','old_test'):
  cs=cal if role=='old_cal' else tests
  for c in cs[rank::2]:
   for cond in ('fusion4','fusion8','VF','real_product','SR4','SR8'):
    fold='calibration' if role=='old_cal' else ('external_strict_test' if c in ext else 'test')
    if cond.startswith('SR'):fold='SR_test'
    path=FINAL/fold/(c['id']+'_'+cond+'.npz');old=np.load(path) if path.exists() else None
    if old is not None:z,q,m=old['reference'],old['quality'],old['mask'];sp=(float(old['dx']),float(old['dy']))
    else:
     assert role=='old_cal' and cond.startswith('SR');v=np.load(c['path']);z,q=v['z'],v['q'];m=np.zeros_like(q);sp=(float(v['dx']),float(v['dy']))
    present=cond!='VF';unc=cond=='real_product';ratio=20. if unc and c['source']=='GEBCO2026' else float(cond[-1]) if cond.startswith(('fusion','SR')) else 16.
    if unc:
     meta=rd(path.with_suffix('.json'));ratio=meta['ratio'];co=old['coarse']
    elif present:co=old['coarse'] if old is not None and 'coarse' in old else exact(z,int(ratio))
    else:co=np.zeros_like(z)
    store_case(out,c,cond,z,q,m,co,sp,ratio,present,unc,prior,models,old=old,diff=role=='old_test',role=role)
 else:
  cs=cal if role=='bench_cal' else rd(B/'BENCHMARK_LOCK.json')['cases']
  for c in cs[rank::2]:
   assert sha(Path(c['path']))==c['sha256'];v=np.load(c['path']);z,q=v['z'],v['q'];sp=(float(v['dx']),float(v['dy']));raw,rr=registered_actual(c,z,sp,v)
   for cond,miss,donor,typ,f in SPECS:
    m=mask_for(z.shape,miss,donor,c['seed'])&q;present=typ!='VF';unc=typ=='real';ratio=rr if unc else float(f);co=raw+float(np.mean((z-raw)[m])) if unc else exact(z,f) if present else np.zeros_like(z)
    store_case(out,c,cond,z,q,m,co,sp,ratio,present,unc,prior,models,diff=(role=='bench_test'),role=role)
 save(O/f'{role}_rank{rank}_complete.json',dict(status='complete',rank=rank,role=role))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--role',required=True,choices=['prior','timing','old_cal','old_test','bench_cal','bench_test']);p.add_argument('--rank',type=int,default=0);a=p.parse_args();run(a.role,a.rank)
