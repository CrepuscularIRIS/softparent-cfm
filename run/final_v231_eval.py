"""Frozen final evaluation, calibration first. No training or model selection on blind data."""
import argparse,json,math,hashlib,time
from pathlib import Path
import numpy as np,torch,rasterio
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter,binary_erosion
from rasterio.windows import Window
from rasterio.warp import reproject,Resampling
from affine import Affine
from learning.gebco_unet_flow import TerrainUNet,prepare_inputs,regress,generate,flow_noise
from learning.scale_progressive_flow import ScaleTerrainUNet,progressive_sample
from learning.reliable_correctable_flow import CorrectableScaleUNet,correctable_sample
from delivery_sota import load_model,diff_prediction,norm
from eval_external_survey_v1 import probability
from data_module.product_pairs import coarse_field,SOURCE
from data_module.gebco2026_pilot import ELEVATION
from train_gebco_unet_flow import save
from final_v231_prepare import O,D,sha
CONDITIONS=('fusion4','fusion8','VF','real_product')
def rd(p):return json.loads(p.read_text())
def tensor(a):return torch.as_tensor(a,device='cuda')[None,None]
def load_all(cal=False):
 lock=rd(O/'FINAL_LOCK.json');out={}
 for k,path in lock['checkpoints'].items():
  if cal and k!='v231':continue
  assert sha(Path(path))==lock['model_sha256'][k]
  ck=torch.load(path,map_location='cpu',weights_only=True)
  if k in ('v1','regression'):m=TerrainUNet(**ck['model_args'])
  elif k=='v2':m=ScaleTerrainUNet(ck['widths'])
  elif k in ('v21b','v231'):m=CorrectableScaleUNet(ck['widths'])
  elif k.startswith('swin'):m=load_model('swinir',int(k[-1]))
  else:m=load_model('diffdem',0)
  m=m.cuda().to(memory_format=torch.channels_last).eval();m.load_state_dict(ck['model']);out[k]=m
 return out

def actual_coarse(case,z,sp,transform,crs):
 p=D/(case['id']+'_actual_coarse.npz')
 if p.exists():
  a=np.load(p);return a['coarse'],float(a['ratio'])
 if case['source']=='GEBCO2026':
  tr=transform;west,north=tr.c,tr.f;px=tr.a;py=-tr.e;x=((west+.5*px)%360)*12;y=(90-north+.5*py)*12;ix,iy=int(np.floor(x)),int(np.floor(y));g=np.memmap(SOURCE,dtype='>i2',mode='r',shape=(2160,4320));n=g[iy:iy+16,(ix+np.arange(16))%4320].astype(np.int16);c=coarse_field(torch.tensor(n[None],device='cuda'),torch.tensor([[x-ix,y-iy]],device='cuda',dtype=torch.float32))[0,0].cpu().numpy();ratio=20.
 else:
  b=case['bounds'];lat=(b[1]+b[3])/2;ratio=math.sqrt((111195/240)**2*math.cos(math.radians(lat))/(sp[0]*sp[1]));
  with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='30',GDAL_HTTP_MAX_RETRY='2'):
   with rasterio.open(ELEVATION) as ds:
    w=ds.window(b[0]-.025,b[1]-.025,b[2]+.025,b[3]+.025);x=max(0,math.floor(w.col_off));y=max(0,math.floor(w.row_off));ww=Window(x,y,min(ds.width,math.ceil(w.col_off+w.width))-x,min(ds.height,math.ceil(w.row_off+w.height))-y);nodes=ds.read(1,window=ww).astype(np.float32);c=np.full(z.shape,np.nan,np.float32);reproject(nodes,c,src_transform=ds.window_transform(ww),src_crs=ds.crs,dst_transform=transform,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan)
 assert np.isfinite(c).all();np.savez_compressed(p,coarse=c,ratio=ratio);return c,ratio

def physical(z,p,q,m,sp):
 u=q&~m;v=p-z;rmse=float(np.sqrt(np.mean(v[u].astype(float)**2)));dx,dy=sp
 def normal(a):
  gy,gx=np.gradient(a.astype(float),dy,dx);n=np.stack((-gx,-gy,np.ones_like(gx)),axis=-1);return n/np.linalg.norm(n,axis=-1,keepdims=True)
 angle=np.degrees(np.arccos(np.clip((normal(z)*normal(p)).sum(-1),-1,1)));inner=binary_erosion(u,iterations=4);a=(p-gaussian_filter(p,2))[inner];b=(z-gaussian_filter(z,2))[inner];corr=float(np.corrcoef(a,b)[0,1]) if len(a)>1 and a.std()>0 and b.std()>0 else None;ratio=float(a.std()/b.std()) if len(b)>1 and b.std()>0 else None
 return dict(rmse=rmse,normal_deg=float(angle[u].mean()),hf_corr=corr,hf_ratio=ratio)
def score(a,z,q,m,sp,seed,cal=None):
 assert np.isfinite(a).all() and np.array_equal(a[:,m],np.broadcast_to(z[m],a[:,m].shape));u=q&~m;mu=a.mean(0);mu[m]=z[m];r=dict(draws=len(a),mean=physical(z,mu,q,m,sp),first=physical(z,a[0],q,m,sp),probability=probability(a,z,u,seed),known_exact=True)
 if len(a)>1:
  lo,hi=np.quantile(a,[.05,.95],axis=0);s=np.maximum(a.std(0,ddof=1),10);non=np.maximum(np.maximum(lo-z,z-hi),0)/s;r['raw_coverage']=float(((lo<=z)&(z<=hi))[u].mean());r['raw_width']=float((hi-lo)[u].mean());r['group_cal_score']=float(np.quantile(non[u],.9,method='higher'))
  if cal is not None:r['cal_coverage']=float(((lo-cal*s<=z)&(z<=hi+cal*s))[u].mean());r['cal_width']=float((hi-lo+2*cal*s)[u].mean())
 return r
@torch.inference_mode()
def draw(mdl,key,z,m,c,ratio,sp,seed,present,uncertain):
 y=tensor(z);mask=tensor(m);co=tensor(c);fine=torch.where(mask,y,0.);spacing=torch.tensor([sp],device='cuda',dtype=torch.float32);a=[];factor=max(2,2**int(math.floor(math.log2(ratio)))) if present else 16
 for i,n in ((0,1),(1,4),(5,4),(9,4),(13,3)):
  ex=lambda t:t.expand(n,-1,-1,-1);gs=[torch.Generator(device='cuda').manual_seed(seed+10000*k) for k in range(i,i+n)]
  if key=='v1':
   f,b,s=prepare_inputs(co,torch.where(mask,y,torch.nan),mask,torch.full_like(mask[:,:,:1,:1],present),int(min(8,max(2,round(ratio)))));noise=torch.cat([flow_noise(b,g,'iid') for g in gs]);p=generate(mdl,ex(f),ex(b),ex(s),ex(mask),noise,32)
  elif key=='v2':
   parent=F.avg_pool2d(co,factor);p,_=progressive_sample(mdl,ex(parent),ex(fine),ex(mask),spacing.expand(n,-1),gs,factor,steps=32,coarse_present=present)
  else:p,_=correctable_sample(mdl,ex(co),ex(fine),ex(mask),spacing.expand(n,-1),gs,factor,actual_ratio=ratio,steps=32,coarse_present=present,coarse_uncertain=uncertain)
  a.append(p[:,0].cpu().numpy())
 return np.concatenate(a)

def save_npz(p,**v):tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**v);tmp.replace(p)
@torch.inference_mode()
def run(role,rank,extra=False):
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;cal=role=='calibration';mset=load_all(cal);doc=rd(D/'FINAL_CASES.json');cases=rd(D/'EXTERNAL_STRICT_CASES.json')['cases'] if extra else [c for c in doc['GEBCO'] if c['role']==role]+([] if cal else doc['external']);out=O/('external_strict_test' if extra else role);out.mkdir(exist_ok=True);multipliers=None if cal else rd(O/'CALIBRATION.json')['multipliers']
 for c in cases[rank::2]:
  path=Path(c['path']);assert sha(path)==c['sha256'];v=np.load(path);z=v['z'];q=v['q'];sp=(float(v['dx']),float(v['dy']));tr=Affine(*v['transform'][:6]);crs=str(v['crs']);seed=c['seed'];n=len(z);band=np.ones_like(q);band[:,int(n*.3125):int(n*.6875)]=False;m=q&band;y=tensor(z);mask=tensor(m)
  for condition in CONDITIONS:
   p=out/(c['id']+'_'+condition+'.json');npz=p.with_suffix('.npz');
   if p.exists() and npz.exists():continue
   present=condition!='VF';uncertain=condition=='real_product';s=4 if condition=='fusion4' else 8 if condition=='fusion8' else 16
   if uncertain:
    raw,ratio=actual_coarse(c,z,sp,tr,crs);co=raw+float(np.mean((z-raw)[m])) # observation-only fixed constant mismatch estimate, common to every method
   elif present:ratio=float(s);co=F.interpolate(F.avg_pool2d(y,s),size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy()
   else:ratio=16.;co=np.zeros_like(z)
   preds={k:draw(mset[k],k,z,m,co,ratio,sp,seed,present,uncertain) for k in (('v231',) if cal else ('v1','v2','v21b','v231'))}
   if not cal:
    f,b,sc=prepare_inputs(tensor(co),torch.where(mask,y,torch.nan),mask,torch.full_like(mask[:,:,:1,:1],present),int(min(8,max(2,round(ratio)))));preds['regression']=regress(mset['regression'],f,b,sc,mask)[:,0].cpu().numpy();preds['srtm_style']=b[:,0].cpu().numpy()
    if present:preds['bicubic']=np.where(m,z,co)[None]
    if condition in ('fusion4','fusion8'):
     low=F.avg_pool2d(y,s);ce,sc=norm(low)
     with torch.autocast('cuda',dtype=torch.bfloat16):pr=mset[f'swin{s}']((low-ce)/sc)
     pr=(pr.float()*sc+ce)[0,0].cpu().numpy();preds['swinir']=np.where(m,z,pr)[None]
    if condition=='VF':preds['diffdem']=diff_prediction(mset['diffdem'],y,mask,seed,k=4,steps=1000)
   scores={k:score(a,z,q,m,sp,seed,None if cal or k!='v231' else multipliers.get(condition)) for k,a in preds.items()};save_npz(npz,reference=z,quality=q,mask=m,coarse=co,dx=sp[0],dy=sp[1],**preds);save(p,dict(id=c['id'],group=c['group'],source=c['source'],condition=condition,role=role,ratio=ratio,metrics=scores));print(role,c['source'],c['id'],condition,round(scores['v231']['mean']['rmse'],2),flush=True)

def calibrate():
 d=rd(D/'FINAL_CASES.json');n=sum(r['role']=='calibration' for r in d['GEBCO']);assert n==9;r=[rd(p) for p in (O/'calibration').glob('*.json')];assert len(r)==n*len(CONDITIONS);mult={};sc={};rank=math.ceil((n+1)*.9)
 for k in CONDITIONS:
  a=sorted(x['metrics']['v231']['group_cal_score'] for x in r if x['condition']==k);assert len(a)==n;sc[k]=a;mult[k]=float(a[rank-1]) if rank<=n else None
 save(O/'CALIBRATION.json',dict(n_groups=n,rank=rank,multipliers=mult,scores=sc,scope='90% group exchangeability for at least 90% within-group pixels, empirical rank; not guarantee under external transfer; no test prediction used'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--role',choices=['calibration','test','calibrate'],required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--extra',action='store_true');a=p.parse_args();calibrate() if a.role=='calibrate' else run(a.role,a.rank,a.extra)
