"""Additional retrospective, acquisition-time-separated bathymetric update; zero training.
Only reuse nine already opened benchmark windows, fixed masks, and historical GEBCO version.
"""
import argparse, csv, hashlib, json, math, re
from pathlib import Path
import numpy as np

O=Path('outputs/tgrs_temporal_update_v1')
B=Path('outputs/tgrs_benchmark_p0_v1')
F=Path('outputs/tgrs_v231_final')
S=Path('outputs/tgrs_fair_sr3_ddpm_v1')
URL='https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2014/30_second_grid/GEBCO_2014_2D.nc'
DATES={
 'PD19MH02':('2019-08-25','2019-08-26','https://www.ngdc.noaa.gov/ships/pressure_drop/PD19MH02_mb.html'),
 'PD19T201':('2019-04-09','2019-04-10','https://www.ngdc.noaa.gov/ships/pressure_drop/PD19T201_mb.html'),
 'AG_MCMI_22_02':('2022-06-14','2023-04-14','https://www.ngdc.noaa.gov/ships/amy_gale/AG_MCMI_22_02_mb.html'),
}
CONDS=['miss20_real','miss40_real','miss60_real','miss80_real']
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
 return h.hexdigest()
def save(p,d):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def npz(p,**kw):
 t=p.with_suffix('.tmp.npz');np.savez_compressed(t,**kw);t.replace(p)

def historical(c,v):
 import requests
 from affine import Affine
 from rasterio.warp import reproject,Resampling
 from rasterio.crs import CRS
 west,south,east,north=c['bounds']; step=1/120
 # Cell centers, ascending geodetic coordinates, four native cells margin.
 yi=[max(0,math.floor((south+90)/step)-4),min(21599,math.ceil((north+90)/step)+4)]
 xi=[max(0,math.floor((west+180)/step)-4),min(43199,math.ceil((east+180)/step)+4)]
 u=URL+f'.ascii?elevation[{yi[0]}:1:{yi[1]}][{xi[0]}:1:{xi[1]}]'
 path=O/'historical_source'/(c['id']+'.ascii')
 if not path.exists():
  r=requests.get(u,timeout=45);r.raise_for_status();path.write_bytes(r.content)
 t=path.read_text()
 rows=[row for row in t.splitlines() if re.match(r'^\[\d+\],',row)]
 values=np.array([[int(x) for x in row.split(',')[1:]] for row in rows],np.float32)
 assert values.shape==(yi[1]-yi[0]+1,xi[1]-xi[0]+1)
 lat=np.fromstring(t.split('elevation.lat[')[1].split('\n',1)[1].splitlines()[0],sep=',')
 lon=np.fromstring(t.split('elevation.lon[')[1].split('\n',1)[1].splitlines()[0],sep=',')
 assert len(lat)==values.shape[0] and len(lon)==values.shape[1]
 np.testing.assert_allclose(lat,-90+(np.arange(yi[0],yi[1]+1)+.5)*step,atol=1e-8)
 np.testing.assert_allclose(lon,-180+(np.arange(xi[0],xi[1]+1)+.5)*step,atol=1e-8)
 # Geographic reprojection only; do not claim a full vertical datum transformation.
 dst=np.full(v['z'].shape,np.nan,np.float32)
 reproject(values[::-1].copy(),dst,src_transform=Affine(step,0,lon[0]-step/2,0,-step,lat[-1]+step/2),src_crs=CRS.from_epsg(4326),dst_transform=Affine(*v['transform'][:6]),dst_crs=CRS.from_user_input(str(v['crs'])),resampling=Resampling.bilinear,dst_nodata=np.nan)
 assert np.isfinite(dst).all()
 sp=(float(v['dx']),float(v['dy']));ratio=math.sqrt((111195/120)**2*math.cos(math.radians((south+north)/2))/(sp[0]*sp[1]))
 return dst,ratio,dict(url=u,source_ascii=str(path),source_sha256=sha(path),native_shape=list(values.shape),lat_bounds=[float(lat[0]),float(lat[-1])],lon_bounds=[float(lon[0]),float(lon[-1])])

def prepare():
 import requests
 O.mkdir(exist_ok=True);(O/'historical_source').mkdir(exist_ok=True);(O/'inputs').mkdir(exist_ok=True)
 # Archive official dataset version metadata and survey acquisition dates rather than download timestamp.
 das=O/'historical_source/GEBCO_2014.das'
 if not das.exists():
  r=requests.get(URL+'.das',timeout=45);r.raise_for_status();das.write_bytes(r.content)
 assert '20150318' in das.read_text()
 lock=read(B/'benchmark/BENCHMARK_LOCK.json')
 cases=[c for c in lock['cases'] if c['source'] in DATES];assert len(cases)==9
 final=read(F/'FINAL_LOCK.json');sr=read(S/'MODEL_LOCK.json')
 models={k:dict(path=final['checkpoints'][k],sha256=final['model_sha256'][k]) for k in ['v231','regression']}
 models['sr3_ddpm']=dict(path=sr['checkpoint'],sha256=sr['sha256'])
 for r in models.values():assert sha(r['path'])==r['sha256']
 records=[]
 for c in cases:
  assert sha(c['path'])==c['sha256'];v=np.load(c['path']);z,q=v['z'],v['q'].astype(bool)
  raw,ratio,src=historical(c,v)
  for cond in CONDS:
   prev=B/'bench_test'/(c['id']+'_'+cond+'.npz')
   with np.load(prev) as d:
    assert np.array_equal(z,d['reference']) and np.array_equal(q,d['quality'])
    m=d['mask'].astype(bool);modern=d['coarse'].copy()
   assert m.any() and (q&~m).any() and not (m&~q).any()
   offset=float(np.mean((z-raw)[m]));co=raw+offset
   p=O/'inputs'/(c['id']+'_'+cond+'.npz')
   npz(p,reference=z,quality=q,mask=m,coarse=co,raw_historical=raw,modern_coarse=modern,dx=v['dx'],dy=v['dy'],transform=v['transform'],crs=v['crs'])
   records.append(dict(id=c['id'],group=c['source'],condition=cond,seed=c['seed'],ratio=ratio,source=src,input=str(p),input_sha256=sha(p),reference_path=c['path'],reference_sha256=c['sha256'],archived_mask_source=str(prev),archived_mask_sha256=sha(prev),observed_offset_m=offset,missing=float((q&~m).sum()/q.sum())))
  print('Prepared',c['source'],c['id'],'true ratio',round(ratio,2),flush=True)
 d=dict(scope='retrospective historical-source condition; reuse all 9 previously opened geographically separated windows from three demonstrably later cruises, four original nested masks, no new sealed data; no training, no test-based model or case selection; historical coarse cannot contain these later acquisition measurements; earlier surveys of same terrain may be present. Not a prospective operational deployment or actual trackline time sequence.',product='GEBCO_2014 30 arc-second, version 20150318',release_reference='https://www.gebco.net/data-products/historical-data-sets',dataset=URL,version_metadata_sha256=sha(das),cruise_dates=DATES,excluded='FK008-T and HA1501 excluded from this fixed cohort by chronology not model performance',models=models,benchmark_lock_sha256=sha(B/'benchmark/BENCHMARK_LOCK.json'),mask_protocol_sha256=sha(B/'benchmark/MASK_PROTOCOL.json'),draws=16,steps_per_stage=32,conditions=records,limitations='Native vertical datum may differ; same observed-only constant offset applied to all fusion methods. Training imagery is contemporary and geospatially excluded but not historical-only. Coverage raw only: no new conformal guarantee.')
 save(O/'TEMPORAL_LOCK.json',d)
 print('LOCKED',len(records),'conditions')

def evaluate():
 import torch
 import learning.reliable_correctable_flow as R
 from learning.gebco_unet_flow import TerrainUNet
 from benchmark_eval import selected_draw,regsim,regression
 from final_v231_eval import score
 from sr3_ddpm_modes import install
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 lock=read(O/'TEMPORAL_LOCK.json');assert len(lock['conditions'])==36
 assert sha(B/'benchmark/BENCHMARK_LOCK.json')==lock['benchmark_lock_sha256']
 assert sha(B/'benchmark/MASK_PROTOCOL.json')==lock['mask_protocol_sha256']
 msets={}
 for k,v in lock['models'].items():
  assert sha(v['path'])==v['sha256']
  ck=torch.load(v['path'],map_location='cpu',weights_only=True)
  m=TerrainUNet(**ck['model_args']) if k=='regression' else R.CorrectableScaleUNet(ck['widths'])
  m.load_state_dict(ck['model']);msets[k]=m.cuda().to(memory_format=torch.channels_last).eval()
 prior=read(B/'REGSIM_DEV_PRIOR.json');out=O/'results';out.mkdir(exist_ok=True)
 cfm_step=R.soft_step
 for row in lock['conditions']:
  p=out/(row['id']+'_'+row['condition']+'.npz');j=p.with_suffix('.json')
  if p.exists() and j.exists():assert read(j)['input_sha256']==row['input_sha256'];continue
  assert sha(row['input'])==row['input_sha256'] and sha(row['reference_path'])==row['reference_sha256'] and sha(row['archived_mask_source'])==row['archived_mask_sha256']
  v=np.load(row['input']);z,q,m,co=v['reference'],v['quality'],v['mask'],v['coarse'];sp=float(v['dx']),float(v['dy']);ratio=row['ratio'];seed=row['seed']
  R.soft_step=cfm_step
  a,tc=selected_draw(msets['v231'],z,m,co,ratio,sp,seed,True,True)
  install();b,td=selected_draw(msets['sr3_ddpm'],z,m,co,ratio,sp,seed,True,True);R.soft_step=cfm_step
  rs,rr,base,meta=regsim(msets['regression'],z,q,m,co,ratio,True,True,seed,prior)
  preds=dict(historical_projected=np.where(m,z,co)[None],difference_fusion=base,regression=rr,correlated_regression=rs,softparent_cfm=a,sr3_ddpm=b)
  scores={k:score(x,z,q,m,sp,seed) for k,x in preds.items()}
  npz(p,reference=z,quality=q,mask=m,coarse=co,raw_historical=v['raw_historical'],modern_coarse=v['modern_coarse'],**preds)
  save(j,dict(id=row['id'],group=row['group'],condition=row['condition'],ratio=ratio,input_sha256=row['input_sha256'],scores=scores,cfm_seconds=tc,sr3_seconds=td,regsim=meta))
  print('DONE',row['group'],row['id'],row['condition'],{k:round(x['mean']['rmse'],3) for k,x in scores.items()},flush=True)
 report()

def report():
 lock=read(O/'TEMPORAL_LOCK.json');out=O/'results';rows=[read(out/(x['id']+'_'+x['condition']+'.json')) for x in lock['conditions']]
 assert len(rows)==36 and all(all(s['known_exact'] for s in x['scores'].values()) for x in rows)
 methods=list(rows[0]['scores'])
 records=[]
 for group in ['ALL',*DATES]:
  for cond in CONDS:
   sub=[r for r in rows if r['condition']==cond and (group=='ALL' or r['group']==group)]
   for method in methods:
    metrics=[x['scores'][method] for x in sub]
    records.append(dict(group=group,condition=cond,method=method,n=len(sub),rmse_m=float(np.mean([x['mean']['rmse'] for x in metrics])),normal_deg=float(np.mean([x['mean']['normal_deg'] for x in metrics]))))
 with open(O/'SUMMARY.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 lines=['# Chronologically independent retrospective bathymetric updating','',lock['scope'],'','Old source: GEBCO_2014 (20150318), 30 arc-sec. 3 cruises, 9 windows; 4 masks per window; fixed model checkpoints, K16 for stochastic methods. Equal cell masks for all methods. No new conformal guarantee.','', '| Missing condition | '+' | '.join(methods)+' |','|---|'+'---:|'*len(methods)]
 for cond in CONDS:
  rr={r['method']:r['rmse_m'] for r in records if r['group']=='ALL' and r['condition']==cond};lines.append('| '+cond+' | '+' | '.join(f'{rr[m]:.3f}' for m in methods)+' |')
 lines+=['','All scores are mean per-window RMSE (m), withheld cells only. The windows and nested conditions are correlated; cruise counts are not equivalent to 36 independent tests. All observations exactly preserved. See per-condition JSON for normal, HF, energy/variogram and raw coverage/width.', '',lock['limitations']]
 (O/'REPORT.md').write_text('\n'.join(lines)+'\n')
 save(O/'COMPLETE.json',dict(conditions=36,known_exact=True,lock_sha256=sha(O/'TEMPORAL_LOCK.json')))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('role',choices=['prepare','evaluate','report']);args=p.parse_args();globals()[args.role]()
