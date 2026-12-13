"""One-time role lock and quality-only acquisition of newly authorized final evaluation sources."""
import concurrent.futures,gzip,hashlib,json,math,re,time
from pathlib import Path
import numpy as np,rasterio,requests
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from audit_v23_global_tid import overlap,sha,rows
from data_module.gebco2026_pilot import ELEVATION,DOI
from train_gebco_unet_flow import save
O=Path('outputs/tgrs_v231_final');D=O/'data';D.mkdir(parents=True,exist_ok=True);P=Path('data/tgrs_v23_global_scale');OLD=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json')
CK={'v1':'outputs/gebco_unet_flow_standard_v1/best_ema.pt','regression':'outputs/gebco_method_ablation_v1/regression/best_ema.pt','v2':'outputs/tgrs_v2_scale_progressive_pilot/ema_020.pt','v21b':'outputs/tgrs_v21b_reliable_scale/ema_100.pt','v231':'outputs/tgrs_v231_global_scale/node075/ema.pt','swin4':'outputs/tgrs_delivery_v1/step1/swinir_x4/best_ema.pt','swin8':'outputs/tgrs_delivery_v1/step1/swinir_x8/best_ema.pt','diffdem':'outputs/tgrs_delivery_v1/step1/diffdem/best_ema.pt'}
SOURCES=[('EX2309','EX2309_MB_FNL_ChannelIslands_WGS84_25m_FPGT.tif.gz','https://data.ngdc.noaa.gov/platforms/ocean/ships/okeanos_explorer/EX2309/multibeam/data/version1/MB/'),('PD19TT02','Tonga_CUBE_75m_06072019.bag.gz','https://data.ngdc.noaa.gov/platforms/ocean/ships/pressure_drop/PD19TT02/multibeam/data/version2/products/'),('PD20JT01','JapanTrench_CUBE_100m.bag.gz','https://data.ngdc.noaa.gov/platforms/ocean/ships/pressure_drop/PD20JT01/multibeam/data/version2/products/'),('PD19ST02','SST_ALL_75m.bag.gz','https://data.ngdc.noaa.gov/platforms/ocean/ships/pressure_drop/PD19ST02/multibeam/data/version2/products/'),('PD20YT01','Yap2020_CUBE_100m.bag.gz','https://data.ngdc.noaa.gov/platforms/ocean/ships/pressure_drop/PD20YT01/multibeam/data/version2/products/')]
def exclusions():
 g=rows(Path('data/gebco2026_reference_12k_v1/references.jsonl'))+rows(P/'partial_references.jsonl');h=rows(Path('data/tgrs_v2_training_surveys/references.jsonl'))+rows(Path('data/tgrs_v2_training_surveys/references128.jsonl'))+[x for s in (128,256) for x in rows(P/f'noaa_surveys/references{s}_qa.jsonl') if x['visual_qc_flag']!='quarantine_obvious_block_or_grid_artifact'];ext=json.loads(Path('data/external_survey_v1/manifest.json').read_text())['cases'];return [x['bounds'] for x in g+h]+[x['bounds_wgs84'] for x in ext]
def freeze():
 if (O/'FINAL_LOCK.json').exists():return json.loads((O/'FINAL_LOCK.json').read_text())
 old=json.loads(OLD.read_text());g=old['new_gebco_candidates'];assert len(g)==25;cal=[r for r in g if r['role']=='new_calibration_candidate'];test=[r for r in g if r['role']=='new_test_candidate'];assert len(cal)==7 and len(test)==18
 # Pre-elevation deterministic assignment: retain previous seven, promote first 3 by existing frozen rank for 10 calibration groups. No model or elevation consulted.
 test.sort(key=lambda x:x['rank']);cal+=test[:3];test=test[3:];gg=[dict(**r,final_role=role) for role,rs in [('calibration',cal),('test',test)] for r in rs];ex=exclusions();assert all(not any(overlap(r['bounds'],b) for b in ex) for r in gg)
 catalog={r['attributes']['SURVEY_NAME']:r for r in rows(P/'noaa_product_candidates.jsonl')};train={r['survey'] for r in rows(P/'noaa_surveys/TRAIN_ONLY_SURVEY_LOCK_ADDENDUM.jsonl')};ext=[]
 for name,f,url in SOURCES:
  r=catalog[name];assert name not in train and not any(overlap(r['bounds'],b) for b in ex);ext.append(dict(survey=name,filename=f,url=url+f,catalog_bounds=r['bounds'],metadata_url=r['attributes']['DOWNLOAD_URL']))
 lock=dict(status='FINAL_MODEL_SELECTION_BY_USER_OVERRIDE',selected='v231',model_sha256={k:sha(Path(v)) for k,v in CK.items()},checkpoints=CK,original_candidate_lock_sha256=sha(OLD),training_lock_sha256=sha(P/'v231_training/TRAIN_LOCK.json'),GEBCO=gg,external_priority=ext,external_target=3,quality_only_rule='finite negative native grid, original nonnodata complete center; TID>=95% for GEBCO; external no more than .8 unchanged-neighbor fraction, no visual gross tile-grid/stripe, >1m relief; native 128 nonoverlapping windows up to 4 per independently selected survey, deterministic hash order, no model outputs used for selection',calibration='group score: within-group 90th percentile of max(lo-y,y-hi,0)/max(sd,10m); split conformal rank ceil((n+1)*.9); if rank exceeds n, no finite group-level guarantee; per condition separate; do not recalibrate after any test',comparisons='fusion4/8: bicubic, observation-innovation fusion, regression, SwinIR SR+known overwrite, v1/v2/v21b/v231; Diff-DEM native VF independent of coarse, also display VF-only comparator explicitly. No new training; 16 draws CFM; Diff-DEM native 1000 steps, 4 draws for runtime, not matched ensemble size.');save(O/'FINAL_LOCK.json',lock);return lock

def gcase(r):
 cid=hashlib.sha256(r['group_id'].encode()).hexdigest()[:16];path=D/(cid+'.npz');meta=dict(id=cid,group=r['group_id'],role=r['final_role'],source='GEBCO2026',bounds=r['bounds'],seed=int(hashlib.sha256(cid.encode()).hexdigest()[:7],16));
 if path.exists():return dict(**meta,status='ok',path=str(path),sha256=sha(path))
 try:
  with rasterio.open(Path('data/raw/gebco2026')/r['tid_file']) as t:
   win=Window(r['col']+128,r['row']+128,256,256);q=t.read(1,window=win)==11;tr=t.window_transform(win);b=t.window_bounds(win)
  with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='25',GDAL_HTTP_MAX_RETRY='2'):
   with rasterio.open(ELEVATION) as ds:
    ew=ds.window(*b).round_offsets(op='round').round_lengths();assert ds.window_transform(ew).almost_equals(tr,precision=1e-8);z=ds.read(1,window=ew).astype(np.float32)
  if z.shape!=(256,256) or not np.isfinite(z).all() or z.max()>=0 or z.min()<-12000 or q.mean()<.95:return dict(**meta,status='quality_rejected')
  lat=(b[1]+b[3])/2;dx=111195/240*math.cos(math.radians(lat));dy=111195/240;np.savez_compressed(path,z=z,q=q,dx=dx,dy=dy,transform=np.array(tr),crs='EPSG:4326');return dict(**meta,status='ok',path=str(path),sha256=sha(path))
 except Exception as e:return dict(**meta,status='failed',error=repr(e))

def ext_source(r,ex):
 root=D/'external_sources';root.mkdir(exist_ok=True);archive=root/r['filename'];native=root/r['filename'][:-3]
 try:
  if not archive.exists():
   with requests.get(r['url'],stream=True,timeout=(20,100)) as resp:
    resp.raise_for_status();tmp=archive.with_suffix('.partial');
    with tmp.open('wb') as out:
     for b in resp.iter_content(1024*1024):out.write(b)
    tmp.replace(archive)
  if not native.exists():
   with gzip.open(archive,'rb') as a,native.open('wb') as b:
    import shutil;shutil.copyfileobj(a,b)
  candidates=[]
  with rasterio.open(native) as ds:
   assert ds.crs is not None and ds.dtypes[0] in ('float32','float64','int16','int32');b=list(transform_bounds(ds.crs,'EPSG:4326',*ds.bounds,densify_pts=21));assert b[2]-b[0]<180 and not any(overlap(b,x) for x in ex),'source footprint overlap'
   for i in range(0,ds.height-127,1024):
    for j in range(0,ds.width-127,1024):
     h=min(ds.height-i,1024)//128*128;w=min(ds.width-j,1024)//128*128
     if min(h,w)<128:continue
     z0=ds.read(1,window=Window(j,i,w,h),masked=True);z=np.asarray(z0.data,np.float32);valid=~np.ma.getmaskarray(z0)&np.isfinite(z)&(z<0)&(z>=-12000);good=valid.reshape(h//128,128,w//128,128).all((1,3))
     for a,c in zip(*np.where(good)):
      v=z[a*128:(a+1)*128,c*128:(c+1)*128];eq=(np.mean(np.diff(v,axis=0)==0)+np.mean(np.diff(v,axis=1)==0))/2
      if eq>=.8 or np.percentile(v,95)-np.percentile(v,5)<1:continue
      win=Window(j+c*128,i+a*128,128,128);bb=list(transform_bounds(ds.crs,'EPSG:4326',*ds.window_bounds(win),densify_pts=9));lat=(bb[1]+bb[3])/2;dx=abs(ds.transform.a)*(111195*math.cos(math.radians(lat)) if ds.crs.is_geographic else 1);dy=abs(ds.transform.e)*(111195 if ds.crs.is_geographic else 1)
      if not 23<=max(dx,dy)<=120:continue
      cid=hashlib.sha256(f"{r['survey']}:{win.row_off}:{win.col_off}".encode()).hexdigest()[:16];candidates.append((cid,win,bb,dx,dy,float(eq)))
   candidates.sort(key=lambda x:x[0]);candidates=candidates[:4];rr=[]
   for cid,win,bb,dx,dy,eq in candidates:
    z=ds.read(1,window=win).astype(np.float32);path=D/(cid+'.npz');np.savez_compressed(path,z=z,q=np.ones_like(z,bool),dx=dx,dy=dy,transform=np.array(ds.window_transform(win)),crs=str(ds.crs));rr.append(dict(id=cid,group=r['survey'],role='external_test',source=r['survey'],bounds=bb,seed=int(cid[:7],16),status='ok',path=str(path),sha256=sha(path),adjacent_equal=eq))
   return dict(**r,status='candidate' if len(rr)>=2 else 'quality_rejected',actual_bounds=b,crs=str(ds.crs),shape=list(ds.shape),source_sha256=sha(native),cases=rr)
 except Exception as e:return dict(**r,status='failed',error=repr(e),cases=[])

def main():
 lock=freeze();ex=exclusions()+[r['bounds'] for r in lock['GEBCO']];
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
  gr=list(pool.map(gcase,lock['GEBCO']))
 save(D/'gebco_manifest.json',gr);print('GEBCO',[(x['role'],x['status']) for x in gr],flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:er=list(pool.map(lambda r:ext_source(r,ex),lock['external_priority']))
 save(D/'external_candidates.json',er);print('external',[(x['survey'],x['status'],len(x['cases']),x.get('error')) for x in er],flush=True)
 # Save a quality-only montage before any model prediction; final source lock chosen by QA.
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 ok=[r for r in er if r['status']=='candidate'];fig,axs=plt.subplots(max(1,len(ok)),4,figsize=(9,2.4*max(1,len(ok))),squeeze=False,constrained_layout=True)
 for i,r in enumerate(ok):
  for j,a in enumerate(axs[i]):
   a.axis('off')
   if j>=len(r['cases']):continue
   c=r['cases'][j];z=np.load(c['path'])['z'];gy,gx=np.gradient(z);a.imshow((.7+.5*gx+.5*gy)/np.sqrt(1+gx*gx+gy*gy),cmap='gray',vmin=-.3,vmax=.9);a.set_title(r['survey']+' '+c['id'][:5],fontsize=7)
 fig.savefig(D/'external_quality.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
