"""Strict metadata/raster extent exclusion, native complete references, reference-only QC."""
import json,hashlib,math,concurrent.futures,gzip,shutil,requests
from pathlib import Path
import numpy as np,rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from audit_v23_global_tid import overlap
from train_gebco_unet_flow import save
from final_v231_prepare import sha
O=Path('outputs/tgrs_benchmark_p0_v1/benchmark');D=O/'references';D.mkdir(exist_ok=True);S=O/'sources';S.mkdir(exist_ok=True)
def rd(p):return json.loads(p.read_text())
def eligible_file(a):
 n=a['name'].lower()
 return n.endswith(('.bag.gz','.tif.gz','.tiff.gz','.bag','.tif','.tiff')) and not any(x in n for x in ('uncert','backsct','_bs.','junction','crossline','_bs_'))
def acquire(r,ex):
 files=[x for x in r['possible_raster_or_numeric_grids'] if eligible_file(x)]
 # By product names first (native spacing hints, elevation, then deterministic URL).
 files.sort(key=lambda a:(0 if a['filename_m_spacing_claim'] else 1,0 if a['name'].lower().endswith('.tif.gz') else 1,a['name']))
 attempts=[]
 for a in files[:4]:
  try:
   base=S/r['survey'];base.mkdir(exist_ok=True);arc=base/a['name'];native=base/(a['name'][:-3] if a['name'].endswith('.gz') else a['name'])
   if not arc.exists():
    with requests.get(a['url'],stream=True,timeout=(15,90)) as res:
     res.raise_for_status();size=int(res.headers.get('Content-Length','0'));assert not size or size<1_000_000_000,'source exceeds 1GB transfer bound'
     tmp=arc.with_suffix('.partial');n=0
     with tmp.open('wb') as out:
      for block in res.iter_content(1048576):
       n+=len(block);assert n<1_000_000_000;out.write(block)
     tmp.replace(arc)
   if native!=arc and not native.exists():
    tmp=native.with_suffix('.partial')
    with gzip.open(arc,'rb') as src,tmp.open('wb') as dst:shutil.copyfileobj(src,dst)
    tmp.replace(native)
   with rasterio.open(native) as ds:
    assert ds.crs is not None;bb=list(transform_bounds(ds.crs,'EPSG:4326',*ds.bounds,densify_pts=21));assert bb[2]-bb[0]<180 and not any(overlap(bb,e) for e in ex),'actual raster overlaps exclusion'
    lat=(bb[1]+bb[3])/2;dx=abs(ds.transform.a)*(111195*math.cos(math.radians(lat)) if ds.crs.is_geographic else 1);dy=abs(ds.transform.e)*(111195 if ds.crs.is_geographic else 1)
    assert 8<=min(dx,dy) and max(dx,dy)<=120,'outside declared 8–120m native scope'
    n=64 if r['survey']=='HA1501' else 128;stride=4 if n==64 else 32;cs=[]
    # Exhaustive 32-pixel stride complete-window search, with overlapped read blocks.
    # Align starts to the global stride; reference-only quality and no overlaps between selected windows.
    for i in range(0,ds.height-n+1,n*4):
     for j in range(0,ds.width-n+1,n*4):
      h=min(ds.height-i,n*5);w=min(ds.width-j,n*5)
      if min(h,w)<n:continue
      a0=ds.read(1,window=Window(j,i,w,h),masked=True);z=np.asarray(a0.data,np.float32);valid=~np.ma.getmaskarray(a0)&np.isfinite(z)&(z<0)&(z>=-12000)
      integral=np.pad(valid.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1);a1=integral[n:,n:]-integral[:-n,n:]-integral[n:,:-n]+integral[:-n,:-n]
      yi,xi=np.where(a1[:n*4:stride,:n*4:stride]==n*n)
      for yy,xx in zip(yi,xi):
       y,x=int(yy*stride),int(xx*stride);z0=z[y:y+n,x:x+n];eq=float((np.mean(np.diff(z0,axis=0)==0)+np.mean(np.diff(z0,axis=1)==0))/2);rel=float(np.percentile(z0,95)-np.percentile(z0,5))
       if eq>=.8 or rel<.5:continue
       win=Window(j+x,i+y,n,n);cid=hashlib.sha256(f'{r["survey"]}:{a["name"]}:{win.row_off}:{win.col_off}'.encode()).hexdigest()[:16];cs.append((cid,win,rel,eq))
    assert len(cs)>=2,'fewer than two complete windows'
    cs.sort(key=lambda x:x[2]);select=[]
    for b in np.array_split(np.array(cs,dtype=object),min(4,len(cs))):
     for c in sorted(b,key=lambda x:x[0]):
      if all(abs(c[1].row_off-v[1].row_off)>=n or abs(c[1].col_off-v[1].col_off)>=n for v in select):select.append(c);break
    assert len(select)>=2,'fewer than two nonoverlapping complete windows'
    out=[]
    for cid,win,rel,eq in select:
     z=ds.read(1,window=win).astype(np.float32);b=list(transform_bounds(ds.crs,'EPSG:4326',*ds.window_bounds(win),densify_pts=9));tr=ds.window_transform(win);lat=(b[1]+b[3])/2;x=abs(tr.a)*(111195*math.cos(math.radians(lat)) if ds.crs.is_geographic else 1);y=abs(tr.e)*(111195 if ds.crs.is_geographic else 1);p=D/(cid+'.npz');np.savez_compressed(p,z=z,q=np.ones_like(z,bool),dx=x,dy=y,transform=np.array(tr),crs=str(ds.crs));out.append(dict(id=cid,group=r['survey'],source=r['survey'],bounds=b,dx_m=x,dy_m=y,path=str(p),sha256=sha(p),seed=int(cid[:7],16),relief_m=float(rel),adjacent_equal=float(eq),native_size=n))
    return dict(survey=r['survey'],status='candidate',metadata_url=r['metadata_url'],survey_id=r['survey_id'],source_url=a['url'],source_sha256=sha(native),source_path=str(native),actual_bounds=bb,cases=out,attempts=attempts)
  except Exception as e:attempts.append(dict(file=a['name'],error=repr(e)));print(r['survey'],a['name'],repr(e),flush=True)
 return dict(survey=r['survey'],status='rejected',cases=[],attempts=attempts)
def main():
 ex=rd(O/'GEOGRAPHY_EXCLUSIONS.json')['bounds'];rs=[r for r in rd(O/'GRID_CATALOG.json')['candidates'] if any(eligible_file(a) for a in r['possible_raster_or_numeric_grids'])];save(O/'ACQUISITION_LOCK.json',dict(scope='reference-only data acquisition; eligible catalog strict geographic source safety; no model outcomes',candidates=rs,selection='per survey first valid source file; choose up to four relief strata by hash; visual accept/reject before inference'))
 old=rd(O/'ACQUISITION_RESULTS.json')['results'] if (O/'ACQUISITION_RESULTS.json').exists() else []
 out=[r for r in old if r['status']=='candidate'];done={r['survey'] for r in out};rs=[r for r in rs if r['survey'] not in done]
 save(O/'ACQUISITION_RETRY_PROTOCOL.json',dict(scope='pre-model reference-only retry; 128 native pixel window and stride32 instead of coarse nonoverlap grid; earlier successful candidates preserved; reject overlapping selected windows'))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
  fut={pool.submit(acquire,r,ex):r for r in rs}
  for f in concurrent.futures.as_completed(fut):
   a=f.result();out.append(a);save(O/'ACQUISITION_RESULTS.json',dict(results=out));print(a['survey'],a['status'],len(a['cases']),flush=True)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from scipy.ndimage import gaussian_filter
 ok=sorted((r for r in out if r['status']=='candidate'),key=lambda x:x['survey']);fig,axs=plt.subplots(max(1,len(ok))*2,4,figsize=(12,4*max(1,len(ok))),squeeze=False,constrained_layout=True)
 for i,r in enumerate(ok):
  for j in range(4):
   for a in axs[2*i:2*i+2,j]:a.axis('off')
   if j>=len(r['cases']):continue
   c=r['cases'][j];v=np.load(c['path']);z=v['z'];gy,gx=np.gradient(z,float(v['dy']),float(v['dx']));sh=(.7+.5*gx+.5*gy)/np.sqrt(1+gx*gx+gy*gy);axs[2*i,j].imshow(sh,cmap='gray',vmin=.25,vmax=1);axs[2*i,j].set_title(r['survey']+' '+c['id'][:5]);h=z-gaussian_filter(z,2);l=max(.5,np.percentile(abs(h),98));axs[2*i+1,j].imshow(h,cmap='RdBu_r',vmin=-l,vmax=l)
 fig.savefig(O/'reference_only_QA.png',dpi=140)
if __name__=='__main__':main()
