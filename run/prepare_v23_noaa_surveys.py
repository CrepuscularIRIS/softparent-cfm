"""Acquire one pre-locked numeric candidate per independent NOAA survey; train-only partial bank.
No interpolation/upsampling; direct native windows and verified geographic isolation.
"""
import concurrent.futures,gzip,hashlib,json,math,re,shutil,time
from pathlib import Path
import requests,numpy as np,rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from audit_v23_global_tid import ROOT,rows,sha,overlap
from prepare_v23_fresh_gebco import exclusions
BANK=ROOT/'noaa_surveys';BANK.mkdir(exist_ok=True);RAW=BANK/'native';RAW.mkdir(exist_ok=True);LOCK=BANK/'TRAIN_ONLY_SURVEY_LOCK_ADDENDUM.jsonl'
EX=exclusions()[1]

def file_rank(x):
    n=x['name'].lower();is_tif=bool(re.search(r'\.tiff?(?:\.gz)?$',n));return (int(is_tif),int('floatpoint' in n or 'fpgt' in n or '_fp.' in n),int('all' in n or 'mosaic' in n or 'final' in n or 'fnl' in n),int('bathy' in n or 'cube' in n),-x['filename_m_spacing_claim'],n)
def choose():
    rs=rows(ROOT/'noaa_grid_file_candidates.jsonl');out=[]
    for r in rs:
        fs=[x for x in r['possible_raster_or_numeric_grids'] if x['filename_m_spacing_claim'] and re.search(r'\.(?:tiff?|bag)(?:\.gz)?$',x['name'].lower()) and not any(y in x['name'].lower() for y in ('uncertain','backscatter','reference','difference','slope','hillshade','contour','intensity','uncertainity','shade','sidescan'))]
        if not fs:continue
        fs.sort(key=file_rank,reverse=True);x=fs[0]
        assert not any(overlap(r['bounds'],b) for b in EX)
        out.append(dict(survey=r['survey'],survey_id=r['survey_id'],catalog_bounds=r['bounds'],metadata_url=r['metadata_url'],role='train_candidate',file=x))
    assert len({x['survey_id'] for x in out})==len(out);LOCK.write_text(''.join(json.dumps(r)+'\n' for r in out));print('locked NOAA',len(out),flush=True);return out

def acquire(r):
    if r.get('skip_reason'):return dict(**r,status='source_failed_or_rejected',error=r['skip_reason'])
    if re.search(r'(?:^|[_-])bs(?:[_-]|\.)',r['file']['name'].lower()):return dict(**r,status='source_failed_or_rejected',error='backscatter product')
    local=RAW/str(r['survey_id']);local.mkdir(exist_ok=True);file=r['file'];name=file['name'];archive=local/name;native=local/(name[:-3] if name.endswith('.gz') else name);meta=local/'source.json'
    if meta.exists() and native.exists():
        existing=json.loads(meta.read_text())
        if existing['file']['url']==file['url']:return existing
    try:
        if not archive.exists():
            temp=archive.with_suffix(archive.suffix+'.partial')
            for attempt in range(3):
                try:
                    with requests.get(file['url'],stream=True,timeout=(20,90)) as resp:
                        resp.raise_for_status();assert 'html' not in resp.headers.get('Content-Type','').lower()
                        lng=int(resp.headers.get('Content-Length') or 0)
                        # Storage budget is >250GiB; this pilot is deliberately bounded per source.
                        if lng>800_000_000:raise ValueError(f'compressed product >800MB partial acquisition cap: {lng}')
                        with temp.open('wb') as w:
                            for chunk in resp.iter_content(1024*1024):
                                w.write(chunk)
                                if w.tell()>800_000_000:raise ValueError('product exceeded 800MB acquisition cap')
                    temp.replace(archive);break
                except Exception:
                    if temp.exists():temp.unlink()
                    if attempt==2:raise
                    time.sleep(2)
        if name.endswith('.gz') and not native.exists():
            temp=native.with_suffix(native.suffix+'.partial')
            with gzip.open(archive,'rb') as i,temp.open('wb') as o:
                while True:
                    b=i.read(1024*1024)
                    if not b:break
                    o.write(b)
                    if o.tell()>5_000_000_000:raise ValueError('expanded product exceeded 5GB acquisition cap')
            temp.replace(native)
        with rasterio.open(native) as ds:
            if ds.crs is None or ds.count<1:raise ValueError('missing CRS or elevation band')
            if ds.transform.b!=0 or ds.transform.d!=0:raise ValueError('non-axis-aligned raster')
            bounds=list(transform_bounds(ds.crs,'EPSG:4326',*ds.bounds,densify_pts=21));
            if bounds[2]-bounds[0]>180 or any(overlap(bounds,b) for b in EX):raise ValueError(f'actual raster footprint intersects exclusion/ambiguous longitude: {bounds}')
            if ds.crs.is_projected and ds.crs.linear_units.lower() not in ('metre','meter','metres','meters'):raise ValueError(f'non-metre projected units {ds.crs.linear_units}')
            if not (ds.crs.is_projected or ds.crs.is_geographic):raise ValueError('unsupported CRS')
            tags=ds.tags();band=ds.tags(1);unit=ds.units[0] if ds.units else None
            # For signed topography use only negative measured ocean pixels, never flip sign heuristically.
            out=dict(**r,status='native_metadata_verified',native_path=str(native),native_sha256=sha(native),archive_sha256=sha(archive),native_bounds=bounds,crs=str(ds.crs),affine=list(ds.transform)[:6],shape=[ds.height,ds.width],border_nodata=ds.nodata,dtype=ds.dtypes[0],unit=unit,band_description=ds.descriptions[0],tags=tags,band_tags=band)
            if ds.dtypes[0] not in ('float32','float64','int16','int32'):raise ValueError(f'not scalar numerical elevation: {ds.dtypes[0]}')
            if ds.count!=1 and ds.driver!='BAG':raise ValueError(f'multiband TIFF potentially rendered image: {ds.count}')
        meta.write_text(json.dumps(out,default=str)+'\n');print('SOURCE',r['survey'],out['shape'],out['dtype'],archive.stat().st_size,flush=True);return out
    except Exception as e:print('REJECT SOURCE',r['survey'],repr(e),flush=True);return dict(**r,status='source_failed_or_rejected',error=repr(e))

def spacing(ds,bounds):
    if ds.crs.is_projected:return abs(ds.transform.a),abs(ds.transform.e)
    lat=(bounds[1]+bounds[3])/2;return abs(ds.transform.a)*111195*math.cos(math.radians(lat)),abs(ds.transform.e)*111195

def scan_source(r):
    # Returns complete valid 256 and 128 windows in disjoint aligned grid. The native
    # raster itself remains untouched and no resampling is used. At most one product per survey.
    out=[];p=Path(r['native_path'])
    with rasterio.open(p) as ds:
        h,w=ds.height,ds.width
        for i in range(0,h-127,1024):
            for j in range(0,w-127,1024):
                nh=min(h-i,1024)//128*128;nw=min(w-j,1024)//128*128
                if min(nh,nw)<128:continue
                z0=ds.read(1,window=Window(j,i,nw,nh),masked=True);z=np.asarray(z0.data,np.float32);valid=~np.ma.getmaskarray(z0)&np.isfinite(z)&(z<0)&(z>=-12000);occup=np.zeros((nh//128,nw//128),bool)
                small=valid.reshape(nh//128,128,nw//128,128).all((1,3));
                def add(a,b,size):
                    win=Window(j+b*128,i+a*128,size,size);native_bounds=ds.window_bounds(win);bounds=list(transform_bounds(ds.crs,'EPSG:4326',*native_bounds,densify_pts=9));dx,dy=spacing(ds,bounds)
                    # Physical meter spacing is recorded. Allow 5% nominal grid rounding; no upsampling.
                    if not (min(dx,dy)>0 and 23.75<=max(dx,dy)<=105):return False
                    zz=np.ascontiguousarray(z[a*128:a*128+size,b*128:b*128+size]);
                    if np.ptp(zz)<.01:return False
                    out.append(dict(survey=r['survey'],survey_id=r['survey_id'],source_sha256=r['native_sha256'],source_path=r['native_path'],source_url=r['file']['url'],row=int(win.row_off),col=int(win.col_off),size=size,bounds=bounds,dx_m=dx,dy_m=dy,center_pixel_sha256=hashlib.sha256(zz.tobytes()).hexdigest()));return True
                for a in range(0,nh//128-1,2):
                    for b in range(0,nw//128-1,2):
                        if small[a:a+2,b:b+2].all() and add(a,b,256):occup[a:a+2,b:b+2]=True
                for a,b in zip(*np.where(small&~occup)):add(int(a),int(b),128)
    return out,dict(survey=r['survey'],grid_windows=len(out),native_spacing_claim=r['file']['filename_m_spacing_claim'])

def reduce_overlap(rs):
    # Hash/footprint dedup across distinct survey IDs. For different geographic
    # CRS, >25% overlap of smaller geographic bbox is rejected conservatively.
    from collections import defaultdict
    bins=defaultdict(list);keep=[];hashes=set();rejected=0
    def grid(b):
        x,y,X,Y=b
        for i in range(math.floor(x*4),math.floor(X*4)+1):
            for j in range(math.floor(y*4),math.floor(Y*4)+1):yield i,j
    for r in rs:
        b=r['bounds'];area=(b[2]-b[0])*(b[3]-b[1]);near={i for k in grid(b) for i in bins[k]};dup=r['center_pixel_sha256'] in hashes
        if not dup:
            for i in near:
                o=keep[i]
                if o['survey_id']==r['survey_id']:continue
                a=o['bounds'];aa=(a[2]-a[0])*(a[3]-a[1]);inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));
                if inter>.25*min(area,aa):dup=True;break
        if dup:rejected+=1;continue
        for k in grid(b):bins[k].append(len(keep))
        keep.append(r);hashes.add(r['center_pixel_sha256'])
    return keep,rejected

def main():
    rs=rows(LOCK) if LOCK.exists() else choose();assert all(r['role']=='train_candidate' and not any(overlap(r['catalog_bounds'],b) for b in EX) for r in rs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:acquired=list(pool.map(acquire,rs))
    sources=BANK/'source_receipts.jsonl';sources.write_text(''.join(json.dumps(r,default=str)+'\n' for r in acquired));usable=[r for r in acquired if r['status']=='native_metadata_verified'];allrows=[];per=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for r,f in zip(usable,pool.map(scan_source,usable)):
            candidates,meta=f;allrows.extend(candidates);per.append(meta);print('WINDOWS',r['survey'],len(candidates),flush=True)
    # Select 256 before 128 across distinct sources. No repeated translations of old windows.
    allrows.sort(key=lambda r:(-r['size'],str(r['survey_id']),r['row'],r['col']));accepted,drop=reduce_overlap(allrows);n128=[];n256=[]
    for size in (128,256):
        items=[r for r in accepted if r['size']==size];p=BANK/f'references{size}.jsonl';p.write_text(''.join(json.dumps(dict(**r,index=i))+'\n' for i,r in enumerate(items)))
        if not items:continue
        z=np.lib.format.open_memmap(BANK/f'z{size}.npy',mode='w+',dtype=np.float32,shape=(len(items),size,size));sp=np.empty((len(items),2),np.float32);last=None;ds=None
        for i,r in enumerate(items):
            if last!=r['source_path']:
                if ds:ds.close()
                ds=rasterio.open(r['source_path']);last=r['source_path']
            zz=ds.read(1,window=Window(r['col'],r['row'],size,size)).astype(np.float32);assert hashlib.sha256(np.ascontiguousarray(zz).tobytes()).hexdigest()==r['center_pixel_sha256'];z[i]=zz;sp[i]=[r['dx_m'],r['dy_m']]
        if ds:ds.close()
        z.flush();del z;np.save(BANK/f'spacing{size}.npy',sp)
    data=dict(status='partial high-resolution survey bank, not full v2.3 acceptance',locked_surveys=len(rs),native_metadata_verified=len(usable),surveys_with_admitted_windows=len({r['survey_id'] for r in accepted}),size128=sum(r['size']==128 for r in accepted),size256=sum(r['size']==256 for r in accepted),total_windows=len(accepted),cross_survey_overlap_or_hash_rejected=drop,per_survey=per,source_receipt_sha256=sha(sources),candidate_lock_sha256=sha(LOCK),file_sha256={x.name:sha(x) for x in BANK.glob('*') if x.is_file() and x.name!='audit.json'},limits=['one candidate grid per survey; no full all-file expansion','native metre bathymetry derived from numerical processed product; complete negative valid cells only; provenance metadata retained','no resampling, 128/256 disjoint aligned native crops','nominal filename grid spacing separately recorded; metric max axis spacing 23.75–105m tolerance; no GEBCO source-lineage proof','full v2.3 gate remains blocked independently by GEBCO packing upper bound'])
    (BANK/'audit.json').write_text(json.dumps(data,indent=2)+'\n');print(data,flush=True)
if __name__=='__main__':main()
