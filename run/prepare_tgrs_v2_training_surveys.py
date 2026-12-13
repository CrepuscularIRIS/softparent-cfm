"""Acquire ONLY role-locked training candidates; do not read any sealed reference."""
import concurrent.futures,gzip,hashlib,json,shutil,tarfile,time
from pathlib import Path
import requests
import numpy as np
import rasterio
from rasterio.windows import Window
from scan_tgrs_v2_fresh_tid import overlap
ROOT=Path('data/tgrs_v2_training_surveys');RAW=ROOT/'raw';RAW.mkdir(parents=True,exist_ok=True)
LOCK=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json')
DOIS={'FKt241011':'10.60521/332728','ILAB_SPARC':'10.60521/332385'}

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def acquire(r):
    name=r['name'];path=RAW/name;uid=r['file_uid'];assert r['role']=='train_candidate' and r['eligible_train_download']
    if not path.exists():
        tar=RAW/f'{uid}.tar';tmp=tar.with_suffix('.tmp')
        for attempt in range(3):
            try:
                with requests.post('https://api.marine-geo.org/services/download/download_accept.php',data=dict(purpose='Research',client='DataLink',force_download='1',data_uids=uid),stream=True,timeout=(25,120)) as resp:
                    resp.raise_for_status();assert 'tar' in resp.headers.get('Content-Type','')
                    with tmp.open('wb') as w:
                        for b in resp.iter_content(1024*1024):w.write(b)
                tmp.replace(tar)
                with tarfile.open(tar,'r:*') as a:
                    matches=[m for m in a.getmembers() if m.isfile() and Path(m.name).name in (name,name+'.gz')]
                    assert len(matches)==1,[(m.name,m.size) for m in a.getmembers()]
                    rd=a.extractfile(matches[0]);assert rd
                    if matches[0].name.endswith('.gz'):rd=gzip.GzipFile(fileobj=rd)
                    temp=path.with_suffix('.partial')
                    with temp.open('wb') as w:shutil.copyfileobj(rd,w)
                    temp.replace(path)
                break
            except Exception as e:
                print('retry',uid,attempt,repr(e),flush=True)
                if attempt==2:raise
                time.sleep(3)
    print('acquired',name,path.stat().st_size,flush=True)
    return dict(**r,path=str(path),sha256=sha(path),doi=DOIS[r['survey']],size=path.stat().st_size)

def main():
    lock=json.loads(LOCK.read_text());files=[r for r in lock['survey_files'] if r['eligible_train_download']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        acquired=list(ex.map(acquire,files))
    (ROOT/'sources.json').write_text(json.dumps(acquired,indent=2)+'\n')
    # Georeferenced, negative valid native grid windows only; no artificial upsampling.
    # 256x256, stride 128; accept 100% valid reference to make exact 2x projection possible.
    # Maintain survey-level provenance and train-only spatial audit.
    targets=[]; spacings=[]; records=[]; targets128=[]; spacings128=[]; records128=[]; audits=[]
    for r in acquired:
        with rasterio.open(r['path']) as ds:
            assert ds.count==1
            if ds.crs is None:
                # GMT COARDS grid omits CRS; public listing explicitly states WGS84 and matches raster bounds.
                assert r['survey']=='ILAB_SPARC' and np.allclose(list(ds.bounds),r['bounds_wgs84'],atol=1e-7) and 'NC_GLOBAL#GMT_version' in ds.tags(), (r['path'],ds.bounds)
                crs_declared='EPSG:4326 from source WGS84 metadata and matching native GMT coordinate range'
            else:
                assert ds.crs.is_geographic
                crs_declared=str(ds.crs)
            assert not any(overlap(ds.bounds,b) for b in lock['excluded_old_and_new_group_bounds']),r['path']
            v=ds.read(1,masked=True);z=np.asarray(v.filled(np.nan),dtype=np.float32)
            valid=np.isfinite(z)&(z<0)&(z>-12000)&~np.ma.getmaskarray(v)
            n=0;complete256=[]
            for i in range(0,ds.height-255,128):
                for j in range(0,ds.width-255,128):
                    win=Window(j,i,256,256)
                    if not valid[i:i+256,j:j+256].all():continue
                    bounds=list(ds.window_bounds(win));lat=(bounds[1]+bounds[3])/2
                    dx=abs(ds.transform.a)*111195*np.cos(np.deg2rad(lat));dy=abs(ds.transform.e)*111195
                    if min(dx,dy)<=0:continue
                    targets.append(z[i:i+256,j:j+256].copy());spacings.append([dx,dy]);n+=1;complete256.append((i,j))
                    records.append(dict(index=len(targets)-1,survey=r['survey'],source_uid=r['file_uid'],doi=r['doi'],row=i,col=j,bounds=bounds,dx_m=dx,dy_m=dy,source_sha256=r['sha256']))
            n128=0
            for i in range(0,ds.height-127,64):
                for j in range(0,ds.width-127,64):
                    if not valid[i:i+128,j:j+128].all():continue
                    if any(a<=i<=a+128 and b<=j<=b+128 for a,b in complete256):continue
                    bounds=list(ds.window_bounds(Window(j,i,128,128)));lat=(bounds[1]+bounds[3])/2
                    dx=abs(ds.transform.a)*111195*np.cos(np.deg2rad(lat));dy=abs(ds.transform.e)*111195
                    targets128.append(z[i:i+128,j:j+128].copy());spacings128.append([dx,dy]);n128+=1
                    records128.append(dict(index=len(targets128)-1,survey=r['survey'],source_uid=r['file_uid'],doi=r['doi'],row=i,col=j,bounds=bounds,dx_m=dx,dy_m=dy,source_sha256=r['sha256']))
            audits.append(dict(source=r['name'],shape=[ds.height,ds.width],valid_fraction=float(valid.mean()),complete_train_crops=n,additional_128_crops=n128,crs_provenance=crs_declared))
            print('crops',r['name'],n,flush=True)
    if not targets:raise RuntimeError('No complete train-reference windows')
    np.save(ROOT/'z.npy',np.stack(targets));np.save(ROOT/'spacing.npy',np.asarray(spacings,np.float32))
    (ROOT/'references.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    assert targets128
    np.save(ROOT/'z128.npy',np.stack(targets128));np.save(ROOT/'spacing128.npy',np.asarray(spacings128,np.float32))
    (ROOT/'references128.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records128))
    audit=dict(scope='training only, gridded survey products; no held-out source opened',n=len(records),n128=len(records128),surveys=sorted(set(r['survey'] for r in records+records128)),spacing_range_m=[float(np.min(spacings+spacings128)),float(np.max(spacings+spacings128))],files={n:sha(ROOT/n) for n in ('z.npy','spacing.npy','references.jsonl','z128.npy','spacing128.npy','references128.jsonl')},per_file=audits,candidate_lock_sha256=sha(LOCK))
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit,flush=True)
if __name__=='__main__':main()
