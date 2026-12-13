"""Partial train-only expansion, one immutable TID-only candidate lock before acquisition.
No held-out elevations are fetched. Never count an overlapped center twice.
"""
import concurrent.futures, hashlib, json, math, re, time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from audit_v23_global_tid import ROOT,GROUP,PATCH,MIN,BUFFER,rows,overlap,sha
from data_module.gebco2026_pilot import ELEVATION,DOI,terrain_stats

BANK=ROOT/'fresh_gebco'; BANK.mkdir(exist_ok=True); RAW=BANK/'native';RAW.mkdir(exist_ok=True)
LOCK=BANK/'TRAIN_ONLY_CANDIDATES.jsonl'
EXISTING=Path('data/gebco2026_reference_12k_v1/references.jsonl')
ROLE=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json')

def group_bounds(g):
    a=re.search(r'_n([-\d.]+)_s([-\d.]+)_w([-\d.]+)_e([-\d.]+)_geotiff:(\d+):(\d+)$',g)
    n,s,w,e=map(float,a.groups()[:4]);i,j=map(int,a.groups()[4:]);return [w+4*j,max(s,n-4*(i+1)),min(e,w+4*(j+1)),n-4*i]

def exclusions():
    lock=json.loads(ROLE.read_text()); ex=[tuple(b) for b in lock['excluded_old_and_new_group_bounds']];known=set();held=set()
    for p in sorted(Path('data').glob('gebco*/**/*.jsonl')):
        for r in rows(p):
            if 'group_id' not in r:continue
            g=r['group_id'];known.add(g)
            if r.get('split') not in ('train',None):held.add(g)
    held.update(r['group_id'] for r in lock['new_gebco_candidates'])
    ex.extend(tuple(group_bounds(g)) for g in held)
    return known,sorted(set(ex))

def lock_candidates():
    known,ex=exclusions(); candidates=[];audit=rows(ROOT/'tid_new_eligible_groups.jsonl')
    for q in audit:
        g=q['group_id']
        if g in known or any(overlap(q['bounds'],b) for b in ex):continue
        if max(abs(q['bounds'][1]),abs(q['bounds'][3]))>75:continue
        tidfile,gi,gj=g.split(':');i=int(gi)*GROUP;j=int(gj)*GROUP
        with rasterio.open(Path('data/raw/gebco2026')/(tidfile+'.tif')) as ds:
            h=min(GROUP,ds.height-i);w=min(GROUP,ds.width-j)
            if min(h,w)<512:continue
            tid=ds.read(1,window=Window(j,i,w,h));a=tid==11
            ii=np.zeros((h+1,w+1),np.int32);ii[1:,1:]=a.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
            c=ii[256:,256:]-ii[:-256,256:]-ii[256:,:-256]+ii[:-256,:-256]
            # Exact outer 512 inside new group, exhaustive center candidates. Greedy
            # by TID coverage, exclude >25% center overlap. Fixed tie-break native index.
            valid=np.zeros_like(c,dtype=bool);valid[128:h-384+1,128:w-384+1]=True;valid&=c>=MIN
            while valid.any():
                r,s=np.unravel_index(np.argmax(np.where(valid,c,-1)),c.shape);r=int(r);s=int(s)
                win=Window(j+s-128,i+r-128,512,512);bounds=list(ds.window_bounds(win));assert not any(overlap(bounds,b) for b in ex)
                if any(overlap(bounds,x['bounds'],0) and x['group_id']!=g for x in candidates):raise AssertionError('cross-group context overlap')
                qid=hashlib.sha256(f'v23:{g}:{i+r}:{j+s}'.encode()).hexdigest()[:20]
                candidates.append(dict(id=qid,group_id=g,split='train',tid_file=tidfile+'.tif',row=int(win.row_off),col=int(win.col_off),bounds=bounds,center_tid11_fraction=float(c[r,s]/256**2),lon=(bounds[0]+bounds[2])/2,lat=(bounds[1]+bounds[3])/2,source=ELEVATION,doi=DOI))
                rr=np.arange(c.shape[0])[:,None];ss=np.arange(c.shape[1])[None,:];over=np.maximum(0,256-np.abs(rr-r))*np.maximum(0,256-np.abs(ss-s));valid&=over<=.25*256**2
    candidates.sort(key=lambda x:(x['group_id'],x['row'],x['col']));LOCK.write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in candidates));print('LOCKED',len(candidates),'centers',len(set(x['group_id'] for x in candidates)),'groups',flush=True)
    (BANK/'candidate_audit.json').write_text(json.dumps(dict(status='train-only metadata lock',count=len(candidates),groups=len(set(x['group_id'] for x in candidates)),source_lock_sha256=sha(ROLE),existing_train_sha256=sha(EXISTING),metadata_lock_sha256=sha(LOCK),held_exclusion_count=len(ex),geo_buffer_pixels=128,max_center_overlap=.25,physical_latitude_limit=75),indent=2)+'\n')
    return candidates

def fetch_group(items):
    out=[]
    # Retry per group; native source reads are explicit train-only windows.
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='25',GDAL_HTTP_MAX_RETRY='2',VSI_CACHE='TRUE'):
        with rasterio.open(ELEVATION) as ds:
            assert ds.shape==(43200,86400) and ds.crs.to_epsg()==4326
            for row in items:
                path=RAW/(row['id']+'.tif'); qp=RAW/(row['id']+'_tid.tif');meta=RAW/(row['id']+'.json')
                if meta.exists():out.append(json.loads(meta.read_text()));continue
                try:
                    with rasterio.open(Path('data/raw/gebco2026')/row['tid_file']) as td:
                        tw=Window(row['col'],row['row'],512,512);tid=td.read(1,window=tw);tr=td.window_transform(tw)
                    ew=ds.window(*row['bounds']).round_offsets(op='round').round_lengths();assert ew.width==512 and ew.height==512 and ds.window_transform(ew).almost_equals(tr,precision=1e-8)
                    z=ds.read(1,window=ew).astype(np.float32);center=z[128:384,128:384];q=tid[128:384,128:384]==11
                    if z.shape!=(512,512) or not np.isfinite(z).all() or (z>=0).any() or (z<-12000).any() or q.mean()<.95:
                        r=dict(**row,status='quality_rejected');meta.write_text(json.dumps(r)+'\n');out.append(r);continue
                    for pp,arr in ((path,z),(qp,tid)):
                        with rasterio.open(pp,'w',driver='GTiff',height=512,width=512,count=1,dtype=arr.dtype,crs='EPSG:4326',transform=tr,compress='deflate') as w:w.write(arr,1)
                    r=dict(**row,status='admitted',elevation_path=str(path),tid_path=str(qp),file_sha256=sha(path),tid_sha256=sha(qp),center_pixel_sha256=hashlib.sha256(center.tobytes()).hexdigest(),**terrain_stats(z,row['lat']))
                    meta.write_text(json.dumps(r)+'\n');out.append(r);print('ADMITTED',row['id'],row['group_id'],flush=True)
                except Exception as e:out.append(dict(**row,status='read_failed',error=repr(e)));print('FAILED',row['id'],repr(e),flush=True)
    return out

def run():
    candidates=rows(LOCK) if LOCK.exists() else lock_candidates();known,ex=exclusions()
    assert all(r['group_id'] not in known and not any(overlap(r['bounds'],b) for b in ex) for r in candidates)
    groups={}
    for r in candidates:groups.setdefault(r['group_id'],[]).append(r)
    result=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(fetch_group,g):k for k,g in groups.items()}
        for f in concurrent.futures.as_completed(tasks):
            try:result.extend(f.result())
            except Exception as e:result.extend(dict(**r,status='read_failed',error=repr(e)) for r in groups[tasks[f]])
    result.sort(key=lambda x:x['id']);(BANK/'acquisition.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in result))
    accepted=[r for r in result if r['status']=='admitted'];assert len({r['center_pixel_sha256'] for r in accepted})==len(accepted)
    audit=dict(status='partial train-only expansion, NOT v2.3 dataset acceptance',candidate_count=len(candidates),count=len(accepted),groups=len({r['group_id'] for r in accepted}),rejected=sum(r['status']=='quality_rejected' for r in result),read_failed=sum(r['status']=='read_failed' for r in result),manifest_sha256=sha(BANK/'acquisition.jsonl'),candidate_lock_sha256=sha(LOCK),all_held_out_elevation_untouched=True,all_training_windows_native_metre=True,max_center_pair_overlap=.25)
    if accepted:
        for field,key,typ in (('elevation_m','elevation_path','float32'),('quality_tid11','tid_path','bool')):
            a=np.lib.format.open_memmap(BANK/(field+'.npy'),mode='w+',dtype=typ,shape=(len(accepted),256,256));outer=np.lib.format.open_memmap(BANK/(field+'_outer2.npy'),mode='w+',dtype=typ,shape=(len(accepted),256,256))
            for i,r in enumerate(accepted):
                with rasterio.open(r[key]) as ds: v=ds.read(1)
                if typ=='bool':v=v==11
                a[i]=v[128:384,128:384];blocks=v.reshape(256,2,256,2);outer[i]=blocks.all((1,3)) if typ=='bool' else blocks.mean((1,3))
            a.flush();outer.flush();del a,outer
        (BANK/'references.jsonl').write_text(''.join(json.dumps(dict(**r,index=i))+'\n' for i,r in enumerate(accepted)))
        audit['array_sha256']={p.name:sha(p) for p in sorted(BANK.glob('*.npy'))};audit['reference_sha256']=sha(BANK/'references.jsonl')
    (BANK/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(audit,flush=True)
if __name__=='__main__':run()
