"""Expand the partial bank using exact footprint buffering, without opening any held-out elevation."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
import prepare_v23_fresh_gebco as prior
from audit_v23_global_tid import ROOT,GROUP,MIN,BUFFER,rows,overlap,sha
from data_module.gebco2026_pilot import ELEVATION,DOI
ROOT2=ROOT/'fresh_gebco_exact';ROOT2.mkdir(exist_ok=True);(ROOT2/'native').mkdir(exist_ok=True)
LOCK=ROOT2/'TRAIN_ONLY_CANDIDATES.jsonl'

def make_lock():
    known,ex=prior.exclusions();old={r['group_id'] for r in rows(prior.EXISTING)};old_bounds=[prior.group_bounds(g) for g in old]
    first=rows(ROOT/'fresh_gebco/TRAIN_ONLY_CANDIDATES.jsonl');used=set(r['group_id'] for r in first);occupied=[r['bounds'] for r in first];selected=[]
    for path in sorted(Path('data/raw/gebco2026').glob('gebco_2026_tid_*_geotiff.tif')):
        with rasterio.open(path) as ds:
            tid=ds.read(1)==11;H,W=tid.shape;dx=ds.transform.a;dy=-ds.transform.e
            for i in range(0,H,GROUP):
                for j in range(0,W,GROUP):
                    g=f'{path.stem}:{i//GROUP}:{j//GROUP}'
                    if g in known or g in used:continue
                    # Valid center may lie at the group edge but outer must stay in source tile.
                    r0=max(i,256);r1=min(i+GROUP,H-255);c0=max(j,256);c1=min(j+GROUP,W-255)
                    if r0>=r1 or c0>=c1:continue
                    h=r1-r0;w=c1-c0;v=tid[r0-128:r1+127,c0-128:c1+127]
                    if v.sum()<MIN:continue
                    ii=np.zeros((v.shape[0]+1,v.shape[1]+1),np.int32);ii[1:,1:]=v.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
                    c=ii[256:,256:]-ii[:-256,256:]-ii[256:,:-256]+ii[:-256,:-256];valid=c>=MIN
                    if not valid.any():continue
                    x=ds.transform.c+(c0+np.arange(w))*dx;y=ds.transform.f-(r0+np.arange(h))*dy
                    valid&=np.abs(y[:,None])<=75
                    # The outer extent is the center +-256 cells. Use vectorized exact
                    # rectangle exclusions, including antimeridian, for all holdout bounds.
                    a=[float(x[0]-256*dx),float(y[-1]-256*dy),float(x[-1]+256*dx),float(y[0]+256*dy)]
                    def forbid(box,pad):
                        nonlocal valid
                        if not overlap(a,box,pad):return
                        bw,bs,be,bn=box
                        for shift in (-360,0,360):
                            xx=(x+256*dx+pad>bw+shift)&(x-256*dx-pad<be+shift)
                            yy=(y+256*dy+pad>bs)&(y-256*dy-pad<bn);valid&=~(yy[:,None]&xx[None,:])
                    for b in ex:forbid(b,BUFFER)
                    for b in old_bounds:forbid(b,0)
                    for b in occupied:forbid(b,0)
                    if not valid.any():continue
                    r,s=np.unravel_index(np.argmax(np.where(valid,c,-1)),c.shape);r=int(r)+r0;s=int(s)+c0
                    win=Window(s-256,r-256,512,512);bounds=list(ds.window_bounds(win));assert not any(overlap(bounds,b) for b in ex) and not any(overlap(bounds,b,0) for b in occupied+old_bounds)
                    qid=hashlib.sha256(f'v23:{g}:{r-128}:{s-128}'.encode()).hexdigest()[:20]
                    selected.append(dict(id=qid,group_id=g,split='train',tid_file=path.name,row=int(win.row_off),col=int(win.col_off),bounds=bounds,center_tid11_fraction=float(c[r-r0,s-c0]/256**2),lon=(bounds[0]+bounds[2])/2,lat=(bounds[1]+bounds[3])/2,source=ELEVATION,doi=DOI));occupied.append(bounds);used.add(g)
        print('TID-ONLY',path.name,len(selected),flush=True)
    LOCK.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in selected));(ROOT2/'candidate_audit.json').write_text(json.dumps(dict(status='train-only metadata; no held elevation read',count=len(selected),groups=len(selected),lock_sha256=sha(LOCK),first_lock_sha256=sha(ROOT/'fresh_gebco/TRAIN_ONLY_CANDIDATES.jsonl'),max_center_overlap=0,outer_nonoverlap=True,held_buffer_pixels=128,known_historical_group_count=len(known)),indent=2)+'\n');print('LOCKED EXACT',len(selected),flush=True)

def main():
    if not LOCK.exists():make_lock()
    prior.BANK=ROOT2;prior.RAW=ROOT2/'native';prior.LOCK=LOCK;prior.run()
if __name__=='__main__':main()
