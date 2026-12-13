"""Metadata/TID-only screen for completely new GEBCO geographic candidates; no elevation accesses."""
import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import rasterio
from rasterio.windows import Window
from data_module.gebco2026_pilot import GROUP

OUT=Path('data/tgrs_v2_source_audit')
DATA=Path('data')
RAW=DATA/'raw/gebco2026'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def overlap(a,b,pad=128/240):
    aw,as_,ae,an=a;bw,bs,be,bn=b
    return any(not (ae+pad<=bw+d or be+d+pad<=aw or an+pad<=bs or bn+pad<=as_) for d in (0,-360,360))

def run(extended=False):
    OUT.mkdir(exist_ok=True)
    seen=set(); inputs={}; footprints=set()
    # Exclude all historically indexed groups, even rejected acquisition candidates, conservatively.
    for p in sorted(DATA.glob('gebco*/**/*.jsonl')):
        rows=[json.loads(x) for x in p.open()]
        relevant=[r for r in rows if 'group_id' in r]
        if not relevant:continue
        inputs[str(p)]=sha(p)
        seen.update(r['group_id'] for r in relevant)
        for r in relevant:
            if 'bounds' in r:footprints.add(tuple(r['bounds']))
    ext=DATA/'external_survey_v1/manifest.json';inputs[str(ext)]=sha(ext)
    external={tuple(r['bounds_wgs84']) for r in json.loads(ext.read_text())['cases']}
    gmrt=DATA/'bathymetry_pilot_v0/summary.json';inputs[str(gmrt)]=sha(gmrt)
    external.update(tuple(r['bbox']) for r in json.loads(gmrt.read_text())['sites'])
    footprints.update(external)
    rows=[];counts=defaultdict(int)
    for p in sorted(RAW.glob('gebco_2026_tid_*_geotiff.tif')):
        with rasterio.open(p) as ds:
            tid=ds.read(1)
            for r in range(GROUP//2,ds.height-GROUP//2+1,GROUP):
                for c in range(GROUP//2,ds.width-GROUP//2+1,GROUP):
                    group=f'{p.stem}:{r//GROUP}:{c//GROUP}'
                    lon,lat=ds.xy(r,c,offset='ul')
                    if abs(lat)>(75 if extended else 60) or group in seen:continue
                    group_bounds=ds.window_bounds(Window(c-GROUP//2,r-GROUP//2,GROUP,GROUP))
                    # Block any group itself intersecting a previously indexed or external footprint, with buffer.
                    if any(overlap(group_bounds,b) for b in (external if extended else footprints)):continue
                    counts['fresh_geometric_groups']+=1
                    chunk=(tid[r-GROUP//2:r+GROUP//2,c-GROUP//2:c+GROUP//2]==11)
                    if chunk.sum()<.95*256**2:continue
                    # Local integral image, avoids full-tile 2 GiB integral table.
                    ii=np.zeros((GROUP+1,GROUP+1),np.int32);ii[1:,1:]=chunk.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
                    def count(y,x,h):return int(ii[y+h,x+h]-ii[y-h,x+h]-ii[y+h,x-h]+ii[y-h,x-h])
                    choices=[]
                    for dy in range(-224,225,32):
                        for dx in range(-224,225,32):
                            y=GROUP//2+dy;x=GROUP//2+dx;n=count(y,x,128)
                            if n>=.95*256**2:choices.append((n,count(y,x,256),-abs(dy)-abs(dx),dy,dx))
                    if not choices:continue
                    if extended:
                        # Same historical group exclusion, exact buffered candidate footprint instead of whole adjacent group exclusion.
                        near=[b for b in footprints if overlap(group_bounds,b)]
                        choices=[v for v in choices if not any(overlap(ds.window_bounds(Window(c+v[4]-256,r+v[3]-256,512,512)),b) for b in near)]
                        if not choices:continue
                    n,o,_,dy,dx=max(choices);rr=r+dy;cc=c+dx
                    w=Window(cc-256,rr-256,512,512);b=ds.window_bounds(w)
                    lon,lat=ds.xy(rr,cc,offset='ul')
                    rows.append(dict(group_id=group,tid_file=p.name,row=int(w.row_off),col=int(w.col_off),bounds=list(b),lon=lon,lat=lat,center_tid11_fraction=n/256**2,outer_tid11_fraction=o/512**2,rank=hashlib.sha256(('tgrs-v2-fresh-20261128:'+group).encode()).hexdigest()))
            del tid
        print(p.name,'total fresh eligible',len(rows),flush=True)
    rows.sort(key=lambda r:r['rank'])
    suffix='_extended' if extended else ''
    filename=f'fresh_geographic_candidates{suffix}.jsonl'
    (OUT/filename).write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
    meta=dict(status='candidate metadata only; not final test split; no elevation accessed',groups=len(rows),excluded_historical_group_count=len(seen),exclusion_footprints=len(footprints),source_manifest_sha256=inputs,counts=dict(counts),selection=f'Fixed 4-degree groups, abs(lat)<={75 if extended else 60}, exclude all historical indexed groups, {"exact buffered candidate footprint" if extended else "entire buffered group footprint"}, exclude old external groups, TID11>=95%, one 512 outer window centered on best TID 256 window, deterministic hash order',candidate_sha256=sha(OUT/filename))
    (OUT/f'fresh_geographic_audit{suffix}.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta['groups'],meta['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extended',action='store_true');run(p.parse_args().extended)
