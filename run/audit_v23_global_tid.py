"""V2.3 metadata-only capacity audit. Does not read elevation or release held-out data."""
import hashlib,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
import rasterio
from rasterio.windows import Window

ROOT=Path('data/tgrs_v23_global_scale'); ROOT.mkdir(exist_ok=True)
GROUP=960; PATCH=256; MIN=math.ceil(.95*PATCH**2); BUFFER=128/240

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):return [json.loads(x) for x in p.open()]
def overlap(a,b,pad=BUFFER):
    return any(not(a[2]+pad<=b[0]+dx or b[2]+dx+pad<=a[0] or a[3]+pad<=b[1] or b[3]+pad<=a[1]) for dx in (0,-360,360))
def main():
    base=Path('data/gebco2026_reference_12k_v1/references.jsonl');lockp=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json');lock=json.loads(lockp.read_text())
    old={r['group_id'] for r in rows(base)}; historical=set(); blocked=set()
    for p in sorted(Path('data').glob('gebco*/**/*.jsonl')):
        for r in rows(p):
            if 'group_id' in r:
                historical.add(r['group_id'])
                if r.get('split') not in ('train',None):blocked.add(r['group_id'])
    blocked.update(r['group_id'] for r in lock['new_gebco_candidates'])
    exclusions=lock['excluded_old_and_new_group_bounds']; cnt=Counter(); per=[]; qualifying=[]
    for path in sorted(Path('data/raw/gebco2026').glob('gebco_2026_tid_*_geotiff.tif')):
        t=time.monotonic(); local=Counter()
        with rasterio.open(path) as ds:
            tid=ds.read(1); mask=tid==11; del tid
            local['global_pixels']=int(mask.size); local['global_tid11_pixels']=int(mask.sum())
            # Full 4-degree grid, same historical group definition. Count all qualifying
            # groups before holdout exclusions, including land/polar (optimistic bound).
            for i in range(0,ds.height,GROUP):
                for j in range(0,ds.width,GROUP):
                    g=f'{path.stem}:{i//GROUP}:{j//GROUP}'; a=mask[i:i+GROUP,j:j+GROUP]; h,w=a.shape
                    bounds=list(ds.window_bounds(Window(j,i,w,h)))
                    n=int(a.sum());local['all_groups']+=1
                    if min(h,w)<PATCH or n<MIN:continue
                    local['area_possible_groups']+=1
                    ii=np.zeros((h+1,w+1),np.int32);ii[1:,1:]=a.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
                    counts=ii[PATCH:,PATCH:]-ii[:-PATCH,PATCH:]-ii[PATCH:,:-PATCH]+ii[:-PATCH,:-PATCH]
                    maximum=int(counts.max())
                    if maximum<MIN:continue
                    local['exact_eligible_groups_all']+=1
                    if g in old:local['eligible_old_train_groups']+=1
                    if g in historical:local['eligible_historical_groups']+=1
                    if g in blocked or any(overlap(bounds,b) for b in exclusions):
                        local['eligible_excluded_groups']+=1;continue
                    if g in old:
                        local['eligible_unblocked_old_groups']+=1;continue
                    local['eligible_new_groups']+=1
                    if g not in historical:local['eligible_never_indexed_groups']+=1
                    # A nonoverlapping 256 center grid and a stride-192 grid (25% axial overlap),
                    # best of sixteen predeclared phase shifts; actual quality/elev can only reduce.
                    grid={}
                    for stride in (256,192,128):
                        grid[str(stride)]=max(int((counts[dy::stride,dx::stride]>=MIN).sum()) for dy in range(0,stride,32) for dx in range(0,stride,32))
                        local[f'new_grid_stride_{stride}']+=grid[str(stride)]
                    local['eligible_new_group_tid11_pixels']+=n
                    qualifying.append(dict(group_id=g,bounds=bounds,tid11_pixels=n,max_center_tid11_fraction=maximum/PATCH**2,grid_centers=grid))
            del mask
        cnt.update(local); per.append(dict(path=str(path),sha256=sha(path),counts=dict(local)));print(path.name,dict(local),'seconds',round(time.monotonic()-t,1),flush=True)
    # Every admitted 256 center must have MIN TID11 pixels. Approximate 25% neighbor
    # overlap grid: disjoint 192x192 center cores must contain >=192²-(256²-MIN)
    # TID11 pixels. Independent of offset and a conservative global upper bound.
    report=dict(status='metadata-only capacity audit; no elevation access; optimistic, not admitted training samples',old_train_groups=len(old),historical_groups=len(historical),explicit_held_groups=len(blocked),counts=dict(cnt),global_nonoverlap_center_upper=cnt['global_tid11_pixels']//MIN,global_stride192_center_upper=cnt['global_tid11_pixels']//(192**2-(PATCH**2-MIN)),new_groups_plus_old=len(old)+cnt['eligible_new_groups'],new_nonoverlap_center_grid_count=cnt['new_grid_stride_256'],new_stride192_center_grid_count=cnt['new_grid_stride_192'],inputs={str(base):sha(base),str(lockp):sha(lockp)},tiles=per,limits=['All TID11 counts include land/poles, actual negative bathymetry and outer-window quality not verified','4-degree groups match prior protocol; group-wise full buffer exclusion is conservative for actual training; all-group exact count is buffer-independent','25% axial overlap grid only, not a universal curve-packing bound','No new test, calibration or external survey elevation opened'])
    (ROOT/'tid_capacity.json').write_text(json.dumps(report,indent=2)+'\n');(ROOT/'tid_new_eligible_groups.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in qualifying));print(json.dumps({k:v for k,v in report.items() if k!='tiles'},indent=2),flush=True)
if __name__=='__main__':main()
