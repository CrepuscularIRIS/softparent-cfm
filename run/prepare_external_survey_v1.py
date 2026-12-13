"""Freeze external reference windows by coverage/geography, before any model scoring."""
import json,math,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from pyproj import CRS,Transformer
from data_module.manifest import sha256_file
from train_gebco_unet_flow import save
from restore_gebco_unet_flow import write_map
ROOT=Path('data/external_survey_v1');SIZE=128
BUFFER=128/240
MAX_PER_COHORT=8

def exclusions():
    rows=[]
    for p in ('data/gebco2026_reference_12k_v1/references.jsonl','data/gebco2026_spatial_v2/references.jsonl'):
        rows.extend(json.loads(x) for x in Path(p).open())
    return np.array([r['bounds'] for r in rows],float)

@lru_cache(maxsize=8)
def transformer(crs):return Transformer.from_crs(crs,"EPSG:4326",always_xy=True)

def geometry(d,w,b):
    bounds=rasterio.windows.bounds(w,d.transform)
    tr=transformer(str(d.crs))
    xs=[bounds[0],bounds[2],bounds[0],bounds[2]];ys=[bounds[1],bounds[1],bounds[3],bounds[3]]
    lon,lat=tr.transform(xs,ys);clon,clat=tr.transform((bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2)
    lon=clon+(np.array(lon)-clon+180)%360-180
    box=[float(lon.min()),float(min(lat)),float(lon.max()),float(max(lat))]
    mid=(b[:,0]+b[:,2])/2;shift=np.round((clon-mid)/360)*360
    overlap=((b[:,0]+shift-BUFFER<box[2])&(b[:,2]+shift+BUFFER>box[0])&(b[:,1]-BUFFER<box[3])&(b[:,3]+BUFFER>box[1])).any()
    return box,not bool(overlap),float(clon),float(clat)

def block_counts(d,stride,raw):
    h,w=d.shape
    # Read height strips to keep memory and decompression bounded; native values only.
    h=h//stride*stride;w=w//stride*stride
    block=np.empty((h//stride,w//stride),np.int32)
    for y in range(0,h,stride*32):
        hh=min(stride*32,h-y)
        a=d.read(1,window=Window(0,y,w,hh),masked=True)
        q=~np.ma.getmaskarray(a)&np.isfinite(a.data)&(a.data<0)
        block[y//stride:(y+hh)//stride]=q.reshape(hh//stride,stride,w//stride,stride).sum((1,3))
    ii=np.pad(block.cumsum(0,dtype=np.int64).cumsum(1,dtype=np.int64),((1,0),(1,0)));k=raw//stride
    return ii[k:,k:]-ii[:-k,k:]-ii[k:,:-k]+ii[:-k,:-k]

def farthest(candidates,n,separation):
    cand=np.array(candidates,int);sel=[]
    while len(cand) and len(sel)<n:
        ix=0 if not sel else int(np.argmax(((cand[:,None]-np.array(sel)[None,:])**2).sum(-1).min(1)))
        p=cand[ix];sel.append(p)
        cand=cand[np.max(np.abs(cand-p),axis=1)>=separation]
    return sel

def prepare():
    out=ROOT/'cases';out.mkdir(exist_ok=True)
    src=json.loads((ROOT/'raw/sources.json').read_text());rows=[];audit=[];b=exclusions();donor=None
    for r in src:
        p=ROOT/'raw'/r['filename'];assert sha256_file(p)==r['sha256']
        with rasterio.open(p) as d:
            # All three use native pixels. AT50-38 also has a dedicated 100m area-mean tier
            # only if enough completely covered raw 512x512 cells exist.
            for aggregation in ([1,4] if r['cruise']=='AT50-38' else [1]):
                raw=SIZE*aggregation;stride=16*aggregation if r['cruise'].startswith('NA') else 64*aggregation
                counts=block_counts(d,stride,raw);coords=np.argwhere(counts==raw*raw)*stride
                disjoint=[];overlap=[]
                for y,x in coords:
                    w=Window(int(x),int(y),raw,raw);box,ok,clon,clat=geometry(d,w,b)
                    (disjoint if ok else overlap).append((int(y),int(x)))
                # Post-GEBCO survey can be used as source-new but geographically overlapping
                # evidence if no strict candidate exists; never include these in strict cohort.
                cohort='geographic_disjoint'
                candidates=disjoint
                if not candidates and r['cruise'].startswith('NA'):
                    candidates=overlap;cohort='source_new_but_geographically_overlapping'
                native_dx=abs(d.transform.a) if d.crs.is_projected else abs(d.transform.a)*111320
                separation=max(raw*2,int(20000/max(native_dx,1)))
                picks=farthest(candidates,MAX_PER_COHORT,separation)
                audit.append(dict(cruise=r['cruise'],aggregation=aggregation,shape=d.shape,native_crs=str(d.crs),
                                  full_candidate_count=len(coords),disjoint_candidate_count=len(disjoint),selected=len(picks),scope=cohort))
                print(r['cruise'],aggregation,'complete',len(coords),'disjoint',len(disjoint),'selected',len(picks),flush=True)
                for i,(y,x) in enumerate(picks):
                    w=Window(int(x),int(y),raw,raw);a=d.read(1,window=w,masked=True)
                    assert (~np.ma.getmaskarray(a)&np.isfinite(a.data)&(a.data<0)).all()
                    z=a.data.astype(np.float32)
                    if aggregation>1:z=z.reshape(SIZE,aggregation,SIZE,aggregation).mean((1,3),dtype=np.float32)
                    t=d.window_transform(w)*rasterio.Affine.scale(aggregation)
                    box,ok,clon,clat=geometry(d,w,b)
                    dx=abs(t.a)*(111320*math.cos(math.radians(clat)) if d.crs.is_geographic else 1)
                    dy=abs(t.e)*(110574 if d.crs.is_geographic else 1)
                    id=f"{r['cruise']}_a{aggregation}_{i:02d}"
                    write_map(out/(id+'.tif'),z,t,d.crs)
                    rows.append(dict(id=id,cruise=r['cruise'],cohort=cohort,source_doi=r['doi'],source_file=r['filename'],
                                     window=[int(x),int(y),raw,raw],aggregation=aggregation,bounds_wgs84=box,geographic_disjoint=ok,
                                     source_new_after_gebco=r['cruise'].startswith('NA'),dx_m=dx,dy_m=dy,seed=92127+len(rows),reference_sha256=sha256_file(out/(id+'.tif'))))
                if r['cruise']=='NA180' and aggregation==1:
                    ii=np.unravel_index(np.argmin(np.abs(counts-SIZE*SIZE*.625)),counts.shape)
                    y,x=np.array(ii)*stride;w=Window(int(x),int(y),SIZE,SIZE)
                    a=d.read(1,window=w,masked=True);donor=~np.ma.getmaskarray(a)&np.isfinite(a.data)&(a.data<0)
                    assert .5<donor.mean()<.75
                    np.save(ROOT/'real_mask.npy',donor)
                    save(ROOT/'real_mask.json',dict(cruise=r['cruise'],window=[int(x),int(y),SIZE,SIZE],observed_fraction=float(donor.mean()),scope='real observed coverage shape transplanted to fully surveyed external reference; actual unobserved pixels do not have truth'))
    assert rows and donor is not None
    save(ROOT/'manifest.json',dict(tile_size=SIZE,selection='complete negative finite native survey references; farthest non-overlap with 20km minimum separation where feasible; no model scores; exclude GEBCO outer footprints plus 128-pixel geographic buffer',source_audit=audit,cases=rows))
    print('total cases',len(rows),flush=True)
if __name__=='__main__':prepare()
