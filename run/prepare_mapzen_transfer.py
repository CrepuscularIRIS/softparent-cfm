"""Build numeric Heightmapper-source ocean crops, with tile-group splits and transfer exclusions."""
import concurrent.futures
import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
import requests

ROOT=Path('data/mapzen_transfer_v1')
CACHE=ROOT/'tiles'
ZOOM=6


def bounds(x,y):
    def lat(k):
        return math.degrees(math.atan(math.sinh(math.pi*(1-k/32))))
    return (x*5.625-180,lat(y+1),(x+1)*5.625-180,lat(y))


def intersects(a,b,pad=.25):
    return a[0]-pad < b[2] and b[0]-pad < a[2] and a[1]-pad < b[3] and b[1]-pad < a[3]


def fetch(item):
    split,x,y=item
    path=CACHE/f'6_{x}_{y}.tif'
    url=f'https://s3.amazonaws.com/elevation-tiles-prod/geotiff/6/{x}/{y}.tif'
    side=path.with_suffix('.json')
    for attempt in range(3):
        try:
            if not (path.exists() and side.exists()):
                r=requests.get(url,timeout=(8,22));r.raise_for_status()
                with rasterio.MemoryFile(r.content) as f, f.open() as d:
                    assert d.shape==(512,512) and d.crs.to_epsg()==3857
                path.write_bytes(r.content)
                side.write_text(json.dumps(dict(url=url,sha256=hashlib.sha256(r.content).hexdigest(),
                      source_headers={k:v for k,v in r.headers.items() if k.lower().startswith('x-amz-meta')})))
            with rasterio.open(path) as d:
                a=d.read(1,masked=True).filled(-32768)
                starts=[(i,j) for i in range(0,257,32) for j in range(0,257,32)
                        if a[i:i+256,j:j+256].min()>-12000 and a[i:i+256,j:j+256].max()<0]
            return item,starts
        except (OSError,ValueError,requests.RequestException,AssertionError) as e:
            reason=str(e);time.sleep(.25*(attempt+1))
    return item,reason


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    excluded=[json.loads(l)['bounds'] for l in Path('data/gebco2026_spatial_v2/references.jsonl').open() if json.loads(l)['split']!='train']
    for path in Path('data/bathymetry_pilot_v0').glob('*/topo-mask.tif'):
        with rasterio.open(path) as d:excluded.append(transform_bounds(d.crs,'EPSG:4326',*d.bounds))
    coarse=np.memmap('data/raw/etopo5_global/ETOPO5.DAT',dtype='>i2',shape=(2160,4320),mode='r')
    pool=[]
    for y in range(15,50):
        for x in range(64):
            box=bounds(x,y)
            if any(intersects(box,b) for b in excluded):continue
            ix=((np.linspace(box[0],box[2],7)%360)*12).astype(int)%4320
            iy=((90-np.linspace(box[1],box[3],7))*12).astype(int)
            if coarse[np.ix_(iy,ix)].max()<-100:pool.append((x,y))
    rng=np.random.default_rng(20261127);rng.shuffle(pool)
    evals=[];reserved=set()
    for x,y in pool:
        parent=(x//4,y//4)
        if parent not in reserved:
            evals.append(('cal' if len(evals)<16 else 'dev',x,y));reserved.add(parent)
        if len(evals)==32:break
    evboxes=[bounds(x,y) for _,x,y in evals]
    train=[('train',x,y) for x,y in pool if (x//4,y//4) not in reserved and
           not any(intersects(bounds(x,y),b) for b in evboxes)]
    jobs=evals+train[:450]
    print('eligible',len(pool),'requested',len(jobs),flush=True)
    rows=[];errors=[]; cap=12480
    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as executor:
        for (split,x,y),starts in executor.map(fetch,jobs):
            if isinstance(starts,str):
                errors.append([split,x,y,starts]);continue
            tile=f'6_{x}_{y}';rng.shuffle(starts)
            if split=='train':
                quota=min(32,max(0,cap-sum(r['split']=='train' for r in rows)))
            else:quota=1
            for i,j in starts[:quota]:
                rows.append(dict(split=split,tile=tile,row=i,col=j,group=f'{x//4}_{y//4}',bounds=bounds(x,y)))
    assert len({r['tile'] for r in rows})>=16
    grouped={s:{r['group'] for r in rows if r['split']==s} for s in ('train','cal','dev')}
    assert not (grouped['train']&grouped['dev'] or grouped['train']&grouped['cal'] or grouped['dev']&grouped['cal'])
    for split in grouped:
        chosen=[r for r in rows if r['split']==split]
        if not chosen:raise ValueError('empty '+split)
        data=np.lib.format.open_memmap(ROOT/(split+'.npy'),mode='w+',dtype='int16',shape=(len(chosen),256,256))
        previous=None
        for i,r in enumerate(chosen):
            if r['tile']!=previous:
                with rasterio.open(CACHE/(r['tile']+'.tif')) as d:a=d.read(1)
                previous=r['tile']
            y,x=r['row'],r['col'];data[i]=a[y:y+256,x:x+256];r['index']=i
        data.flush();del data
    (ROOT/'crops.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    audit=dict(source='Mapzen AWS z6 GeoTIFF numeric heights',requests=len(jobs),failures=errors,
               excluded_boxes=len(excluded),splits={s:dict(crops=sum(r['split']==s for r in rows),
               tiles=len({r['tile'] for r in rows if r['split']==s}),groups=len(g)) for s,g in grouped.items()})
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2));print(audit['splits'],flush=True)


if __name__=='__main__':main()
