"""Shared split reader. Until final freeze only dev_case rasters are accessible."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from train_gebco_unet_flow import dev_cases
from data_module.product_pairs import SPATIAL
from data_module.manifest import sha256_file
from oceanic_dual_grid_diagnostic import profiles
from affine import Affine
from rasterio.crs import CRS

ROOT=Path('outputs/tgrs_delivery_v1')
def get_cases(split):
    if split=='dev':yield from dev_cases();return
    assert split in ('calibration','test')
    lock_path=ROOT/'FINAL_LOCK.json'
    if not lock_path.exists():raise RuntimeError('Sealed split cannot be read before final method freeze.')
    lock=json.loads(lock_path.read_text())
    assert lock['final_method']=='frozen CFM + fixed innovation correction'
    for path,digest in lock['checkpoint_sha256'].items():assert sha256_file(Path(path))==digest,path
    if split=='test':assert (ROOT/'step4'/'calibration.json').exists(),'Calibration must finish before test'
    dst=ROOT/'step4'/('sealed_cache_'+split);dst.mkdir(parents=True,exist_ok=True)
    rows=[r for line in (SPATIAL/'references.jsonl').open() if (r:=json.loads(line))['split']==split]
    assert len(rows)==len({r['group_id'] for r in rows})=={'calibration':14,'test':18}[split]
    band=np.ones((256,256),bool);band[:,80:176]=False
    for i,r in enumerate(rows):
        path=dst/(r['id']+'.npz')
        if not path.exists():
            def load(key):
                with rasterio.open(SPATIAL/r['files'][key]['path']) as ds:
                    w=Window(128,128,256,256)
                    return ds.read(1,window=w),ds.window_transform(w),ds.crs
            z,transform,crs=load('elevation');q=load('quality')[0].astype(bool)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,z=z,q=q,transform=np.array(transform),crs=str(crs))
            tmp.replace(path)
        with np.load(path) as d:z=d['z'];q=d['q'];transform=Affine(*d['transform'][:6]);crs=CRS.from_string(str(d['crs']))
        yield dict(row=r,z=z,q=q,m=q&band,lanes=profiles(z,q,~band,1,r['dx_m']),transform=transform,crs=crs,
                   seed=(71127 if split=='calibration' else 81127)+i)
