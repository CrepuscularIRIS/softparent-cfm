"""Acquire genuine older 15-arcsecond GEBCO coarse source for strict external survey cases."""
import json,math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import reproject,Resampling
from rasterio.vrt import WarpedVRT
from pyproj import Transformer
from data_module.gebco2026_pilot import ELEVATION
from train_gebco_unet_flow import save
from data_module.manifest import sha256_file
from restore_gebco_unet_flow import write_map
D=Path('data/external_survey_v1')
def run():
    out=D/'gebco_coarse';out.mkdir(exist_ok=True)
    rows=json.loads((D/'manifest.json').read_text())['cases'];rec=[]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='30',GDAL_HTTP_MAX_RETRY='2',VSI_CACHE='TRUE'):
        with rasterio.open(ELEVATION) as ds:
            assert ds.shape==(43200,86400) and ds.crs.to_epsg()==4326
            for r in rows:
                if not r['geographic_disjoint']:continue
                id=r['id'];p=out/(id+'.json')
                if p.exists():rec.append(json.loads(p.read_text()));continue
                try:
                    with rasterio.open(D/'cases'/(id+'.tif')) as ref:
                        tr=ref.transform;crs=ref.crs;shape=ref.shape
                        left,bottom,right,top=r['bounds_wgs84'];lat=(top+bottom)/2
                        coarse_dx=111320*math.cos(math.radians(lat))/240;coarse_dy=110574/240
                        ratio=math.sqrt(coarse_dx*coarse_dy/(r['dx_m']*r['dy_m']))
                        factor=min((4,8),key=lambda s:abs(math.log(ratio/s)))
                        if left>=-180 and right<=180:
                            w=ds.window(left-.015,bottom-.015,right+.015,top+.015)
                            x=max(0,math.floor(w.col_off));y=max(0,math.floor(w.row_off))
                            xmax=min(ds.width,math.ceil(w.col_off+w.width));ymax=min(ds.height,math.ceil(w.row_off+w.height))
                            w=Window(x,y,xmax-x,ymax-y);nodes=ds.read(1,window=w).astype(np.float32);nt=ds.window_transform(w)
                            assert np.isfinite(nodes).all()
                            c=np.full(shape,np.nan,np.float32)
                            reproject(nodes,c,src_transform=nt,src_crs=ds.crs,dst_transform=tr,dst_crs=crs,resampling=Resampling.bilinear,dst_nodata=np.nan)
                            np.savez_compressed(out/(id+'_native.npz'),nodes=nodes,transform=np.array(nt)[:6],crs=str(ds.crs))
                            native=True
                        else:
                            # Dateline crossing: read exact target window through GDAL. No proxy correction without a unique native footprint window.
                            with WarpedVRT(ds,crs=crs,transform=tr,width=shape[1],height=shape[0],resampling=Resampling.bilinear) as vrt:c=vrt.read(1).astype(np.float32)
                            native=False
                        assert np.isfinite(c).all(),id
                        write_map(out/(id+'_aligned.tif'),c,tr,crs)
                        row=dict(id=id,status='ok',source=ELEVATION,source_native_spacing_arcsec=15,actual_coarse_to_fine_ratio=ratio,conditioning_factor=factor,
                                 outside_training_ratio=not (4<=ratio<=8),native_support_available=native,aligned_sha256=sha256_file(out/(id+'_aligned.tif')))
                        if native:row['native_sha256']=sha256_file(out/(id+'_native.npz'))
                        save(p,row);rec.append(row);print(id,round(ratio,2),factor,native,flush=True)
                except Exception as e:
                    row=dict(id=id,status='failed',error=repr(e));rec.append(row);print(row,flush=True)
    save(out/'manifest.json',dict(source=ELEVATION,scope='original GEBCO 2026 product reprojected to new external reference, not target-derived block averages',cases=rec))
if __name__=='__main__':run()
