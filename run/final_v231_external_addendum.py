"""Additional geographic isolation check after metadata audit found historic split overlaps.
No model outputs used in candidate selection; the original primary source lock remains unchanged.
"""
import json,concurrent.futures
from pathlib import Path
from final_v231_prepare import O,D,exclusions,ext_source,rows,P,save
from audit_v23_global_tid import overlap

def main():
 ex=exclusions()+[r['bounds'] for r in rows(Path('data/gebco2026_spatial_v2/references.jsonl')) if r['split']!='train']+[x['bbox'] for x in json.loads(Path('data/bathymetry_pilot_v0/summary.json').read_text())['sites']]+[r['bounds'] for r in json.loads((O/'FINAL_LOCK.json').read_text())['GEBCO']]
 catalog={r['attributes']['SURVEY_NAME']:r for r in rows(P/'noaa_product_candidates.jsonl')};spec=[('PD18PR03','MonaChannel_CUBE_75m.bag.gz'),('PD18PR01','TransitSanJuan_CUBE_75m.bag.gz')];cs=[]
 for name,f in spec:
  r=catalog[name];assert not any(overlap(r['bounds'],a) for a in ex);cs.append(dict(survey=name,filename=f,url=f'https://data.ngdc.noaa.gov/platforms/ocean/ships/pressure_drop/{name}/multibeam/data/version2/products/{f}',catalog_bounds=r['bounds'],metadata_url=r['attributes']['DOWNLOAD_URL']))
 p=O/'EXTERNAL_GEOGRAPHIC_ADDENDUM_LOCK.json';save(p,dict(scope='additional strict held geography source: original two source IDs are new & train disjoint but overlap historical GEBCO evaluation footprints; no external model results consulted; do not replace primary',candidates=cs,selection='first qualified survey in order, up to four windows, reference quality only'))
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(lambda r:ext_source(r,ex),cs))
 save(D/'external_addendum_candidates.json',result);print([(r['survey'],r['status'],len(r['cases']),r.get('error')) for r in result],flush=True)
 import numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from scipy.ndimage import gaussian_filter
 ok=[r for r in result if r['status']=='candidate'];fig,axs=plt.subplots(max(1,len(ok))*2,4,figsize=(10,4*max(1,len(ok))),squeeze=False,constrained_layout=True)
 for i,r in enumerate(ok):
  for j in range(4):
   for a in axs[2*i:2*i+2,j]:a.axis('off')
   if j>=len(r['cases']):continue
   c=r['cases'][j];v=np.load(c['path']);z=v['z'];gy,gx=np.gradient(z,float(v['dy']),float(v['dx']));sh=(.7+.5*gx+.5*gy)/np.sqrt(1+gx*gx+gy*gy);axs[2*i,j].imshow(sh,cmap='gray',vmin=.25,vmax=1);axs[2*i,j].set_title(r['survey']+' '+c['id'][:5]);h=z-gaussian_filter(z,2);l=max(1,np.percentile(abs(h),98));axs[2*i+1,j].imshow(h,cmap='RdBu_r',vmin=-l,vmax=l)
 fig.savefig(D/'external_addendum_quality.png',dpi=150)
if __name__=='__main__':main()
