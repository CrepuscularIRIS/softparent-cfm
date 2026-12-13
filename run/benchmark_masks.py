"""Reference-independent coverage shapes from genuine donor grid support; controlled transplantation."""
import json,hashlib
from pathlib import Path
import numpy as np,rasterio
from scipy.ndimage import distance_transform_edt,label
from rasterio.windows import Window
from train_gebco_unet_flow import save
from final_v231_prepare import sha
O=Path('outputs/tgrs_benchmark_p0_v1/benchmark');M=O/'masks';M.mkdir(exist_ok=True)
def main():
 sources=sorted(Path('data/bathymetry_pilot_v0').glob('*/topo-mask.tif'))+sorted(Path('data/external_survey_v1/raw').glob('*.tif'))
 records=[]
 for p in sources:
  with rasterio.open(p) as d:
   rng=np.random.default_rng(int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16));cand=[]
   for _ in range(min(700,max(80,d.width*d.height//4096))):
    if min(d.width,d.height)<128:break
    x=int(rng.integers(0,d.width-127));y=int(rng.integers(0,d.height-127));a=d.read(1,window=Window(x,y,128,128),masked=True);z=np.asarray(a.data);m=(~np.ma.getmaskarray(a))&np.isfinite(z)&(z<0)&(z>=-12000);frac=float(m.mean())
    if not .12<frac<.88:continue
    edges=[m[:5].mean(),m[-5:].mean(),m[:,:5].mean(),m[:,-5:].mean()]
    diffx=float(np.mean(m[:,1:]!=m[:,:-1]));diffy=float(np.mean(m[1:]!=m[:-1]));complexity=diffx+diffy;cid=hashlib.sha256(f'{p}:{x}:{y}'.encode()).hexdigest()[:14]
    cand.append(dict(id=cid,source=str(p),offset=[x,y],fraction=frac,edges=[float(e) for e in edges],complexity=complexity,mask=m))
   if not cand:continue
   # Reference-only candidate shapes, rank on coverage & boundary geometry.
   for target in (.2,.4,.6,.8):
    a=min(cand,key=lambda r:(abs(r['fraction']-target),-r['complexity'],r['id']));records.append(a)
   a=max(cand,key=lambda r:(min(r['edges']),r['complexity']));records.append(a)
 unique={x['id']:x for x in records};records=list(unique.values())
 for r in records:
  np.save(M/(r['id']+'.npy'),r.pop('mask'));r['source_sha256']=sha(Path(r['source']));r['mask_sha256']=sha(M/(r['id']+'.npy'))
 save(M/'MASK_CANDIDATES.json',dict(scope='actual finite negative native donor support shapes only; donor references never used as benchmark targets',records=records))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 fig,axs=plt.subplots((len(records)+5)//6,6,figsize=(12,2.3*((len(records)+5)//6)),squeeze=False)
 for a in axs.flat:a.axis('off')
 for a,r in zip(axs.flat,records):
  a.imshow(np.load(M/(r['id']+'.npy')),cmap='gray',vmin=0,vmax=1);a.set_title(r['id']+'\n'+Path(r['source']).parent.name[:14]+f" {r['fraction']:.2f}",fontsize=7)
 fig.tight_layout();fig.savefig(M/'mask_QA.png',dpi=130)
 print('donors',len(records),flush=True)
if __name__=='__main__':main()
