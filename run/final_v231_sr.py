"""Supplementary fixed native pure-SR comparator (no final-model changes)."""
import argparse,json,math
import numpy as np,torch
from torch.nn import functional as F
from final_v231_eval import load_all,rd,draw,tensor,score,save_npz,save,norm,O,D,sha
from learning.gebco_unet_flow import prepare_inputs,regress
@torch.inference_mode()
def run(rank):
 torch.set_num_threads(2);mset=load_all(False);d=rd(D/'FINAL_CASES.json');cases=[c for c in d['GEBCO'] if c['role']=='test']+d['external']+rd(D/'EXTERNAL_STRICT_CASES.json')['cases'];out=O/'SR_test';out.mkdir(exist_ok=True)
 for c in cases[rank::2]:
  a=np.load(c['path']);assert sha(__import__('pathlib').Path(c['path']))==c['sha256'];z=a['z'];q=a['q'];m=np.zeros_like(q);sp=(float(a['dx']),float(a['dy']));y=tensor(z);mask=tensor(m);seed=c['seed']
  for s in (4,8):
   tag=f"{c['id']}_SR{s}";p=out/(tag+'.json');npz=p.with_suffix('.npz');
   if p.exists() and npz.exists():continue
   low=F.avg_pool2d(y,s);co=F.interpolate(low,size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy();preds={k:draw(mset[k],k,z,m,co,float(s),sp,seed,True,False) for k in ('v1','v2','v21b','v231')};f,b,sc=prepare_inputs(tensor(co),torch.full_like(y,torch.nan),mask,torch.ones_like(mask[:,:,:1,:1]),s);preds['regression']=regress(mset['regression'],f,b,sc,mask)[:,0].cpu().numpy();preds['bicubic']=co[None];ce,sc=norm(low)
   with torch.autocast('cuda',dtype=torch.bfloat16):pr=mset[f'swin{s}']((low-ce)/sc)
   preds['swinir']=(pr.float()*sc+ce)[:,0].cpu().numpy();scores={k:score(a,z,q,m,sp,seed) for k,a in preds.items()};save_npz(npz,reference=z,quality=q,mask=m,dx=sp[0],dy=sp[1],**preds);save(p,dict(id=c['id'],group=c['group'],source=c['source'],condition=f'SR{s}',metrics=scores));print(c['id'],f'SR{s}',round(scores['v231']['mean']['rmse'],2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,required=True);run(p.parse_args().rank)
