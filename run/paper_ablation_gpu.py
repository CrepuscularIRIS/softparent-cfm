"""Frozen interventions; separate output, paired random generators. All A interventions are dev-only."""
import argparse, math, time, json
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as F
from learning.reliable_correctable_flow import CorrectableScaleUNet,soft_step,gaussian_draw,root_at
from learning.scale_progressive_flow import dyadic_levels,masked_level,project_parent
from final_v231_eval import score,save_npz
from final_v231_prepare import sha
from train_gebco_unet_flow import dev_cases,save
from eval_v231 import ETO,EXT,OLD,load_npz
O=Path('outputs/tgrs_paper_ablation_v1');FINAL=Path('outputs/tgrs_v231_final')
CK=Path('outputs/tgrs_v231_global_scale/node075/ema.pt')
def rd(p):return json.loads(p.read_text())
def T(a):return torch.as_tensor(a,device='cuda')[None,None]
class NeutralSpacing(torch.nn.Module):
 def __init__(self,m):super().__init__();self.m=m
 def forward(self,x,t,f,sp):return self.m(x,t,f,torch.full_like(sp,100.))
@torch.inference_mode()
def generate(model,z,m,c,sp,ratio,seed,uncertain,steps=32,K=16,mode='soft',present=True):
 y=T(z);ma=T(m);co=T(c);s=torch.tensor([sp],device='cuda',dtype=torch.float32);factor=max(2,2**int(math.floor(math.log2(ratio)))) if present else 16
 arr=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 for i in range(0,K,4):
  n=min(4,K-i);ex=lambda a:a.expand(n,-1,-1,-1);fine=ex(torch.where(ma,y,0.));mask=ex(ma);coarse=ex(co);ps=s.expand(n,-1);gs=[torch.Generator(device='cuda').manual_seed(seed+10000*k) for k in range(i,i+n)]
  pr=torch.full((n,1,1,1),present,device='cuda',dtype=torch.bool);unc=torch.full_like(pr,uncertain);has=torch.zeros_like(pr);parent=coarse.new_zeros((n,1,1,1))
  for fac in dyadic_levels(factor):
   f,obs=masked_level(fine,mask,fac);root=root_at(coarse,fac);r=root.new_full((n,1,1,1),ratio/fac);noise=gaussian_draw(f.shape,'cuda',gs)
   p=soft_step(NeutralSpacing(model) if mode=='no_spacing' else model,root,pr,parent,has,f,obs,ps*fac,r,noise,steps,unc)
   if mode=='hard' and bool(has.any()):p,_=project_parent(p,f,obs,parent,torch.ones_like(parent,dtype=torch.bool))
   parent=p;has=torch.ones_like(has)
  arr.append(parent[:,0].cpu().numpy())
 torch.cuda.synchronize();return np.concatenate(arr),dict(ms_per_draw=(time.perf_counter()-start)*1000/K,peak_GiB=torch.cuda.max_memory_allocated()/2**30)
def cases():
 for a in dev_cases():
  z,m,q=a['z'],a['m'],a['q'];r=a['row'];sp=(r['dx_m'],r['dy_m']);cid=r['id']
  c=F.interpolate(F.avg_pool2d(T(z),8),size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy()
  yield dict(id=cid,group=r['group_id'],condition='fusion8',z=z,m=m,q=q,c=c,sp=sp,ratio=8.,seed=a['seed'],uncertain=False)
  v=load_npz(ETO/(cid+'.npz'));yield dict(id=cid,group=r['group_id'],condition='ETOPO20',z=z,m=m,q=q,c=v['corrected_coarse'],sp=sp,ratio=20.,seed=a['seed'],uncertain=True)
 rows=rd(EXT/'manifest.json')['cases'];meta={r['id']:r for r in rd(EXT/'gebco_coarse/manifest.json')['cases'] if r['status']=='ok'};strict={r['id']:r['full_group_cell_disjoint'] for r in rd(EXT/'group_cell_audit.json')['cases']}
 for r in rows:
  cid=r['id']
  if cid not in meta or not strict.get(cid) or r['aggregation']!=1 or r['cruise'] not in ('NA180','AT50-38'):continue
  v=load_npz(OLD/cid/'real_coarse_band.npz');z=v['reference'];yield dict(id=cid,group=r['cruise'],condition='external_real',z=z,m=v['mask'],q=np.ones_like(z,bool),c=v['corrected_coarse'],sp=(r['dx_m'],r['dy_m']),ratio=meta[cid]['actual_coarse_to_fine_ratio'],seed=r['seed'],uncertain=True)
def evaluate(model,a,tag,steps,K,mode,folder):
 stem=folder/(a['id']+'_'+a['condition']+'_'+tag);p=stem.with_suffix('.json')
 if p.exists() and stem.with_suffix('.npz').exists():return
 z,m,q,c,sp,ratio,seed,uncertain=(a[k] for k in ('z','m','q','c','sp','ratio','seed','uncertain'))
 pred,timing=generate(model,z,m,c,sp,ratio,seed,uncertain,steps,K,mode)
 metrics=score(pred,z,q,m,sp,seed)
 save_npz(stem.with_suffix('.npz'),reference=z,mask=m,quality=q,coarse=c,dx=sp[0],dy=sp[1],draws=pred)
 save(p,dict(id=a['id'],group=a['group'],condition=a['condition'],mode=mode,steps=steps,K=K,metrics=metrics,timing=timing))
 print('DONE',p.name,round(metrics['mean']['rmse'],3),timing,flush=True)
def main(rank):
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
 assert sha(CK)==rd(FINAL/'FINAL_LOCK.json')['model_sha256']['v231']
 m=CorrectableScaleUNet(torch.load(CK,map_location='cpu',weights_only=True)['widths']);m.load_state_dict(torch.load(CK,map_location='cpu',weights_only=True)['model']);m=m.cuda().to(memory_format=torch.channels_last).eval()
 d=O/'gpu';d.mkdir(exist_ok=True)
 # Alternate group assignment, not condition assignment: same case pair never split.
 rows=list(cases());groups=sorted({a['id'] for a in rows});ids=set(groups[rank::2])
 for a in rows:
  if a['id'] not in ids:continue
  evaluate(m,a,'soft32',32,32 if a['condition']=='fusion8' else 16,'soft',d)
  evaluate(m,a,'hard32',32,16,'hard',d)
  evaluate(m,a,'no_spacing32',32,16,'no_spacing',d)
  if a['condition']=='fusion8':
   for steps in (4,8,16):evaluate(m,a,'soft'+str(steps),steps,16,'soft',d)
 # K curves: fixed 9 independent calibration groups, untouched existing blind results only;
 # extend the existing fixed seed sample series, no optimization or model choice on test.
 d=O/'k_extension';d.mkdir(exist_ok=True)
 doc=rd(FINAL/'data/FINAL_CASES.json')
 for c in [x for x in doc['GEBCO'] if x['role']=='calibration'][rank::2]:
  v=np.load(FINAL/'calibration'/(c['id']+'_fusion8.npz'))
  a=dict(id=c['id'],group=c['group'],condition='fusion8',z=v['reference'],m=v['mask'],q=v['quality'],c=v['coarse'],sp=(float(v['dx']),float(v['dy'])),ratio=8.,seed=c['seed'],uncertain=False)
  evaluate(m,a,'K32',32,32,'soft',d)
 save(O/f'rank{rank}_complete.json',dict(status='complete',rank=rank,assigned_ids=len(ids)))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--rank',type=int,required=True);main(p.parse_args().rank)
