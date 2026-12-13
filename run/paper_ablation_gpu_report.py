"""Aggregate paired frozen interventions. No test-based selection or model changes."""
import json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from eval_external_survey_v1 import probability
from paper_ablation_report import O,F,FINAL,rd,save,plot
def main():
 rows={}
 for p in (O/'gpu').glob('*.json'):
  r=rd(p);tag=('soft'+str(r['steps']) if r['mode']=='soft' else r['mode']+str(r['steps']));rows[(r['id'],r['condition'],tag)]=r
 def calc(p,K):
  a=np.load(p);v=a['draws'][:K];z=a['reference'];u=a['quality']&~a['mask'];d=v.mean(0)-z;seed=rd(p.with_suffix('.json'))['id'];seed=int.from_bytes(seed.encode()[:4],'little')
  return float(np.sqrt((d[u]**2).mean())),probability(v,z,u,seed)['variogram_score']
 r=defaultdict(dict)
 for cond in ('fusion8','ETOPO20','external_real'):
  ids=sorted({i for i,c,t in rows if c==cond and t=='hard32' and (i,c,'soft32') in rows and (i,c,'no_spacing32') in rows})
  for tag in ('soft32','hard32','no_spacing32'):
   aa=[rows[i,cond,tag] for i in ids]
   if not aa:continue
   # All A metrics computed over same first 16 draws, common random seeds; use existing stored scores for 16, recalc soft K32.
   vals=[]
   for i,x in zip(ids,aa):
    p=O/'gpu'/f'{i}_{cond}_{tag}.npz';v=np.load(p);a=v['draws'][:16];z=v['reference'];u=v['quality']&~v['mask'];delta=a.mean(0)-z;meta=x['metrics']
    vals.append(dict(rmse=float(np.sqrt((delta[u]**2).mean())),vs=probability(a,z,u,int(i.encode().hex()[:8],16))['variogram_score'],normal=meta['first']['normal_deg'],corr=meta['first']['hf_corr'],sharp=meta['first']['hf_ratio']))
   r[cond][tag]=dict(n=len(vals),mean={k:float(np.mean([a[k] for a in vals if a[k] is not None])) for k in vals[0]},rows=[dict(id=i,**v) for i,v in zip(ids,vals)])
  if ids:
   for tag in ('hard32','no_spacing32'):
    d=np.array([a['rmse']-b['rmse'] for a,b in zip(r[cond][tag]['rows'],r[cond]['soft32']['rows'])]);rng=np.random.default_rng(42)
    r[cond][tag]['paired_rmse_delta']=dict(mean=float(d.mean()),worse=int((d>0).sum()),ci95=None if cond=='external_real' else np.quantile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[.025,.975]).tolist())
 save('A1_A2_interventions.json',dict(result=r,notes='A1 adds exact parent projection after every non-initial stage; A2 zeroes explicit log-spacing FiLM input (100m), preserving true metric parameterization, inference intervention only. External windows are from two dev cruises and not independent spatial groups.'))
 # Fixed illustrative cases: predetermined historical GEBCO representative, first lexicographic external window.
 from scipy.ndimage import gaussian_filter
 for cond in ('fusion8','ETOPO20','external_real'):
  ids=sorted({i for i,c,t in rows if c==cond and t=='hard32' and (i,c,'soft32') in rows})
  if not ids:continue
  cid='259fe1b1000e7f05' if '259fe1b1000e7f05' in ids else ids[0]
  with np.load(O/'gpu'/f'{cid}_{cond}_soft32.npz') as a,np.load(O/'gpu'/f'{cid}_{cond}_hard32.npz') as b:
   z=a['reference'];m=a['mask'];dx,dy=float(a['dx']),float(a['dy']);fields=[z,a['draws'][0],b['draws'][0],a['draws'][:16].mean(0),b['draws'][:16].mean(0)]
   fig,axs=plt.subplots(2,5,figsize=(9,4),constrained_layout=True);limit=max(1,float(np.percentile(abs(z-gaussian_filter(z,2)),98)))
   for j,(v,label) in enumerate(zip(fields,('Reference','Soft draw','Hard draw','Soft mean16','Hard mean16'))):
    gy,gx=np.gradient(v,dy,dx);shade=(.7+.5*gx+.5*gy)/np.sqrt(1+gx*gx+gy*gy);axs[0,j].imshow(shade,cmap='gray',vmin=.25,vmax=1);axs[0,j].set_title(label,fontsize=8)
    axs[1,j].imshow(v-gaussian_filter(v,2),cmap='RdBu_r',vmin=-limit,vmax=limit)
    for ax in axs[:,j]:ax.contour(m.astype(float),levels=[.5],colors=['#e4ad49'],linewidths=.3);ax.axis('off')
   fig.suptitle(cond+' • '+cid+' • common shade and high-pass range');plot(fig,'A1_hard_soft_'+cond)
 # fixed 22 group E1, same K and prefix; timing from actual runs (includes transfer).
 e={}
 for steps in (4,8,16,32):
  tag='soft'+str(steps);aa=[x for (i,c,t),x in rows.items() if t==tag and c=='fusion8']
  if not aa:continue
  vals=[calc(O/'gpu'/f"{a['id']}_fusion8_{tag}.npz",16) for a in aa]
  e[str(steps)]=dict(n=len(aa),rmse=float(np.mean([x[0] for x in vals])),vs=float(np.mean([x[1] for x in vals])),hf_corr=float(np.mean([a['metrics']['first']['hf_corr'] for a in aa])),hf_ratio=float(np.mean([a['metrics']['first']['hf_ratio'] for a in aa])),ms_per_draw=float(np.mean([a['timing']['ms_per_draw'] for a in aa])))
 save('E1_steps.json',e)
 plot_steps(e)
 kk={}
 for K in (1,4,8,16,32):
  def item(p,cal):
   a=np.load(p);v=a['draws'][:K];z=a['reference'];u=a['quality']&~a['mask'];lo,hi=np.quantile(v,[.05,.95],axis=0);sd=np.maximum(v.std(0,ddof=1) if K>1 else np.zeros_like(z),10);non=np.maximum(np.maximum(lo-z,z-hi),0)/sd
   if cal:return float(np.quantile(non[u],.9,method='higher'))
   return dict(rmse=float(np.sqrt(((v.mean(0)-z)[u]**2).mean())),vs=probability(v,z,u,int(p.name[:7],16))['variogram_score'],raw_coverage=float(((lo<=z)&(z<=hi))[u].mean()),raw_width=float((hi-lo)[u].mean()),cal_coverage=float(((lo-mult*sd<=z)&(z<=hi+mult*sd))[u].mean()),cal_width=float((hi-lo+2*mult*sd)[u].mean()))
  calps=sorted((O/'k_extension').glob('*_K32.npz'));testps=sorted((O/'k_extension').glob('*_K32_test.npz'))
  if len(calps)!=9 or len(testps)!=15:continue
  mult=max(item(p,True) for p in calps);a=[item(p,False) for p in testps]
  kk[str(K)]=dict(n_cal=9,n_test=15,multiplier=mult,**{k:float(np.mean([r[k] for r in a])) for k in a[0]})
 if kk:
  save('E2_nested_K.json',dict(scope='New nested fixed noise 32-draw series; split conformal each K independently on 9 frozen calibration groups, 15 blind test groups evaluated without selection; K=1 empirical interval degenerates before floor-based conformal.',results=kk))
  plot_nested_k(kk)
def plot_steps(e):
 fig,axs=plt.subplots(2,2,figsize=(6.8,4.2),constrained_layout=True);xs=list(map(int,e))
 for ax,key,label in zip(axs.flat,('rmse','vs','hf_ratio','ms_per_draw'),('RMSE (m)','Variogram score','High-pass amplitude ratio','Wall time (ms/draw)')):
  ax.plot(xs,[e[str(x)][key] for x in xs],'o-');ax.set(xlabel='Euler steps / level',ylabel=label,xticks=xs);ax.grid(alpha=.2)
 plot(fig,'E1_ode_steps')
def plot_nested_k(kk):
 fig,axs=plt.subplots(2,2,figsize=(6.8,4.4),constrained_layout=True);xs=list(map(int,kk))
 for ax,key,label in zip(axs.flat,('rmse','vs','cal_coverage','cal_width'),('RMSE (m)','Variogram score','Coverage (%)','Interval width (m)')):
  if key=='cal_coverage':
   ax.plot(xs,[100*kk[str(x)]['raw_coverage'] for x in xs],'o--',label='Raw');ax.plot(xs,[100*kk[str(x)][key] for x in xs],'o-',label='Calibrated');ax.axhline(90,ls=':',color='gray',label='Nominal 90%');ax.legend(fontsize=7)
  elif key=='cal_width':
   ax.plot(xs,[kk[str(x)]['raw_width'] for x in xs],'o--',label='Raw');ax.plot(xs,[kk[str(x)][key] for x in xs],'o-',label='Calibrated');ax.legend(fontsize=7)
  else:ax.plot(xs,[kk[str(x)][key] for x in xs],'o-')
  ax.set(xlabel='Ensemble draws K',ylabel=label,xticks=xs);ax.grid(alpha=.2)
 plot(fig,'E2_nested_K')
if __name__=='__main__':main()
