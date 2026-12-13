"""Aggregate matched controls and authorized final fixed evaluations, produce paper figures."""
import json,math,hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from benchmark_eval import O,B,FINAL,rd
from train_gebco_unet_flow import save
from final_v231_prepare import sha
F=O/'figures';F.mkdir(exist_ok=True)
def mapnum(a):
 return {k:float(np.mean(v)) if len(v) else None for k,v in a.items()}
def nested(s):
 d={}
 for k,v in s['mean'].items():
  if v is not None:d['mean_'+k]=v
 for k,v in s['first'].items():
  if v is not None:d['first_'+k]=v
 for k,v in s['probability'].items():d[k]=v
 for k in ('raw_coverage','raw_width','cal_coverage','cal_width'):
  if k in s:d[k]=s[k]
 return d
def mean_by_group(a,field):
 groups=defaultdict(list)
 for r in a:
  if field in r['metrics']:
   for k,v in nested(r['metrics'][field]).items():
    if v is not None:groups[(r['group'],k)].append(v)
 m=defaultdict(list)
 for (g,k),v in groups.items():m[k].append(float(np.mean(v)))
 return dict(groups=len({r['group'] for r in a}),windows=len(a),values=mapnum(m))
def matched_arms():
 orig=Path('outputs/tgrs_v231_global_scale/node075');ref=rd(orig/'summary.json');out={}
 for arm in ('direct','hard','no_floor'):
  root=O/arm/'node075'
  if not (root/'summary.json').exists():
   out[arm]=dict(status='not_complete');continue
  m=rd(root/'summary.json');rr={p.name:rd(p) for p in root.glob('case_*.json')};bb={p.name:rd(p) for p in orig.glob('case_*.json')};assert len(rr)==len(bb)==96 and rr.keys()==bb.keys()
  rows={}
  for cond,v in m['metrics'].items():
   a=[k for k in rr if rr[k]['cohort']==cond];d=np.array([rr[k]['metrics']['mean']['rmse_m']-bb[k]['metrics']['mean']['rmse_m'] for k in a]);rng=np.random.default_rng(1127)
   ci=np.quantile(d[rng.integers(0,len(d),(20000,len(d)))].mean(1),[.025,.975]).tolist() if cond in ('fusion4','fusion8','ETOPO20') else None
   rows[cond]=dict(n=len(d),arm=v,full=ref['metrics'][cond],mean_arm_minus_full=float(d.mean()),full_wins=int((d>0).sum()),group_bootstrap_ci95=ci)
  out[arm]=dict(status='complete',scope='matched continuation from original v2.1b, development only; original frozen model unchanged',metrics=rows,unchanged_original_gate=m['quantitative_gates'])
 save(O/'MATCHED_ARMS.json',out)
 return out
def test(scope):
 cal=rd(O/(scope.upper()+'_CALIBRATION.json'))['multipliers'];root=O/(scope+'_test');rows=[]
 for p in sorted(root.glob('*.json')):
  r=rd(p);v=np.load(p.with_suffix('.npz'));z=v['reference'];u=v['quality']&~v['mask'];cond=r['condition']
  for k in ('v231','regsim'):
   a=v[k];lo,hi=np.quantile(a,[.05,.95],axis=0);s=np.maximum(a.std(0,ddof=1),10);q=cal[cond][k];lo-=q*s;hi+=q*s;r['metrics'][k]['cal_coverage']=float(((lo<=z)&(z<=hi))[u].mean());r['metrics'][k]['cal_width']=float((hi-lo)[u].mean())
  rows.append(r)
 regions={'GEBCO':[r for r in rows if r['source']=='GEBCO2026'],'external':[r for r in rows if r['source']!='GEBCO2026']} if scope=='old' else {'benchmark':rows}
 ans={}
 for reg,a in regions.items():
  ans[reg]={}
  for c in sorted({r['condition'] for r in a}):
   cs=[r for r in a if r['condition']==c];methods=sorted(set.union(*(set(r['metrics']) for r in cs)))
   ans[reg][c]={k:mean_by_group([r for r in cs if k in r['metrics']],k) for k in methods}
 save(O/(scope.upper()+'_TEST_SUMMARY.json'),dict(scope='equal spatial-group or survey mean; independent held group calibration; external transfer empirical',summary=ans,rows=rows))
 return rows,ans
def plot_bench(rows,ans):
 conds=['miss20_real','miss40_real','miss60_real','miss80_real'];x=[20,40,60,80];fig,axs=plt.subplots(2,2,figsize=(7,5),constrained_layout=True)
 for k,lab,color in [('srtm_style','Difference fusion','#1f77b4'),('regression','Regression','#ff7f0e'),('regsim','Prob. regression','#2ca02c'),('v231','Residual CFM','#d62728')]:
  for ax,metric,ylab in zip(axs.flat,['mean_rmse','variogram_score','cal_coverage','cal_width'],['RMSE (m)','Variogram score','Calibrated coverage','Interval width (m)']):
   vals=[ans['benchmark'][c][k]['values'].get(metric) for c in conds]
   if all(v is not None for v in vals):ax.plot(x,vals,'o-',label=lab,color=color)
   ax.set(xlabel='Missing support (%)',ylabel=ylab,xticks=x);ax.grid(alpha=.2)
 axs[0,0].legend(fontsize=7);axs[1,0].legend(fontsize=7);axs[1,0].axhline(.9,c='gray',ls=':');fig.savefig(F/'benchmark_sparsity.png',dpi=300,bbox_inches='tight');plt.close(fig)
 # Representative reference-only selection, except the explicitly labeled failure case.
 lock=rd(B/'BENCHMARK_LOCK.json');cs=lock['cases'];chosen=[]
 for survey in ('PD19MH02','HA1501'):
  r=sorted([x for x in cs if x['source']==survey],key=lambda c:c['relief_m']);chosen.append((r[len(r)//2]['id'],'miss40_real','reference-median relief'))
 junction=sorted([c for c in cs if c['seed']%3==1 and c['id'] not in {r[0] for r in chosen}],key=lambda c:c['id'])
 if junction:chosen.append((junction[0]['id'],'miss40_real','fixed junction-like mask'))
 rr=[r for r in rows if r['condition'].endswith('_real') and r['id'] not in {x[0] for x in chosen}];fail=max(rr,key=lambda r:r['metrics']['v231']['mean']['rmse']-r['metrics']['regression']['mean']['rmse']);assert fail['metrics']['v231']['mean']['rmse']>fail['metrics']['regression']['mean']['rmse'];chosen.append((fail['id'],fail['condition'],'largest CFM-minus-regression RMSE among remaining real-source cases; diagnostic failure'))
 save(O/'VISUAL_SELECTION.json',dict(scope='all quantitative cases retained; representatives by reference terrain/shape; last case specifically selected as hardest relative CFM result, not a random case',selected=chosen))
 for cid,cond,note in chosen:
  p=O/'bench_test'/(cid+'_'+cond+'.npz');v=np.load(p);z=v['reference'];m=v['mask'];c=v['coarse'];dx,dy=float(v['dx']),float(v['dy']);input=np.where(m,z,c);fields=[input,v['srtm_style'][0],v['regression'][0],v['v231'][0],v['v231'].mean(0),z];labels=['Input','Difference fusion','Regression','CFM draw','CFM mean','Reference']
  fig,axs=plt.subplots(2,6,figsize=(12,4.3),constrained_layout=True);lim=max(.5,np.percentile(abs(z-gaussian_filter(z,2)),98))
  for j,(p,lab) in enumerate(zip(fields,labels)):
   dy0,dx0=np.gradient(p,dy,dx);a=(.7+.5*dx0+.5*dy0)/np.sqrt(1+dx0**2+dy0**2);axs[0,j].imshow(a,cmap='gray',vmin=.25,vmax=1);axs[0,j].set_title(lab,fontsize=9);axs[1,j].imshow(p-gaussian_filter(p,2),cmap='RdBu_r',vmin=-lim,vmax=lim)
   for ax in axs[:,j]:ax.contour(m.astype(float),levels=[.5],colors=['#e4ad49'],linewidths=.35);ax.axis('off')
  fig.suptitle(cid+' / '+cond+' / '+('diagnostic failure' if 'diagnostic failure' in note else note),fontsize=10);fig.savefig(F/(cid+'_hillshade.png'),dpi=300,bbox_inches='tight');plt.close(fig)
  row=int(np.argmax((~m).sum(1)));fig,ax=plt.subplots(figsize=(7,3),constrained_layout=True);x=np.arange(len(z))*dx/1000;lo,hi=float(z[row].min()),float(z[row].max())
  for p,lab in zip(fields,labels):ax.plot(x,p[row],label=lab,lw=1.2)
  ax.fill_between(x,lo,hi,where=~m[row],color='gray',alpha=.13);ax.set(xlabel='Distance (km)',ylabel='Elevation (m)',title='Fixed row with maximum missing support');ax.legend(ncol=3,fontsize=7);fig.savefig(F/(cid+'_profile.png'),dpi=300,bbox_inches='tight');plt.close(fig)
  fig=plt.figure(figsize=(10,6),constrained_layout=True);X,Y=np.meshgrid(np.arange(len(z))*dx/1000,np.arange(len(z))*dy/1000);amin=min(float(p.min()) for p in fields);amax=max(float(p.max()) for p in fields)
  for j,(p,lab) in enumerate(zip(fields,labels)):
   ax=fig.add_subplot(2,3,j+1,projection='3d');s=max(1,len(z)//96);ax.plot_surface(X[::s,::s],Y[::s,::s],p[::s,::s],cmap='viridis',vmin=amin,vmax=amax,linewidth=0);ax.set_zlim(amin,amax);ax.view_init(elev=35,azim=-60);ax.set_title(lab,fontsize=9);ax.set_xlabel('km',fontsize=7);ax.set_ylabel('km',fontsize=7);ax.tick_params(labelsize=6)
  fig.savefig(F/(cid+'_3d.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def main():
 assert sha(Path('outputs/tgrs_v231_global_scale/node075/ema.pt'))==rd(FINAL/'FINAL_LOCK.json')['model_sha256']['v231']
 matched_arms();old,oa=test('old');bench,ba=test('bench');assert len(old)==21*6 and len(bench)==len(rd(B/'BENCHMARK_LOCK.json')['cases'])*9
 plot_bench(bench,ba);save(O/'BENCHMARK_REPORT_COMPLETE.json',dict(old_cases=len(old),benchmark_cases=len(bench),frozen_model_unchanged=True))
if __name__=='__main__':main()
