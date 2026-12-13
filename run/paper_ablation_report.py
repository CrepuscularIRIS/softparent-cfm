"""Offline diagnostics. Blind predictions are immutable; no model selection or fitting."""
import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.ndimage import distance_transform_edt
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('outputs/tgrs_paper_ablation_v1');F=O/'figures';F.mkdir(parents=True,exist_ok=True)
FINAL=Path('outputs/tgrs_v231_final')
def rd(p):return json.loads(Path(p).read_text())
def save(name,v):(O/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def plot(fig,name):fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def band_energy(e,u):
 # Full-field dyadic orthogonal block-average decomposition, then identical unknown-pixel support.
 def low(n):return e.reshape(e.shape[0]//n,n,e.shape[1]//n,n).mean((1,3)).repeat(n,0).repeat(n,1)
 a,b,c=low(8),low(4),low(2)
 u=u.reshape(u.shape[0]//8,8,u.shape[1]//8,8).all((1,3)).repeat(8,0).repeat(8,1)
 v=[float(np.mean(v[u]**2)) for v in (a,b-a,c-b,e-c)]
 assert np.isclose(sum(v),np.mean(e[u]**2),rtol=1e-8,atol=1e-8)
 return v
def summarize_b(rows):
 keys=sorted({m for r in rows for m in r['energy']});out={}
 for k in keys:
  a=[r['energy'][k] for r in rows if k in r['energy']];out[k]=dict(n=len(a),energy=np.mean(a,axis=0).tolist())
 rng=np.random.default_rng(20261129);paired={}
 for k in ('srtm_style','v1','v2'):
  a=np.array([sum(r['energy']['v231'][1:3])-sum(r['energy'][k][1:3]) for r in rows if k in r['energy'] and 'v231' in r['energy']])
  if len(a):paired[k]=dict(n=len(a),wins=int((a<0).sum()),mean_delta_m2=float(a.mean()),ci95=np.percentile(a[rng.integers(0,len(a),(20000,len(a)))].mean(1),[2.5,97.5]).tolist())
 return dict(methods=out,paired=paired)
def b():
 rows=[]
 for p in sorted((FINAL/'test').glob('*fusion8.npz')):
  r=rd(p.with_suffix('.json'))
  if r['source']!='GEBCO2026':continue
  with np.load(p) as a:
   z=a['reference'].astype(float);u=a['quality']&~a['mask'];rows.append(dict(group=r['group'],energy={k:band_energy(a[k].mean(0).astype(float)-z,u) for k in ('srtm_style','regression','v1','v2','v21b','v231')}))
 assert len(rows)==15
 out={'blind':summarize_b(rows),'blind_rows':rows,'definition':'Orthogonal dyadic block-average decomposition on complete quality-qualified unknown 8×8 blocks, as in the historical diagnostic; exact sum to MSE on this common support.'}
 dev=[]
 for p in sorted((O/'gpu').glob('*fusion8_soft32.npz')):
  cid=p.name.split('_')[0];base=Path(f'outputs/tgrs_delivery_v1/core/dev/fusion8_zero_{cid}.npz');other=O/'dev_chain'/(cid+'.npz')
  if not base.exists():continue
  with np.load(p) as a,np.load(base) as v:
   z=a['reference'].astype(float);u=a['quality']&~a['mask'];assert np.array_equal(a['reference'],v['reference']) and np.array_equal(a['mask'],v['mask'])
   en={'v231':band_energy(a['draws'][:16].mean(0).astype(float)-z,u)}
   for k,old in [('srtm_style','srtm15_style'),('regression','regression'),('v1','original_cfm')]:en[k]=band_energy(v[old].mean(0).astype(float)-z,u)
   if other.exists():
    with np.load(other) as t:
     for k in ('v2','v21b'):en[k]=band_energy(t[k].mean(0).astype(float)-z,u)
   dev.append(dict(group=rd(p.with_suffix('.json'))['group'],energy=en))
 if dev:out.update(dev=summarize_b(dev),dev_rows=dev)
 save('B2_B3_frequency.json',out)
 fig,axs=plt.subplots(1,2,figsize=(7,3),constrained_layout=True)
 for ax,scope in zip(axs,('blind','dev')):
  if scope not in out:ax.axis('off');continue
  m=out[scope]['methods'];ks=[k for k in ('srtm_style','regression','v1','v2','v21b','v231') if k in m];v=np.array([m[k]['energy'] for k in ks]);base=np.zeros(len(ks))
  for i,label in enumerate(('Low-pass ×8','×8→×4','×4→×2','×2→1')):
   ax.bar(ks,v[:,i],bottom=base,label=label);base+=v[:,i]
  ax.set(title=('Blind (15 groups)' if scope=='blind' else 'Development (22 groups)')+(' (partial)' if scope=='dev' and len(dev)<22 else ''),ylabel='Band error energy (m²)');ax.set_xticks(ks,labels=[{'srtm_style':'Difference fusion','regression':'Regression','v1':'V1','v2':'Hard v2','v21b':'v2.1b','v231':'v2.3.1'}[k] for k in ks],rotation=32,ha='right')
 axs[0].legend(fontsize=7);plot(fig,'B2_absolute_band_energy')
def d():
 nodes={str(n):rd(f'outputs/tgrs_v231_global_scale/node{n:03d}/summary.json') for n in (25,50,75,100)}
 r={n:v['metrics'] for n,v in nodes.items()};save('D2_training_nodes.json',r)
 fig,axs=plt.subplots(1,3,figsize=(9,2.8),constrained_layout=True);x=[25,50,75,100]
 for k in ('fusion4','fusion8'):axs[0].plot(x,[r[str(n)][k]['rmse'] for n in x],'o-',label=k);axs[2].plot(x,[100*r[str(n)][k]['coverage'] for n in x],'o-',label=k)
 for k in ('ETOPO20','NA180/real_coarse_band','AT50-38/real_coarse_band'):axs[1].plot(x,[r[str(n)][k]['rmse'] for n in x],'o-',label=k)
 for ax,lab in zip(axs,('GEBCO RMSE (m)','Real-product RMSE (m)','Raw coverage (%)')):
  ax.set(xlabel='Training progress (%)',ylabel=lab);ax.axvline(75,ls='--',c='gray');ax.legend(fontsize=6);ax.grid(alpha=.2)
 plot(fig,'D2_training_trajectory')
 root=Path('data/tgrs_v23_global_scale');data=dict(tid_packing=rd(root/'tid_packing_upper.json'),noaa=rd(root/'noaa_surveys/audit.json'),visual=rd(root/'noaa_surveys/visual_quality_review.json'),training_lock=rd(root/'v231_training/TRAIN_LOCK.json'));save('D3_data_audit.json',data)
 fig,axs=plt.subplots(1,2,figsize=(7,3.0),constrained_layout=True)
 a=data['tid_packing']['tiles'];x=np.arange(len(a));axs[0].bar(x-.18,[r['counts']['new_overlap25_upper'] for r in a],.36,label='≤25% overlap');axs[0].bar(x+.18,[r['counts']['new_overlap50_upper'] for r in a],.36,label='≤50% overlap');axs[0].set(xticks=x,xticklabels=[f'T{i+1}' for i in x],ylabel='Optimistic new-window upper bound',title='GEBCO TID capacity');axs[0].legend(fontsize=7)
 vals=[data['noaa']['locked_surveys'],data['noaa']['native_metadata_verified'],data['noaa']['surveys_with_admitted_windows'],data['visual']['surveys_after_quarantine']];labels=['Attempted','Metadata','Numeric windows','Retained after QA'];axs[1].barh(labels[::-1],vals[::-1],color='#44899b');axs[1].set(title='NOAA survey audit',xlabel='Survey count',xlim=(0,48))
 for i,v in enumerate(vals[::-1]):axs[1].text(v+.5,i,str(v),va='center')
 plot(fig,'D3_data_audit')
def f():
 cal=rd(FINAL/'CALIBRATION.json')['multipliers'];rows=[];bins=np.array([0,.25,.5,1,2,4,8,16,32,64,128,np.inf]);all_paths=list((FINAL/'test').glob('*.npz'))+list((FINAL/'external_strict_test').glob('*.npz'))
 for p in sorted(all_paths):
  meta=rd(p.with_suffix('.json'));cond=meta['condition'];region='GEBCO' if meta['source']=='GEBCO2026' else 'external'
  with np.load(p) as a:
   z=a['reference'];m=a['mask'];u=a['quality']&~m;v=a['v231'];mu=v.mean(0);err=mu-z;dist=distance_transform_edt(~m,sampling=(float(a['dy']),float(a['dx'])))/1000
   lo,hi=np.quantile(v,[.05,.95],axis=0);sd=v.std(0,ddof=1);s=np.maximum(sd,10);c=cal[cond];lo-=c*s;hi+=c*s;covered=(lo<=z)&(z<=hi);width=hi-lo;bias=float(err[u].mean())
   rr=[]
   for i in range(len(bins)-1):
    mask=u&(dist>=bins[i])&(dist<bins[i+1])
    if mask.any():rr.append(dict(bin=i,n=int(mask.sum()),mae=float(abs(err[mask]).mean()),width=float(width[mask].mean()),coverage=float(covered[mask].mean())))
   rows.append(dict(id=meta['id'],group=meta['group'],source=meta['source'],region=region,cohort=p.parent.name,condition=cond,dist=rr,bias=bias,rmse=float(np.sqrt(np.mean(err[u]**2))),centered_rmse=float(np.sqrt(np.mean((err[u]-bias)**2))),sd=float(sd[u].mean()),coverage=float(covered[u].mean()),oracle_debiased_coverage=float(((lo-bias<=z)&(z<=hi-bias))[u].mean()),below=float((z[u]<lo[u]).mean()),above=float((z[u]>hi[u]).mean())))
 summary={}
 for name,rr in [('GEBCO',[r for r in rows if r['region']=='GEBCO']),('external_primary',[r for r in rows if r['region']=='external' and r['cohort']=='test']),('external_strict',[r for r in rows if r['cohort']=='external_strict_test']),('external_all',[r for r in rows if r['region']=='external'])]:
  a=[r for r in rr if r['condition']=='real_product']
  if a:summary[name]=dict(n=len(a),**{k:float(np.mean([r[k] for r in a])) for k in ('bias','rmse','centered_rmse','sd','coverage','oracle_debiased_coverage','below','above')})
 # Within-window monotonicity is separate from pooling windows of different footprints.
 from scipy.stats import spearmanr
 monotonic={}
 for reg in ('GEBCO','external'):
  for cond in ('fusion8','real_product'):
   v=[r for r in rows if r['region']==reg and r['condition']==cond]
   stats={}
   for key in ('mae','width'):
    a=[float(spearmanr([q['bin'] for q in r['dist']],[q[key] for q in r['dist']]).statistic) for r in v if len(r['dist'])>=3 and np.std([q[key] for q in r['dist']])>0]
    stats[key]=dict(window_count=len(a),mean_spearman=float(np.mean(a)) if a else None,positive=sum(x>0 for x in a))
   monotonic[reg+'/'+cond]=stats
 save('F2_F3_distance_transfer.json',dict(distance_window_monotonicity=monotonic,real_product_summary=summary,bins_km=[float(x) if np.isfinite(x) else 'inf' for x in bins],rows=rows,oracle_note='Reference-derived per-window mean shift is diagnostic only, not a deployable correction.'))
 fig,axs=plt.subplots(2,2,figsize=(7,5),constrained_layout=True)
 for col,reg in enumerate(('GEBCO','external')):
  for cond in ('fusion8','real_product'):
   v=defaultdict(list)
   for r in rows:
    if r['region']==reg and r['condition']==cond:
     for a in r['dist']:v[a['bin']].append(a)
   ks=sorted(v);x=[np.sqrt(max(bins[k],.0625)*bins[k+1]) for k in ks if np.isfinite(bins[k+1])];ks=ks[:len(x)]
   for ax,key in zip(axs[:,col],('mae','width')):ax.plot(x,[np.mean([a[key] for a in v[k]]) for k in ks],'o-',label=cond);ax.set_xscale('log');ax.set(title=reg,ylabel=key+' (m)',xlabel='Distance from swath (km)');ax.legend(fontsize=7);ax.grid(alpha=.2)
 plot(fig,'F2_distance_from_swath')
def historical():
 root=Path('outputs');a=rd(root/'gebco_method_ablation_v1/summary.json');g=rd(root/'gebco_gradient_calibrated_v1/summary.json');v=rd(root/'tgrs_v21c_simple_audit/summary.json');sim=rd(root/'gebco_sim_rf_phase2_v1/summary.json')
 sav={k:{m:{'mean_rmse':a['mean']['rmse_m'],'vs':a['probability']['variogram_score']} for m,a in val.items() if 'mean' in a and 'probability' in a} for k,val in sim.items()}
 real=[]
 for p in sorted((root/'tgrs_delivery_v1/step2/etopo5').glob('*.npz')):
  with np.load(p) as data:
   z=data['reference'];u=data['quality']&~data['mask'];r={}
   for key in ('raw_coarse','corrected_coarse','base','corrected_base','regression','corrected_regression','cfm','corrected_cfm'):
    value=data[key];value=value.mean(0) if value.ndim==3 else value;r[key]=float(np.sqrt(np.mean((value[u]-z[u])**2)))
   d=z.shape[0]//20*20;eligible=u[:d,:d].reshape(d//20,20,d//20,20).all((1,3))
   for key in ('raw_coarse','corrected_coarse'):
    value=data[key];e=(value[:d,:d]-z[:d,:d]).reshape(d//20,20,d//20,20).mean((1,3));r[key+'_aligned20_block_rmse']=float(np.sqrt(np.mean(e[eligible]**2)))
   real.append(dict(id=p.stem,**r))
 save('A3_A4_C4_historical.json',dict(normalization_audit=rd(root/'tgrs_v21_correctable_scale/normalization_audit.json'),real_etopo_paired=real,normalization_review='Ideation/TGRS_V21_V22_REPAIR_REVIEW.zh.md',naive_normal={k:x for k,x in a.items() if 'fusion/8' in k},gradient_calibrated=g['means']['fusion8'],v21c={k:x['dev'] for k,x in v.items()},sim_rf=sav,scope='Historical matched comparisons only; not pooled as one experiment across architectures.'))
if __name__=='__main__':
 b();d();f();historical()
