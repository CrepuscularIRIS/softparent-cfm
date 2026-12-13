"""Publication figures and summary from frozen receipts. No selection by model performance."""
import json,math
from collections import defaultdict
from pathlib import Path
import numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
O=Path('outputs/tgrs_v231_final');F=O/'manuscript/figures';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':9,'axes.labelsize':9,'legend.fontsize':7})
def read(p):return json.loads(p.read_text())
def figsave(fig,name):fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
def dev_figs():
 a=read(Path('outputs/tgrs_v2_scale_progressive_pilot/oracle_diagnostic/summary.json'))['results'];fig,ax=plt.subplots(figsize=(6.7,2.5));labels=['Low pass ×8','×8→×4','×4→×2','×2→native'];colors=['#aaa','#175b84','#4a9cac','#ea8b57'];b=np.zeros(2)
 for i,name in enumerate(labels):
  x=np.array([a[k]['rollout_error_band_fraction_group_average'][i] for k in ('fusion8','SR8')])*100;ax.barh([0,1],x,left=b,label=name,color=colors[i]);
  for j,v in enumerate(x):
   if v>3:ax.text(b[j]+v/2,j,f'{v:.1f}%',ha='center',va='center',color='white' if i<3 else 'black')
  b+=x
 ax.set(yticks=[0,1],yticklabels=['Fusion ×8','SR ×8'],xlabel='Share of ensemble-mean error energy (%)',xlim=(0,100));ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.19),frameon=False);figsave(fig,'midscale_error')
 a=read(Path('outputs/tgrs_v21b_reliable_scale/observation_information_audit/summary.json'))['results'];keys=['baseline8','edge_strip8','center_strip8','coarse4'];names=['×8 original','+ edge strip','+ center strip','×4 coarse'];fig,axs=plt.subplots(1,2,figsize=(6.7,2.7));axs[0].bar(names,[a[k]['draw_avg_corr'] for k in keys],color='#44899b');axs[1].bar(names,[a[k]['mean_rmse_m'] for k in keys],color='#c7874b');axs[0].set_ylabel('Single-draw high-pass correlation');axs[1].set_ylabel('Ensemble-mean RMSE (m)')
 for ax in axs:ax.tick_params(axis='x',rotation=23);ax.grid(axis='y',alpha=.2)
 fig.suptitle('Information intervention on identical unknown support (development only)');figsave(fig,'information_limit')
 # long-run actual development trajectory
 a=[read(Path(f'outputs/tgrs_v231_global_scale/node{n:03d}/summary.json')) for n in (25,50,75,100)];fig,axs=plt.subplots(1,2,figsize=(6.7,2.5));x=[0,25,50,75,100];axs[0].plot(x,[a[0]['baseline']['fusion8']['rmse']]+[d['metrics']['fusion8']['rmse'] for d in a],'o-');axs[0].set_ylabel('Fusion ×8 RMSE (m)');axs[1].plot(x,[a[0]['baseline']['fusion8']['coverage']*100]+[d['metrics']['fusion8']['coverage']*100 for d in a],'o-',color='#b75b36');axs[1].set_ylabel('Raw 90% coverage (%)');
 for ax in axs:ax.set_xlabel('Continuation progress (%)');ax.axvline(75,color='#888',ls='--');ax.grid(alpha=.2)
 figsave(fig,'training_tradeoff')
 # method architecture: vector-like text boxes at print scale
 fig,ax=plt.subplots(figsize=(7.0,2.4));ax.axis('off');boxes=[(.02,.60,.19,.27,'Coarse grid $C$\nFine mask $M$\nFine data $F$'),(.27,.60,.19,.27,'Observation-only\ninnovation anchor\n$B_{j},s_{j}$'),(.52,.60,.19,.27,'Residual CFM\nmetric spacing\n$\\Delta x_j,\\Delta y_j$'),(.77,.60,.20,.27,'Restore fine\nobservations\n$\\hat Z_j$'),(.52,.14,.19,.25,'Generated soft\nparent $P_{j+1}$'),(.77,.14,.20,.25,'Next scale or\nfinal ensemble')]
 from matplotlib.patches import FancyBboxPatch
 for x,y,w,h,t in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',facecolor='#eaf3f5',edgecolor='#286277'));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7.5)
 for a,b in [((.21,.735),(.27,.735)),((.46,.735),(.52,.735)),((.71,.735),(.77,.735)),((.87,.60),(.87,.39)),((.77,.265),(.71,.265)),((.62,.39),(.62,.60))]:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#333'))
 ax.text(.03,.25,'Original observations persist at every level.\nOnly genuine fine pixels are\nhard-constrained.',fontsize=7,va='center');figsave(fig,'method')

def avg(records):
 # Macro-average over groups, with all windows equal within a group; external survey weighting is equal.
 gg=defaultdict(list)
 for r in records:gg[r['group']].append(r)
 keys=set.intersection(*[set(x['metrics']) for x in records]);out={}
 for k in sorted(keys):
  fs={'rmse':lambda a:a['mean']['rmse'],'normal':lambda a:a['mean']['normal_deg'],'hf_corr':lambda a:a['first']['hf_corr'],'hf_ratio':lambda a:a['first']['hf_ratio'],'vs':lambda a:a['probability']['variogram_score'],'es':lambda a:a['probability']['energy_score_m'],'raw_coverage':lambda a:a.get('raw_coverage'),'raw_width':lambda a:a.get('raw_width'),'cal_coverage':lambda a:a.get('cal_coverage'),'cal_width':lambda a:a.get('cal_width')};o={}
  for name,f in fs.items():
   g=[]
   for rs in gg.values():
    x=[f(r['metrics'][k]) for r in rs];x=[v for v in x if v is not None]
    if x:g.append(np.mean(x))
   o[name]=float(np.mean(g)) if g else None
  out[k]=o
 return out

def plots_for(case,label):
 p=O/'test'/(case['id']+'_fusion8.npz');p=p if p.exists() else O/'external_strict_test'/(case['id']+'_fusion8.npz');a=np.load(p);z=a['reference'];m=a['mask'];dx=float(a['dx']);dy=float(a['dy']);n=len(z);names=['Reference','Bicubic','Diff. fusion','Regression','SwinIR+mask','V1','Hard v2','v2.1b','v2.3.1 mean','v2.3.1 draw'];fields=[z]+[a[k].mean(0) for k in ('bicubic','srtm_style','regression','swinir','v1','v2','v21b','v231')]+[a['v231'][0]];lim=max(1,np.percentile(abs(z-gaussian_filter(z,2)),98));lo=int(n*.3125);hi=int(n*.6875)
 fig,axs=plt.subplots(4,5,figsize=(7.1,5.8),constrained_layout=True)
 for i,(name,v) in enumerate(zip(names,fields)):
  r=(i//5)*2;c=i%5;gy,gx=np.gradient(v,dy,dx);shade=(.7+.5*gx+.5*gy)/np.sqrt(1+gx*gx+gy*gy);axs[r,c].imshow(shade,cmap='gray',vmin=.25,vmax=1);axs[r,c].set_title(name);axs[r+1,c].imshow(v-gaussian_filter(v,2),cmap='RdBu_r',vmin=-lim,vmax=lim)
  for ax in (axs[r,c],axs[r+1,c]):ax.axvline(lo,color='#e4ad49',lw=.5);ax.axvline(hi,color='#e4ad49',lw=.5);ax.set_xticks([]);ax.set_yticks([])
 fig.suptitle(f'{label}: controlled fusion ×8; common shading and high-pass scale (±{lim:.1f} m)');figsave(fig,label+'_shade')
 fig,ax=plt.subplots(figsize=(6.8,2.6));x=np.arange(n)*dx/1000;row=n//2;ax.axvspan(x[lo],x[hi-1],alpha=.12,color='gray',label='Missing band');
 for i,k in enumerate((0,1,3,5,6,7,8,9)):ax.plot(x,fields[k][row],lw=1.6 if k in (0,8) else .9,label=names[k],alpha=1 if k in (0,8) else .75)
 ax.set(xlabel='Distance (km)',ylabel='Elevation (m)');ax.legend(ncol=3);ax.grid(alpha=.15);figsave(fig,label+'_profile')
 fig=plt.figure(figsize=(7,4.8));xx,yy=np.meshgrid(x,np.arange(n)*dy/1000);vmin,vmax=np.percentile(z,[1,99]);
 for i,k in enumerate((0,3,7,8)):
  ax=fig.add_subplot(2,2,i+1,projection='3d');ax.plot_surface(xx[::2,::2],yy[::2,::2],fields[k][::2,::2],cmap='viridis',vmin=vmin,vmax=vmax,linewidth=0,rasterized=True);ax.set_title(names[k]);ax.set_zlim(float(z.min()),float(z.max()));ax.view_init(27,-60);ax.set_xlabel('km');ax.set_ylabel('km');ax.tick_params(labelsize=6)
 figsave(fig,label+'_3d')

def final():
 d=read(O/'data/FINAL_CASES.json');extra=read(O/'data/EXTERNAL_STRICT_CASES.json')['cases'];primary=[read(p) for p in (O/'test').glob('*.json')];strict=[read(p) for p in (O/'external_strict_test').glob('*.json')];assert len(primary)==(15+len(d['external']))*4 and len(strict)==len(extra)*4;r=primary+strict;d['external']+=extra;allout={}
 for region,rr in [('GEBCO',[x for x in r if x['source']=='GEBCO2026']),('external',[x for x in r if x['source']!='GEBCO2026']),('external_primary',[x for x in primary if x['source']!='GEBCO2026'])]+[(s,[x for x in r if x['source']==s]) for s in sorted({x['source'] for x in r if x['source']!='GEBCO2026'})]:
  allout[region]={c:avg([x for x in rr if x['condition']==c]) for c in ('fusion4','fusion8','VF','real_product')}
 (O/'SUMMARY.json').write_text(json.dumps(allout,indent=2)+'\n')
 # Deterministic representative: median reference relief for GEBCO; first locked ID per external survey.
 g=[x for x in d['GEBCO'] if x['role']=='test'];g.sort(key=lambda x:np.ptp(np.percentile(np.load(x['path'])['z'],[5,95])));plots_for(g[len(g)//2],'GEBCO')
 for s in sorted({x['source'] for x in d['external']}):plots_for(sorted([x for x in d['external'] if x['source']==s],key=lambda x:x['id'])[0],s)
 # UQ: only selected v2.3.1 receives calibration. Independent group-calibrated transfer clearly separated.
 cond=['fusion4','fusion8','VF','real_product'];fig,axs=plt.subplots(2,2,figsize=(7,4.6),constrained_layout=True);w=.32;x=np.arange(4)
 for j,reg in enumerate(('GEBCO','external')):
  a=allout[reg];rc=[a[c]['v231']['raw_coverage']*100 for c in cond];cc=[a[c]['v231']['cal_coverage']*100 for c in cond];rw=[a[c]['v231']['raw_width'] for c in cond];cw=[a[c]['v231']['cal_width'] for c in cond];axs[0,j].bar(x-w/2,rc,w,label='Raw');axs[0,j].bar(x+w/2,cc,w,label='Conformal');axs[0,j].axhline(90,ls='--',c='gray');axs[0,j].set(title=reg,ylabel='Coverage (%)',ylim=(0,103));axs[1,j].bar(x-w/2,rw,w);axs[1,j].bar(x+w/2,cw,w);axs[1,j].set_ylabel('Width (m)');
  for ax in axs[:,j]:ax.set_xticks(x,cond,rotation=20)
 axs[0,0].legend();figsave(fig,'uq')
 fig,axs=plt.subplots(1,2,figsize=(6.8,2.8),constrained_layout=True);methods=['regression','v1','v2','v21b','v231'];
 for ax,reg in zip(axs,('GEBCO','external')):ax.bar(methods,[allout[reg]['fusion8'][k]['vs'] for k in methods],color=['#999','#719b9e','#719b9e','#719b9e','#185c7d']);ax.set(title=reg,ylabel='Variogram score (lower is better)');ax.tick_params(axis='x',rotation=25)
 figsave(fig,'variogram')
if __name__=='__main__':
 dev_figs()
 if (O/'test').exists() and len(list((O/'test').glob('*.json')))==76 and len(list((O/'external_strict_test').glob('*.json')))==8:final()
