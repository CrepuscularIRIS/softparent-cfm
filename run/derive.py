"""Post-hoc evaluation on archived, already opened test arrays. No model tuning."""
from pathlib import Path
from collections import defaultdict
import json, hashlib
import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import solve
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parents[1]; out=base/'rewrite_audit'; fig=base/'manuscript/figures'
source=base.parent/'VF-Destriping/outputs/tgrs_benchmark_p0_v1'
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
# A fixed metric exponential covariance model; estimate range/nugget only from occupied observed block centroids.
def krige(z,q,m,c,dx,dy):
    h,w=z.shape; m=m&q
    yy,xx=np.indices(z.shape); p=np.column_stack([xx[m]*dx,yy[m]*dy]); v=(z-c)[m]
    if len(v)==0:return c.copy()
    # At most 16x16 support bins; retain mean residual and centroid in each occupied bin.
    bins=(yy[m]*16//h)*16+xx[m]*16//w
    count=np.bincount(bins,minlength=256); keep=count>0; den=count[keep]
    p=np.column_stack([np.bincount(bins,weights=p[:,i],minlength=256)[keep]/den for i in range(2)])
    v=np.bincount(bins,weights=v,minlength=256)[keep]/den
    result=c.copy(); unknown=q&~m
    if len(v)<3 or np.std(v)<1e-8: result[unknown]+=v.mean()
    else:
        d=pdist(p); g=pdist(v[:,None])**2/2; scale=max(np.std(v)**2,1e-8)
        rmin=max(dx,dy); rmax=np.hypot(h*dy,w*dx)
        fit=least_squares(lambda a: (a[0]*(1-np.exp(-d/a[1]))+a[2]-g/scale),[1,rmax/4,.1],bounds=([.05,rmin,0],[4,rmax,2]),loss='soft_l1')
        sill,r,nug=fit.x
        K=sill*np.exp(-cdist(p,p)/r)+np.eye(len(p))*(nug+1e-6)
        A=np.block([[K,np.ones((len(p),1))],[np.ones((1,len(p))),np.zeros((1,1))]])
        coef=solve(A,np.r_[v,0.],assume_a='sym')
        query=np.column_stack([xx[unknown]*dx,yy[unknown]*dy])
        result[unknown]+=np.concatenate([sill*np.exp(-cdist(query[i:i+4096],p)/r)@coef[:-1]+coef[-1] for i in range(0,len(query),4096)])
    result[m]=z[m]; assert np.array_equal(result[m],z[m]); assert np.isfinite(result[q]).all()
    return result
def slope(x,dx,dy,u):
    gy,gx=np.gradient(x.astype(float),dy,dx,axis=(-2,-1))
    return np.mean(np.hypot(gx,gy)[...,u]>np.tan(np.deg2rad(5)),axis=-1)
rows=[]; kr=[]
for role in ['old_test','bench_test']:
    for p in sorted((source/role).glob('*.npz')):
        j=json.loads(p.with_suffix('.json').read_text()); cond=j['condition']
        with np.load(p) as a:
            if not {'reference','quality','mask','coarse','dx','dy'}.issubset(a.files):continue
            z=a['reference']; q=a['quality'].astype(bool); m=a['mask'].astype(bool); c=a['coarse']; dx=float(a['dx']); dy=float(a['dy'])
            u=q&~m
            if cond in ['fusion4','fusion8','real_coarse','ETOPO20','actual','real'] or ('real' in cond) or ('x' in cond and role=='bench_test'):
                if m.any() and np.any(c!=0):
                    y=krige(z,q,m,c,dx,dy)
                    kr.append(dict(id=j['id'],group=j['group'],source=j['source'],condition=cond,role=role,rmse=float(np.sqrt(np.mean((y[u].astype(float)-z[u])**2))),input_sha256=sha(p)))
            if cond=='fusion8' and j['source']=='GEBCO2026' and role=='old_test':
                ui=binary_erosion(u,structure=np.ones((3,3)))
                truth=float(slope(z,dx,dy,ui)); r=dict(id=j['id'],group=j['group'],truth=truth,input_sha256=sha(p))
                for key in ['v231','regsim']:
                    samples=a[key]; v=slope(samples,dx,dy,ui)
                    r[key]=dict(ensemble=float(v.mean()),mean_map=float(slope(samples.mean(0),dx,dy,ui)),lo=float(np.quantile(v,.05)),hi=float(np.quantile(v,.95)),draws=v.tolist())
                rows.append(r)
assert len(rows)==15
def groupmean(rs,field):
    g=defaultdict(list)
    for r in rs:g[r['group']].append(r[field])
    return float(np.mean([np.mean(x) for x in g.values()]))
summary={}
for name,func in [('CFM mean map',lambda r:r['v231']['mean_map']),('CFM ensemble',lambda r:r['v231']['ensemble']),('Regression ensemble',lambda r:r['regsim']['ensemble'])]:
    err=np.array([func(r)-r['truth'] for r in rows]);summary[name]={'mae_pp':float(np.mean(abs(err))*100),'bias_pp':float(np.mean(err)*100)}
for k in ['v231','regsim']:summary[k+'_raw_functional_coverage']=float(np.mean([r[k]['lo']<=r['truth']<=r[k]['hi'] for r in rows]))
ks={}
for r in kr:ks.setdefault(r['role']+'/'+r['source']+'/'+r['condition'],[]).append(r)
ks={k:dict(n=len(v),rmse=groupmean(v,'rmse')) for k,v in ks.items()}
(out/'derived_results.json').write_text(json.dumps(dict(functional=summary,rows=rows,kriging=ks,kriging_rows=kr),indent=2))
print(summary,ks,flush=True)
# Plot blind absolute dyadic energies (historical hard comparator, not matched arm), slope functional and calibrated UQ.
b=json.load(open(base.parent/'VF-Destriping/outputs/tgrs_paper_ablation_v1/B2_B3_frequency.json'))['blind']['methods']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
f,axs=plt.subplots(1,3,figsize=(7.16,2.65),layout='constrained')
x=np.arange(4); wid=.24
for i,(k,n,c) in enumerate([('v2','Hard-parent precursor','#a0a0a0'),('v1','Direct residual precursor','#d6a05a'),('v231','SoftParent-CFM','#287c8e')]):
    axs[0].bar(x+(i-1)*wid,b[k]['energy'],wid,label=n,color=c)
axs[0].set(xticks=x,xticklabels=['$A_8$','8→4','4→2','2→1'],ylabel='Error energy (m²)',title='(a) Blind scale errors'); axs[0].legend(fontsize=6,frameon=False)
names=list(summary)[:3]; x=np.arange(3)
axs[1].bar(x,[summary[n]['mae_pp'] for n in names],color=['#999999','#287c8e','#d6a05a'])
axs[1].set(xticks=x,xticklabels=['CFM\nmean map','CFM\nensemble','Reg.\nensemble'],ylabel='MAE (percentage points)',title='(b) Steep-slope area')
x=np.arange(3)
for i,(label,cov,w) in enumerate([('Reg. sim.',[94,91.6,97.4],[140.98,151.1,146.9]),('SoftParent-CFM',[95.6,89.2,97.2],[111.40,115,98.7])]):
    axs[2].scatter(w,cov,marker=['o','s'][i],s=32,label=label)
    for wi,ci,t in zip(w,cov,['G8','Ext.','40%']):axs[2].annotate(t,(wi,ci),xytext=(2,3),textcoords='offset points',fontsize=7)
axs[2].axhline(90,color='gray',ls='--',lw=.8);axs[2].set(xlabel='Interval width (m)',ylabel='Coverage (%)',ylim=(85,101),title='(c) Calibrated intervals');axs[2].legend(fontsize=6,loc='lower right',frameon=False)
f.savefig(fig/'rewrite_evidence.pdf');f.savefig(fig/'rewrite_evidence.png',dpi=300)
