"""Summarize development pilot and optional prior-viewed product stress; no sealed inputs."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy.ndimage import gaussian_filter
R1=Path('outputs/gebco_r1_full_training_v2');O=Path('outputs/tgrs_v2_scale_progressive_pilot');RIDGE='259fe1b1000e7f05'
MODES=('fusion4','fusion8','SR4','SR8','VF0')

def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def grid(items,output,band=None):
    ref=items[0][1];dx,dy=items[0][2];v=max(1.e-3,np.quantile(abs(ref-gaussian_filter(ref,2)),.98));ls=LightSource(315,45);fig,ax=plt.subplots(2,len(items),figsize=(2.7*len(items),5.4),squeeze=False)
    for j,(name,z,_) in enumerate(items):
        ax[0,j].imshow(ls.hillshade(z,dx=dx,dy=dy),cmap='gray',vmin=0,vmax=1);ax[0,j].set_title(name);ax[1,j].imshow(z-gaussian_filter(z,2),cmap='RdBu_r',vmin=-v,vmax=v)
        for a in ax[:,j]:
            if band:
                for b in band:a.axvline(b,color='orange',lw=.6)
            a.set_xticks([]);a.set_yticks([])
    ax[0,0].set_ylabel('Hillshade');ax[1,0].set_ylabel('High-pass (m)');fig.tight_layout();fig.savefig(output,dpi=115);plt.close(fig)

def paired(m,k,typ,new,old):
    a={x['id']:x for p in new.glob(f'{m}_*.json') if (x:=read(p))};b={x['id']:x for p in old.glob(f'{m}_*.json') if (x:=read(p))};assert set(a)==set(b) and len(a)==22
    ids=sorted(i for i in a if k in a[i]['scores'][typ] and k in b[i]['scores'][typ]);av=np.array([a[i]['scores'][typ][k] for i in ids]);bv=np.array([b[i]['scores'][typ][k] for i in ids]);d=av-bv
    ix=np.random.default_rng(1127).integers(len(d),size=(10000,len(d)));return dict(old=float(bv.mean()),new=float(av.mean()),delta=float(d.mean()),ci95=np.quantile(d[ix].mean(1),[.025,.975]).tolist(),n=len(d))

def main():
    h=read(O/'history.json');nodes=[('V1-26',R1/'baseline_epoch26'),('v2-5',O/'epoch005'),('v2-20',O/'epoch020')];nodes=[(n,p) for n,p in nodes if (p/'summary.json').exists()];ss={n:read(p/'summary.json') for n,p in nodes};mkeys=[('first','rmse_m'),('mean','rmse_m'),('first','normal_native_deg'),('mean','peak_offset_m'),('draw_average','detail_std_ratio'),('draw_average','detail_correlation'),('probability','energy_score_m'),('probability','variogram_score'),('probability','raw_picp90')]
    lines=['# v2 Next-Scale 开发 pilot 实测报告','',f'{h[-1]["epoch"]}/20轮，{h[-1]["step"]}更新；不是最终训练或测试。旧V1原开发集作共同参照；22个开发组、五类条件、16独立固定噪声、32步/级。','', '| 节点 | 条件 | 单样本RMSE | 均值RMSE | 首样本法线 | 均值峰位m | 高频幅度 | 高频相关 | ES | VS | 原始覆盖率 |','|---|---|'+ '---:|'*len(mkeys)]
    for n,s in ss.items():
        for m in MODES:
            lines.append('| '+n+' | '+m+' | '+' | '.join(f'{s[m][k][v]:.4f}' if v in s[m][k] else '—' for k,v in mkeys)+' |')
    for n,p in nodes:
        if (p/'audit.json').exists():lines+=['',f'{n} 数值投影验收：`{read(p/"audit.json")}`。']
    if 'v2-20' in ss:
        pairs={m:{typ+'/'+k:paired(m,k,typ,O/'epoch020',R1/'baseline_epoch26') for typ,k in mkeys} for m in MODES}
        write(O/'paired_vs_v1.json',pairs);a=read(O/'epoch020/audit.json');g={'known_and_coarse_identity':a['known_exact'] and a['max_coarse_error_m']<=.01,'fusion8_corr':pairs['fusion8']['draw_average/detail_correlation']['delta']>=.05 and pairs['fusion8']['draw_average/detail_correlation']['ci95'][0]>0,'SR8_corr':pairs['SR8']['draw_average/detail_correlation']['delta']>=.05 and pairs['SR8']['draw_average/detail_correlation']['ci95'][0]>0,'fusion8_mean_rmse':ss['v2-20']['fusion8']['mean']['rmse_m']<=1.01*ss['V1-26']['fusion8']['mean']['rmse_m'],'fusion8_VS':ss['v2-20']['fusion8']['probability']['variogram_score']<=1.05*ss['V1-26']['fusion8']['probability']['variogram_score'],'fusion8_amplitude':.8<=ss['v2-20']['fusion8']['draw_average']['detail_std_ratio']<=1.2}
        write(O/'pilot_gates.json',dict(passed_all=all(g.values()),gates=g,scope='engineering feasibility and comparative development quality only; not proof of long-budget convergence'))
        lines+=['','## 开发门槛','',*[f'- {k}: {"PASS" if b else "FAIL"}' for k,b in g.items()]]
    for m in MODES:
        a=np.load(R1/'baseline_epoch26'/f'{m}_{RIDGE}.npz');ref=a['reference'];sp=(float(a['dx']),float(a['dy']));items=[('Reference',ref,sp),('Base',a['base'],sp),('V1 draw',a['draws'][0],sp),('V1 mean',a['draws'].mean(0),sp)];a.close()
        for n,p in nodes[1:]:
            f=p/f'{m}_{RIDGE}.npz'
            if f.exists():
                with np.load(f) as d:items.extend([(n+' draw',d['draws'][0],sp),(n+' mean',d['draws'].mean(0),sp)])
        grid(items,O/f'{m}_ridge.png',band=(80,176) if m.startswith('fusion') or m=='VF0' else None)
    stress=O/'stress';rows=[read(p) for p in stress.glob('*.json') if p.name!='summary.json'] if stress.exists() else []
    if rows:
        groups=defaultdict(list)
        for r in rows:
            key=r['cruise']+'/'+r['condition'] if 'cruise' in r else 'GEBCO/'+('etopo20' if 'real ETOPO5' in r['scope'] else 'area20')
            groups[key].append(r)
        summary={}
        lines+=['','## 既已打开的外部开发应力验证（绝不用于最终独立测试）','','| 场景 | 窗数 | 基础均值 RMSE | V1均值 RMSE | v2均值 RMSE | v1 VS | v2 VS | 最大原生约束误差（仅可信面积均值）|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for k,rr in sorted(groups.items()):
            vals={m:{'rmse':float(np.mean([r['metrics'][m]['mean']['rmse_m'] for r in rr])),'vs':float(np.mean([r['metrics'][m]['probability']['variogram_score'] for r in rr]))} for m in rr[0]['metrics']}
            native=[r['audit']['native_coarse_max_m'] for r in rr if r['audit']['native_coarse_max_m'] is not None];summary[k]=dict(n=len(rr),methods=vals,max_native_constraint_m=max(native) if native else None)
            s=lambda m,metric:f'{vals[m][metric]:.3f}' if m in vals else '—'
            lines.append(f'| {k} | {len(rr)} | {s("base","rmse")} | {s("v1","rmse")} | {s("v2","rmse")} | {s("v1","vs")} | {s("v2","vs")} | {max(native) if native else "—"} |')
        write(stress/'summary.json',summary)
        for p in stress.glob('*.npz'):
            with np.load(p) as d:
                sp=(float(d['dx']),float(d['dy']));items=[('Reference',d['reference'],sp)]
                if 'base' in d:items.append(('Fusion base',d['base'][0],sp))
                if 'v1' in d:items.append(('V1 mean16',d['v1'].mean(0),sp))
                items.extend([('v2 draw',d['draws'][0],sp),('v2 mean16',d['draws'].mean(0),sp)])
            grid(items,stress/(p.stem+'.png'))
    (O/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
