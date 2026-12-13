"""Final report and paper copy from measured fixed-endpoint DDPM results only."""
from pathlib import Path
from collections import defaultdict
import json,hashlib,math,re,shutil,subprocess
import numpy as np
P=Path('outputs/tgrs_fair_sr3_ddpm_v1');B=Path('outputs/tgrs_benchmark_p0_v1');A=Path('outputs/tgrs_paper_ablation_v1')
OLD=B/'manuscript_polished';M=P/'manuscript';F=Path('outputs/tgrs_v231_final')
def rd(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def aggregate(rows,method):
 groups=defaultdict(list)
 for r in rows:
  if method in r['metrics']:groups[r['group']].append(r['metrics'][method])
 fields={'rmse':lambda v:v['mean']['rmse'],'normal':lambda v:v['mean']['normal_deg'],'es':lambda v:v['probability']['energy_score_m'],'vs':lambda v:v['probability']['variogram_score'],'coverage':lambda v:v.get('cal_coverage'),'width':lambda v:v.get('cal_width'),'time_s':lambda v:v.get('time_s')}
 out={}
 for label,get in fields.items():
  vals=[]
  for g in groups.values():
   x=[get(r) for r in g if get(r) is not None]
   if x:vals.append(float(np.mean(x)))
  out[label]=float(np.mean(vals)) if vals else None
 return out
def collect():
 lock=rd(P/'MODEL_LOCK.json');assert sha(Path(lock['checkpoint']))==lock['sha256'];assert sha(Path('outputs/tgrs_v231_global_scale/node075/ema.pt'))==lock['original_frozen_sha256']
 assert (P/'EVAL_COMPLETE.txt').exists()
 totals={};joined={};wins={}
 for scope,role,count in [('old','old_test',126),('bench','bench_test',108)]:
  calrole=scope+'_cal';assert len(list((P/calrole).glob('*.json')))==(54 if scope=='old' else 81)
  original=rd(B/('OLD_TEST_SUMMARY.json' if scope=='old' else 'BENCH_TEST_SUMMARY.json'))['rows']
  rr=sorted((P/role).glob('*.json'));assert len(rr)==len(original)==count
  by={(r['id'],r['condition']):r for r in original};ret=[]
  for p in rr:
   new=rd(p);r=by[(new['id'],new['condition'])]
   assert new['model_sha256']==lock['sha256'] and new['known_exact'] and new['metrics']['known_exact'] and new['source_json_sha256']==sha(B/role/p.name)
   assert new['source_npz_sha256']==sha(B/role/p.with_suffix('.npz').name)
   assert p.with_suffix('.npz').is_file()
   q={**r,'metrics':dict(r['metrics'])};q['metrics']['sr3_ddpm']={**new['metrics'],'time_s':new['timing_s']}
   if new['K4_VF'] is not None:q['metrics']['sr3_ddpm_K4']=new['K4_VF']
   ret.append(q)
  joined[scope]=ret
  sections={'GEBCO':[r for r in ret if r['source']=='GEBCO2026'],'external':[r for r in ret if r['source']!='GEBCO2026']} if scope=='old' else {'benchmark':ret}
  for k,rows in sections.items():
   totals[k]={}
   for c in sorted({r['condition'] for r in rows}):
    rs=[r for r in rows if r['condition']==c];ks=set.intersection(*(set(r['metrics']) for r in rs));totals[k][c]={m:aggregate(rs,m) for m in sorted(ks)}
  wins[scope]={k:sum(get(r['metrics']['v231'])<get(r['metrics']['sr3_ddpm']) for r in ret) for k,get in [('rmse',lambda x:x['mean']['rmse']),('vs',lambda x:x['probability']['variogram_score']),('es',lambda x:x['probability']['energy_score_m'])]}
 timing=rd(P/'MATCHED_TIMING.json')
 return {'scope':'fixed endpoint only; same locked calibration and test inputs; survey/group macro means','model_lock':lock,'aggregate':totals,'paired_CFM_better':wins,'timing':timing,'counts':{k:len(v) for k,v in joined.items()}}
def fmt(x,n=2):return '--' if x is None else f'{x:.{n}f}'
def metric(T,region,condition,method,k='rmse'):
 return T[region][condition][method][k] if method in T[region][condition] else None
def table(label,caption,cols,head,rows,wide=True):
 env='table*' if wide else 'table'
 s=[r'\begin{'+env+r'}[!t]',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\centering\small\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{'+cols+r'}\toprule',head+r'\\\midrule']
 s+=[' & '.join(map(str,r))+r'\\' for r in rows]
 s +=[r'\bottomrule\end{tabular}',r'\end{'+env+'}']
 return '\n'.join(s)
def compose(res):
 T=res['aggregate'];tim=res['timing']['results'];w=res['paired_CFM_better']
 # Keep previous manuscript independent and preserve its source figures.
 M.mkdir(exist_ok=True);shutil.copytree(OLD/'figures',M/'figures',dirs_exist_ok=True)
 for p in OLD.glob('*.tex'):shutil.copy2(p,M/p.name)
 for n in ['REFERENCE_AUDIT.md','NUMERIC_AUDIT.json','FIGURE_RECEIPT.json']:shutil.copy2(OLD/n,M/n)
 old_src=(OLD/'main.tex').read_text()
 # Frozen table values for bicubic, SwinIR and other historical controls came from
 # the original publication table; new stochastic rows are derived from matched records.
 primary={
 'Bicubic':[20.13,38.01,12.76,19.38,20.78,39.55,11.53,19.05],
 'Difference fusion':[20.14,38.04,12.78,19.62,None,None,None,None],
 'Regression':[17.44,32.75,12.05,16.56,18.95,35.26,11.57,16.63],
 'SwinIR':[17.77,33.33,12.08,16.57,18.33,34.86,10.95,16.38],
 }
 methods=[('Bicubic','bicubic','0','--',1),('Difference fusion','srtm_style','0','--',1),('Regression','regression','9.90M','G',1),('SwinIR','swinir','12.04M','G',1),('Prob. regression','regsim','9.90M','G+dev',16),('SR3-DDPM','sr3_ddpm','39.20M','M',16),('SoftParent-CFM','v231','39.20M','M',16)]
 part=[]
 for title,prefix,suffix,offset in [('tab:main','fusion','fusion8',0),('tab:sr_main','SR','SR8',4)]:
  rr=[]
  for name,method,params,pool,k in methods:
   if title=='tab:sr_main' and method=='srtm_style':continue
   a=primary[name][offset:offset+4] if name in primary else [metric(T,r,prefix+str(f),method) for r in ('GEBCO','external') for f in (4,8)]
   timkey={'srtm_style':'difference_fusion','regsim':'prob_regression','v231':'SoftParent-CFM_K16','sr3_ddpm':'SR3-DDPM_K16'}.get(method,method)
   rr.append([name,params,pool,str(k),*[fmt(x) for x in a],fmt(tim[suffix].get(timkey),3)])
  cap=('Nonuniform controlled coarse--fine fusion' if offset==0 else 'Native pure super-resolution')+' (RMSE, m). G: original 12,480 GEBCO-window pool; M: 12,557 GEBCO windows (195 groups) + 2,055 survey windows (26 surveys); dev: observed-only residual fitting with a development-only fallback. Costs are synchronized warmed wall seconds on one fixed 256-pixel '+('fusion8' if offset==0 else 'SR8')+' development tile.'
  part.append(table(title,cap,'l l c r rrrr r',r'Method & Params & Pool & $K$ & G4 & G8 & Ext4 & Ext8 & s/tile',rr))
 rr=[]
 for name,method,params,pool,k in [('Difference fusion','srtm_style','0','--',1),('Regression','regression','9.90M','G',1),('Prob. regression','regsim','9.90M','G+dev',16),('Diff-DEM','diffdem','28.22M','G',4),('Diff-DEM','diffdem','28.22M','G',16),('SR3-DDPM','sr3_ddpm','39.20M','M',4),('SR3-DDPM','sr3_ddpm','39.20M','M',16),('SoftParent-CFM','v231','39.20M','M',4),('SoftParent-CFM','v231','39.20M','M',16)]:
  key=method+'_K4' if k==4 else method
  vals=[metric(T,r,'junction60_VF' if r=='benchmark' else 'VF',key) for r in ('GEBCO','external','benchmark')]
  tk={'srtm_style':'difference_fusion','regsim':'prob_regression'}.get(method,method if method=='regression' else name+'_K'+str(k))
  rr.append([name,params,pool,str(k),*[fmt(x) for x in vals],fmt(tim['VF'].get(tk),3)])
 part.append(table('tab:vf_main','Native fine-only void filling (RMSE, m) with matched $K=4$ and $16$ comparisons; deterministic rows use one draw. Costs are separately timed on the same fixed VF tile; not matched FLOPs.', 'l l c r rrr r',r'Method & Params & Pool & $K$ & GEBCO & Ext. & New & s/tile',rr))
 ss='\n\n'.join(part)
 (M/'task_tables.tex').write_text(ss+'\n')
 # Replace the original all-task table. Preserve old evidence in supplementary files.
 old_src=re.sub(r'\\begin\{table\*\}\[!t\]\n\\caption\{Ensemble-mean RMSE.*?\\end\{table\*\}',r'\\input{task_tables.tex}',old_src,count=1,flags=re.S)
 assert r'\input{task_tables.tex}' in old_src
 old_src=old_src.replace(r'Table~\ref{tab:main} summarizes performance in the three native restoration regimes.',r'Tables~\ref{tab:main}, \ref{tab:sr_main}, and \ref{tab:vf_main} separate the three observation regimes and report their actual sampling budgets and timing.')
 # Replace external table by full equal-protocol data, retain rows for every support.
 rows=[]
 order=[('GEBCO / ETOPO5','GEBCO','real_product'),('Initial external / GEBCO','external','real_product')]+[(f'Authentic, {v}\\% missing','benchmark',f'miss{v}_real') for v in [20,40,60,80]]+ [('Band, authentic','benchmark','band40_real'),(r'Swath, $2\times$','benchmark','swath20_x2'),(r'Junction, $4\times$','benchmark','junction40_x4'),(r'Irregular, $8\times$','benchmark','irregular60_x8'),('Junction, VF','benchmark','junction60_VF')]
 for label,r,c in order:rows.append([label,*[fmt(metric(T,r,c,m)) for m in ('srtm_style','regression','regsim','sr3_ddpm','v231')]])
 t=table('tab:external','Authentic-product and five-cruise benchmark RMSE (m), equal-group/survey means. Both generative models and probabilistic regression use $K=16$; costs are in Tables~\\ref{tab:main}--\\ref{tab:vf_main}.','lrrrrr',r'Observation condition & Diff. fusion & Regression & Prob. reg. & SR3-DDPM & SoftParent-CFM',rows)
 (M/'fair_external_table.tex').write_text(t+'\n')
 old_src=re.sub(r'\\begin\{table\*\}\[!t\]\n\\caption\{Authentic-product and five-cruise.*?\\end\{table\*\}',r'\\input{fair_external_table.tex}',old_src,count=1,flags=re.S)
 assert r'\input{fair_external_table.tex}' in old_src
 # Avoid expanding existing claims about other methods to the new comparator.
 old_src=old_src.replace('SoftParent-CFM also achieves the lowest mean RMSE among the tested methods across all nine additional conditions.', 'SoftParent-CFM achieves lower mean RMSE than difference fusion and both regression controls across the nine additional conditions.')
 old_src=old_src.replace('The methods are not matched in FLOPs or original training budgets.','The historical task-specific baselines differ in FLOPs and training resources. The SR3-style conditional diffusion control is matched to the proposed model in backbone (39.2M), shared initialization, training data and 67,020 updates, condition channels, soft-parent architecture, normalization, and per-stage evaluation calls; the epsilon-prediction diffusion objective replaces velocity matching. This is a matched diffusion-family adaptation rather than an off-the-shelf SR3 reproduction.')
 old_src=old_src.replace('For the probabilistic control,','The diffusion control uses a 1,000-step cosine noise schedule and deterministic 32-step DDIM per refinement level. Its training parents follow the identical observation-only recipe, using four online DDIM steps in place of four flow steps. Each model receives the same masked inputs and has independent calibration. All methods overwrite known fine observations exactly.\n\nFor the probabilistic control,')
 # A matched diffusion result paragraph is based directly on aggregate metrics.
 g=T['GEBCO']['fusion8'];e=T['GEBCO']['real_product'];bb=T['benchmark']['miss40_real']
 txt='The matched diffusion comparison separates the generative objective from shared observation modeling. For GEBCO eightfold fusion, SR3-DDPM and SoftParent-CFM obtained '+fmt(g['sr3_ddpm']['rmse'])+' and '+fmt(g['v231']['rmse'])+' m RMSE, respectively; for authentic ETOPO5 they obtained '+fmt(e['sr3_ddpm']['rmse'])+' and '+fmt(e['v231']['rmse'])+' m. At 40\\% missing area on the additional benchmark the corresponding RMSE values were '+fmt(bb['sr3_ddpm']['rmse'])+' and '+fmt(bb['v231']['rmse'])+' m. Across the original 126 conditions SoftParent-CFM had lower RMSE/VS/ES in '+str(w['old']['rmse'])+'/'+str(w['old']['vs'])+'/'+str(w['old']['es'])+' conditions; the additional 108 condition counts were '+str(w['bench']['rmse'])+'/'+str(w['bench']['vs'])+'/'+str(w['bench']['es'])+'. These counts describe paired conditions, not independent regions. Full equal-draw uncertainty and proper-score tables are in the supplement.'
 old_src=old_src.replace(r'\subsection{Probabilistic Realism and Calibrated Uncertainty}',r'\subsection{Probabilistic Realism and Calibrated Uncertainty}'+'\n'+txt+'\n')
 (M/'main.tex').write_text(old_src)
 # Complete per-condition matched probabilistic table.
 supp=[]
 for region in ['GEBCO','external','benchmark']:
  rr=[]
  for c,v in T[region].items():
   a,b=v['sr3_ddpm'],v['v231'];rr.append([c.replace('_',r'\_'),*[fmt(a[k])+'/'+fmt(b[k]) for k in ('rmse','es','vs')],fmt(a['coverage']*100,1)+'/'+fmt(b['coverage']*100,1),fmt(a['width'],1)+'/'+fmt(b['width'],1),fmt(a['time_s'],3)])
  s=table('tab:sr3_'+region,'Matched diffusion / flow ('+region+'); RMSE, ES, VS; independent calibrated coverage (percent), width (m), and mean measured diffusion seconds per tile.','lrrrrrr','Condition & RMSE & ES & VS & Coverage & Width & DDPM s',rr,False).replace(r'\begin{table}[!t]',r'\begin{table}[H]')
  supp.append(s)
 (M/'sr3_supp_tables.tex').write_text('\n'.join(supp)+'\n')
 st=(M/'supplement.tex').read_text();st=st.replace(r'\end{document}',r'\clearpage'+'\n'+r'\section{Matched conditional diffusion comparison}'+'\n'+r'\input{sr3_supp_tables.tex}'+'\n'+r'\end{document}')
 (M/'supplement.tex').write_text(st)
 # Keep documentary evidence and manuscript compilation separate from training.
 (M/'FAIRNESS_RECEIPT.json').write_text(json.dumps(res,indent=2)+'\n')
def main():
 res=collect();save(P/'FAIRNESS_SUMMARY.json',res);compose(res)
 print(json.dumps({'counts':res['counts'],'paired_CFM_better':res['paired_CFM_better'],'timing':res['timing']['results']},indent=2))
if __name__=='__main__':main()
