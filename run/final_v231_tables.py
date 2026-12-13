"""Build IEEE tables directly from final immutable prediction metrics."""
import json,math
from pathlib import Path
import numpy as np
from final_v231_figures import O,avg,read
M=O/'manuscript';labels={'bicubic':'Bicubic','srtm_style':'Difference fusion','regression':'Regression','swinir':'SwinIR','v1':'V1','v2':'Hard v2','v21b':'v2.1b','v231':'v2.3.1 (75\%)','diffdem':'Diff-DEM'};order=['bicubic','srtm_style','regression','swinir','diffdem','v1','v2','v21b','v231']
def num(v,n=2):return '--' if v is None else f'{v:.{n}f}'
def table(label,caption,head,rows,wide=True):
 t='table*' if wide else 'table';spec='l'+'r'*(len(head)-1);return '\\begin{'+t+'}[t]\n\\caption{'+caption+'}\\label{'+label+'}\n\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{'+spec+'}\\toprule\n'+' & '.join(head)+r'\\\midrule'+'\n'+'\n'.join(' & '.join(x)+r'\\' for x in rows)+'\n\\bottomrule\\end{tabular}\n\\end{'+t+'}\n'
def main():
 s=read(O/'SUMMARY.json');sr=[read(p) for p in (O/'SR_test').glob('*.json')];assert len(sr)==42;native={}
 for reg in ('GEBCO','external'):
  rr=[x for x in sr if (x['source']=='GEBCO2026')==(reg=='GEBCO')];native[reg]={c:avg([x for x in rr if x['condition']==c]) for c in ('SR4','SR8')};native[reg]['VF']=s[reg]['VF']
 (O/'SR_SUMMARY.json').write_text(json.dumps(native,indent=2)+'\n');out=[]
 rows=[]
 for k in order:
  if k not in s['GEBCO']['fusion4']:continue
  vals=[s[r][c][k]['rmse'] for r in ('GEBCO','external') for c in ('fusion4','fusion8')];rows.append([labels[k]+(' + mask' if k=='swinir' else '')]+[num(v) for v in vals])
 out.append(table('tab:primary','Controlled mixed fusion: mean RMSE (m). Fifteen GEBCO groups and three external cruise means. SwinIR receives coarse data and overwrites known fine pixels.',['Method','GEBCO $4\\times$','GEBCO $8\\times$','External $4\\times$','External $8\\times$'],rows))
 rows=[]
 for k in order:
  if k not in s['GEBCO']['fusion8']:continue
  v=s['GEBCO']['fusion8'][k];e=s['external']['fusion8'][k];rows.append([labels[k]]+[num(x,3) for x in (v['normal'],v['hf_corr'],v['hf_ratio'],v['vs'],e['normal'],e['hf_corr'],e['hf_ratio'],e['vs'])])
 out.append(table('tab:geom','Controlled $8\\times$ fusion: ensemble-mean normal angle (degrees); first-realization high-pass correlation and amplitude ratio; spatial variogram score (VS). Deterministic fields have one realization.',['Method','G. normal','G. corr.','G. amp.','G. VS','Ext. normal','Ext. corr.','Ext. amp.','Ext. VS'],rows))
 rows=[]
 for k in order:
  vals=[]
  for r in ('GEBCO','external'):
   for c in ('SR4','SR8','VF'):
    a=native[r][c].get(k);vals.append(num(a['rmse']) if a else '--')
  rows.append([labels[k]]+vals)
 out.append(table('tab:native','Native pure SR and VF ensemble-mean RMSE (m). ``--'' denotes unsupported or not applicable information conditions.',['Method','G. SR4','G. SR8','G. VF','Ext. SR4','Ext. SR8','Ext. VF'],rows))
 rows=[]
 for k in order:
  if k not in s['GEBCO']['real_product']:continue
  vals=[s[r]['real_product'][k]['rmse'] for r in ('GEBCO','external','PD19TT02','PD20JT01','PD18PR03')];rows.append([labels[k]]+[num(v) for v in vals])
 out.append(table('tab:actual','Authentic coarse-product fusion (controlled missing band): RMSE (m). GEBCO reference uses ETOPO5; external surveys use registered GEBCO. External average weights the three surveys equally. All methods receive common observed-support constant mismatch correction.',['Method','GEBCO / ETOPO','External mean','Tonga','Japan','Mona'],rows))
 rows=[]
 for reg in ('GEBCO','external'):
  for c in ('fusion4','fusion8','VF','real_product'):
   a=s[reg][c]['v231'];rows.append([reg+' '+{'fusion4':'Fusion 4x','fusion8':'Fusion 8x','VF':'VF','real_product':'real product'}[c],num(100*a['raw_coverage'],1),num(100*a['cal_coverage'],1),num(a['raw_width'],1),num(a['cal_width'],1)])
 out.append(table('tab:uq','Selected model uncertainty: raw and calibrated mean pixel coverage (percent) and interval width (m). Calibration was fitted only on new GEBCO groups; external coverage is transfer.',['Condition','Raw cov.','Cal. cov.','Raw width','Cal. width'],rows))
 (M/'results_tables.tex').write_text('\n'.join(out));(M/'results_macros.tex').write_text('\\newcommand{\\Ntest}{15}\n\\newcommand{\\FinalFour}{'+num(s['GEBCO']['fusion4']['v231']['rmse'])+'}\n\\newcommand{\\FinalEight}{'+num(s['GEBCO']['fusion8']['v231']['rmse'])+'}\n');print('tables generated',len(out))
if __name__=='__main__':main()
