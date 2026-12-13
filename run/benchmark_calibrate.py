"""Independently calibrate each fixed condition on the 9 held GEBCO groups."""
import json,math
from pathlib import Path
from train_gebco_unet_flow import save
from benchmark_eval import O,rd
for scope in ('old','bench'):
 root=O/(scope+'_cal');rows=[rd(p) for p in sorted(root.glob('*.json'))];cond=sorted({r['condition'] for r in rows});assert len(cond)==(6 if scope=='old' else 9)
 out={}
 for c in cond:
  r=[x for x in rows if x['condition']==c];assert len(r)==9 and len({x['group'] for x in r})==9
  out[c]={k:max(x['metrics'][k]['group_cal_score'] for x in r) for k in ('v231','regsim')}
 save(O/(scope.upper()+'_CALIBRATION.json'),dict(scope='nine independently held GEBCO spatial groups; fixed analogous mask/condition per arm; max group nonconformity at 90% level, no test data used; external transfer empirical only',groups=9,rank=9,multipliers=out))
