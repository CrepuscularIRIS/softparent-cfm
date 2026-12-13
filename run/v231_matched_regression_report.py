"""Compare fixed seed1127 matched L2 prediction to original CFM first draw and mean/ensemble."""
from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np
from scipy.ndimage import binary_erosion
from final_v231_prepare import sha
from v231_seed_final_eval import ROOT,B,FROZEN,EXPECTED,COUNTS
from v231_seed_report import collect,cohorts
from train_gebco_unet_flow import save
O=ROOT/'matched_regression'
def rd(p):return json.loads(p.read_text())
def macro(rows,key):
    groups=defaultdict(list)
    for r in rows:
        v=r[key]
        if v is not None:
            assert np.isfinite(v)
            groups[r['group']].append(float(v))
    return float(np.mean([np.mean(v) for v in groups.values()])) if groups else None
def calc_slope(z,dx,dy,valid):
    gy,gx=np.gradient(z.astype(float),dy,dx,axis=(-2,-1))
    return np.degrees(np.arctan(np.hypot(gy,gx)))[...,valid]
def functional(p,z,m,q,dx,dy):
    valid=binary_erosion(q&~m,iterations=1)
    if not valid.any():return None
    w=calc_slope(z,dx,dy,valid);a=calc_slope(p,dx,dy,valid)
    return dict(steep_pct=np.mean(a>5,axis=-1)*100,truth_steep_pct=float(np.mean(w>5)*100),slope_mae=np.mean(np.abs(a-w),axis=-1))
def main():
    assert sha(FROZEN)==EXPECTED
    l=rd(O/'MODEL_LOCK.json');assert l['step']==67020
    cases=[]
    for role,name in [('old_test','OLD_TEST_SUMMARY.json'),('bench_test','BENCH_TEST_SUMMARY.json')]:
        src=rd(B/name)['rows'];old={(r['id'],r['condition']):r for r in src}
        rr=collect(role,src,'matched_regression');assert len(rr)==COUNTS[role]
        for r in rr:
            orig=old[r['id'],r['condition']];reg=r['metrics'];cfm=orig['metrics']['v231']
            row=dict(id=r['id'],group=r['group'],source=r['source'],condition=r['condition'],role=role)
            assert reg['draws']==1 and cfm['draws']==16
            for name in ('rmse','normal_deg','hf_corr','hf_ratio'):
                row[f'reg_{name}']=reg['mean'][name]
                row[f'cfm_mean_{name}']=cfm['mean'][name]
                row[f'cfm_first_{name}']=cfm['first'][name]
            for name in ('variogram_score','energy_score_m'):
                row[f'reg_{name}']=reg['probability'][name]
                row[f'cfm_ensemble_{name}']=cfm['probability'][name]
            filename=f"{r['id']}_{r['condition']}.npz"
            source=B/role/filename;pred=O/role/filename
            assert source.is_file() and pred.is_file()
            with np.load(source) as a,np.load(pred) as b:
                z=a['reference'];q=a['quality'].astype(bool);m=a['mask'].astype(bool);dx,dy=float(a['dx']),float(a['dy'])
                x=b['predictions'][0];v=a['v231']
                assert x.shape==z.shape and v.shape==(16,*z.shape) and np.array_equal(x[m],z[m]) and np.array_equal(v[:,m],np.broadcast_to(z[m],v[:,m].shape))
                regf=functional(x,z,m,q,dx,dy);cfmf=functional(v,z,m,q,dx,dy);meanf=functional(v.mean(0),z,m,q,dx,dy)
                for prefix,fun in [('reg',regf),('cfm_mean',meanf),('cfm_first',cfmf),('cfm_ensemble',cfmf)]:
                    if fun is None:
                        row[prefix+'_steep_area_abs_error_pp']=None;row[prefix+'_slope_mae_deg']=None
                    else:
                        fraction=fun['steep_pct'];err=fun['slope_mae']
                        if prefix=='cfm_first':fraction=fraction[0];err=err[0]
                        elif prefix=='cfm_ensemble':fraction=np.mean(fraction);err=np.mean(err)
                        row[prefix+'_steep_area_abs_error_pp']=float(abs(fraction-fun['truth_steep_pct']))
                        row[prefix+'_slope_mae_deg']=float(err)
            cases.append(row)
    assert len(cases)==234
    groups=defaultdict(list)
    for r in cases:groups[(('benchmark' if r['role']=='bench_test' else 'GEBCO' if r['source']=='GEBCO2026' else 'external'),r['condition'])].append(r)
    summary=[]
    for (region,c),rows in sorted(groups.items()):
        keys=[k for k in rows[0] if k.startswith(('reg_','cfm_'))]
        summary.append(dict(region=region,condition=c,n=len(rows),groups=len({r['group'] for r in rows}),**{k:macro(rows,k) for k in keys}))
    save(O/'MATCHED_REGRESSION_SUMMARY.json',dict(scope='same seed1127, same 234 archived test conditions; macro means by group/survey. CFM first sample, K16 ensemble mean and ensemble functionals separated; regression deterministic K1; proper scores interpret regression as degenerate point mass, not calibrated posterior',model_lock=l,rows=summary,case_rows=cases))
    for fn,rows in [('MATCHED_REGRESSION_SUMMARY.csv',summary),('MATCHED_REGRESSION_CASES.csv',cases)]:
        with (O/fn).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    lines=['# Matched deterministic residual regression (seed1127)','',
           'Fixed endpoint, same precursor/Pool M/39.2M and observation representation as the final CFM. Regression K1 vs original CFM K16 mean and first draw. No uncertainty interval attributed to deterministic output. Slope area is the absolute error in the fraction of valid eroded unknown cells exceeding 5 degrees, in percentage points; CFM ensemble estimate averages the per-draw fractions.','',
           '|Region|Condition|L2 RMSE|CFM mean RMSE|CFM first RMSE|L2 HF ratio|CFM mean HF ratio|CFM first HF ratio|L2 steep area error|CFM ensemble steep area error|L2 VS|CFM ensemble VS|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append('|'+ '|'.join([r['region'],r['condition']]+[fmt(r[k]) for k in ('reg_rmse','cfm_mean_rmse','cfm_first_rmse','reg_hf_ratio','cfm_mean_hf_ratio','cfm_first_hf_ratio','reg_steep_area_abs_error_pp','cfm_ensemble_steep_area_abs_error_pp','reg_variogram_score','cfm_ensemble_variogram_score')])+'|')
    (O/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
