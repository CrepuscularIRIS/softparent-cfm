"""Three fixed paired continuation seeds; retain original seed1127 report unchanged."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from v231_seed_final_eval import ROOT,B,FROZEN,EXPECTED,COUNTS
from v231_seed_report import collect,rd
from v231_matched_regression_report import functional,macro
from final_v231_prepare import sha
from train_gebco_unet_flow import save

O=ROOT/'matched_regression'
SEEDS=(1127,2127,3127)
ROLES={'old_test':'OLD_TEST_SUMMARY.json','bench_test':'BENCH_TEST_SUMMARY.json'}

def verify_reg(seed):
    p=O if seed==1127 else O/f'seed{seed}'
    original=rd(O/'train/protocol.json')
    assert rd(p/'train/protocol.json')=={**original,'seed':seed}
    assert rd(p/'train/budget.json')==rd(O/'train/budget.json')
    done=rd(p/'train/stop.json')
    assert done['step']==67020 and done['all_nodes_complete']
    assert done['counts']=={'g':40212,'h128':21446,'h256':5362}
    for node in (25,50,75):
        s=rd(p/f'train/node{node:03d}/summary.json')
        assert s['known_exact'] and s['draws']==1 and sum(x['n'] for x in s['metrics'].values())==96
    l=rd(p/'MODEL_LOCK.json')
    assert l['step']==67020 and sha(Path(l['checkpoint']))==l['sha256'] and l['original_frozen_sha256']==EXPECTED
    for role in ROLES:
        for rank in (0,1):
            x=rd(p/f'{role}_rank{rank}_complete.json')
            assert x=={'status':'complete','n':COUNTS[role]//2,'model_sha256':l['sha256']}
    return p,l

def cases_for(seed):
    p,l=verify_reg(seed)
    cases=[]
    for role,fn in ROLES.items():
        original=rd(B/fn)['rows']
        assert len(original)==COUNTS[role]
        cfmp=ROOT/f'seed{seed}'
        cfm={(r['id'],r['condition']):r['metrics'] for r in collect(role,original,f'seed{seed}')} if seed!=1127 else {(r['id'],r['condition']):r['metrics']['v231'] for r in original}
        refs=sorted((B/role).glob('*.json'));files=sorted((p/role).glob('*.json'))
        assert len(refs)==len(files)==COUNTS[role] and [x.name for x in refs]==[x.name for x in files]
        for ref,f in zip(refs,files):
            a=rd(ref);r=rd(f);key=(r['id'],r['condition'])
            assert r['model_sha256']==l['sha256'] and r['source_json_sha256']==sha(ref) and r['source_npz_sha256']==sha(ref.with_suffix('.npz'))
            assert r['known_exact'] and r['metrics']['known_exact'] and r['draws']==1
            assert (r['id'],r['condition'],r['group'],r['seed'])==(a['id'],a['condition'],a['group'],a['seed'])
            reg=r['metrics'];flow=cfm[key];assert reg['draws']==1 and flow['draws']==16
            row=dict(seed=seed,id=r['id'],group=r['group'],source=r['source'],condition=r['condition'],role=role)
            for name in ('rmse','normal_deg','hf_corr','hf_ratio'):
                row[f'reg_{name}']=reg['mean'][name]
                row[f'cfm_mean_{name}']=flow['mean'][name]
                row[f'cfm_first_{name}']=flow['first'][name]
            for name in ('variogram_score','energy_score_m'):
                row[f'reg_{name}']=reg['probability'][name]
                row[f'cfm_ensemble_{name}']=flow['probability'][name]
            with np.load(ref.with_suffix('.npz')) as src,np.load(f.with_suffix('.npz')) as rp:
                z=src['reference'];q=src['quality'].astype(bool);m=src['mask'].astype(bool);dx,dy=float(src['dx']),float(src['dy'])
                x=rp['predictions'][0]
                if seed==1127:v=src['v231']
                else:
                    with np.load(cfmp/role/f.with_suffix('.npz').name) as cp:v=cp['predictions']
                assert x.shape==z.shape and v.shape==(16,*z.shape)
                assert np.isfinite(x).all() and np.isfinite(v).all()
                assert np.array_equal(x[m],z[m]) and np.array_equal(v[:,m],np.broadcast_to(z[m],v[:,m].shape))
                regf=functional(x,z,m,q,dx,dy);cfmf=functional(v,z,m,q,dx,dy);meanf=functional(v.mean(0),z,m,q,dx,dy)
                for prefix,fun in [('reg',regf),('cfm_mean',meanf),('cfm_first',cfmf),('cfm_ensemble',cfmf)]:
                    if fun is None:
                        row[prefix+'_steep_area_abs_error_pp']=None;row[prefix+'_slope_mae_deg']=None
                    else:
                        frac=fun['steep_pct'];err=fun['slope_mae']
                        if prefix=='cfm_first':frac=frac[0];err=err[0]
                        elif prefix=='cfm_ensemble':frac=np.mean(frac);err=np.mean(err)
                        row[prefix+'_steep_area_abs_error_pp']=float(abs(frac-fun['truth_steep_pct']))
                        row[prefix+'_slope_mae_deg']=float(err)
            cases.append(row)
    assert len(cases)==234
    return cases

# Explicit comparison axes; high-pass amplitude closeness is represented as an absolute deviation from 1.
PAIRS=[('rmse','reg_rmse','cfm_mean_rmse'),('first_rmse','reg_rmse','cfm_first_rmse'),
       ('normal_mean','reg_normal_deg','cfm_mean_normal_deg'),('normal_first','reg_normal_deg','cfm_first_normal_deg'),
       ('hf_corr_mean','reg_hf_corr','cfm_mean_hf_corr'),('hf_corr_first','reg_hf_corr','cfm_first_hf_corr'),
       ('hf_ratio_mean','reg_hf_ratio','cfm_mean_hf_ratio'),('hf_ratio_first','reg_hf_ratio','cfm_first_hf_ratio'),
       ('hf_ratio_first_abs_dev','reg_hf_dev','cfm_first_hf_dev'),
       ('steep_area_mean','reg_steep_area_abs_error_pp','cfm_mean_steep_area_abs_error_pp'),
       ('steep_area_first','reg_steep_area_abs_error_pp','cfm_first_steep_area_abs_error_pp'),
       ('steep_area_ensemble','reg_steep_area_abs_error_pp','cfm_ensemble_steep_area_abs_error_pp'),
       ('slope_mae_mean','reg_slope_mae_deg','cfm_mean_slope_mae_deg'),('slope_mae_ensemble','reg_slope_mae_deg','cfm_ensemble_slope_mae_deg'),
       ('VS','reg_variogram_score','cfm_ensemble_variogram_score'),('ES','reg_energy_score_m','cfm_ensemble_energy_score_m')]
def main():
    assert sha(FROZEN)==EXPECTED
    cases=[];missing=[];complete=[]
    for seed in SEEDS:
        p=O if seed==1127 else O/f'seed{seed}'
        if not (p/'EVAL_COMPLETE.txt').exists():
            missing.append(seed);continue
        cases.extend(cases_for(seed));complete.append(seed)
    assert complete and 1127 in complete
    for r in cases:
        r['reg_hf_dev']=abs(r['reg_hf_ratio']-1);r['cfm_first_hf_dev']=abs(r['cfm_first_hf_ratio']-1)
    grouped=defaultdict(list)
    for r in cases:
        region='benchmark' if r['role']=='bench_test' else 'GEBCO' if r['source']=='GEBCO2026' else 'external'
        grouped[region,r['condition'],r['seed']].append(r)
        grouped['all','234 conditions (equal condition weight)',r['seed']].append(r)
    rows=[]
    for region,cond in sorted({(a,b) for a,b,_ in grouped}):
        for metric,k1,k2 in PAIRS:
            pairs={}
            for seed in complete:
                g=grouped[region,cond,seed]
                h=[r for r in g if r[k1] is not None and r[k2] is not None]
                if not h:continue
                if region=='all':
                    v1=float(np.mean([r[k1] for r in h]));v2=float(np.mean([r[k2] for r in h]))
                else:v1=macro(h,k1);v2=macro(h,k2)
                assert np.isfinite([v1,v2]).all()
                pairs[seed]=(v1,v2)
            vs=list(pairs.values())
            if not vs:continue
            reg,cfm=np.array(vs).T;delta=reg-cfm
            row=dict(region=region,condition=cond,metric=metric,n=len(vs))
            for s in SEEDS:
                a,b=pairs.get(s,(None,None))
                row.update({f'reg_{s}':a,f'cfm_{s}':b,f'delta_{s}':a-b if a is not None else None})
            for label,x in [('reg',reg),('cfm',cfm),('delta',delta)]:
                row[label+'_mean']=float(x.mean());row[label+'_sd']=float(x.std(ddof=1)) if len(x)>1 else None
            rows.append(row)
    for file,rr in [('N3_CASES.csv',cases),('N3_SUMMARY.csv',rows)]:
        with (O/file).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    scope='Fixed matched continuation seeds 1127/2127/3127; shared precursor, not independent from scratch. Same archived 234 conditions. Cohorts equal spatial group/cruise macro; all equal condition weight. Delta regression minus corresponding CFM. Deterministic K1 point mass, not calibrated uncertainty.'
    save(O/'N3_SUMMARY.json',dict(scope=scope,complete=complete,missing=missing,rows=rows,case_rows=cases))
    fmt=lambda x:'—' if x is None else f'{x:.3f}'
    lines=['# Matched regression vs SoftParent-CFM: three paired seeds','',scope,'',f'Completed: {complete}; missing/failed: {missing}.','',
          '|Region|Condition|Metric|N|Regression mean ± SD|CFM mean ± SD|Paired delta mean ± SD|','|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append('|'+ '|'.join(str(r[k]) for k in ('region','condition','metric','n'))+'|'+ '|'.join(fmt(r[k+'_mean'])+' ± '+fmt(r[k+'_sd']) for k in ('reg','cfm','delta'))+'|')
    (O/'N3_REPORT.md').write_text('\n'.join(lines)+'\n')
    if missing:raise SystemExit('Incomplete paired regression arms; partial report retained.')
if __name__=='__main__':main()
