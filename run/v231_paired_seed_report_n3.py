"""Pair training seeds across methods, preserve failures, and summarize group-equal metrics."""
from pathlib import Path
import json,csv
import numpy as np
from collections import defaultdict
from train_v231_paired_seed import ROOT,ARMS,SEEDS,original
from final_v231_prepare import sha
from v231_seed_report import aggregate,cohorts,B,FROZEN,EXPECTED,COUNTS
from train_gebco_unet_flow import save
M=Path('outputs/tgrs_seed_repro_v1')
S=(1127,2127,3127)
def rd(p):return json.loads(p.read_text())
def endpoint(arm,seed):
    if arm=='full':
        return FROZEN.parent if seed==1127 else M/f'seed{seed}'/'train/node075'
    return original(arm)/'node075' if seed==1127 else ROOT/arm/f'seed{seed}'/'train/node075'
def read_dev(arm,seed):
    p=endpoint(arm,seed); f=p/'summary.json'
    if not f.exists():return None
    train=p.parent
    if seed!=1127:
        stop=rd(train/'stop.json') if (train/'stop.json').exists() else None
        if not stop or stop['step']!=67020 or not stop['all_nodes_complete']:return None
    r=rd(f);rows=[rd(x) for x in p.glob('case_*.json')]
    assert len(rows)==96 and all(x['known_exact'] for x in rows) and r['known_exact']
    if arm!='full' and seed!=1127:
        assert rd(train/'protocol.json')=={**rd(original(arm)/'protocol.json'),'seed':seed}
    return r['metrics'],{x['id']:x['cohort'] for x in rows}
def record(rows,arm,cohort,measure,values,orig_vals,scope):
    pairs={s:(values[s],orig_vals[s]) for s in S if s in values and s in orig_vals and values[s] is not None and orig_vals[s] is not None}
    vals=[a for a,b in pairs.values()];ds=[a-b for a,b in pairs.values()];ref=[b for a,b in pairs.values()]
    def mean(x):return float(np.mean(x)) if x else None
    def sd(x):return float(np.std(x,ddof=1)) if len(x)>1 else None
    rows.append(dict(scope=scope,arm=arm,cohort=cohort,metric=measure,n=len(pairs),**{f'arm_{s}':pairs[s][0] for s in pairs},**{f'full_{s}':pairs[s][1] for s in pairs},**{f'delta_{s}':pairs[s][0]-pairs[s][1] for s in pairs},arm_mean=mean(vals),arm_sd=sd(vals),full_mean=mean(ref),full_sd=sd(ref),paired_delta_mean=mean(ds),paired_delta_sd=sd(ds)))
def read_test(role,seed,arm):
    if arm=='full' and seed==1127:
        fn={'old_test':'OLD_TEST_SUMMARY.json','bench_test':'BENCH_TEST_SUMMARY.json'}[role]
        return [{**r,'metrics':r['metrics']['v231']} for r in rd(B/fn)['rows']]
    path=(Path('outputs/tgrs_fair_sr3_ddpm_v1') if seed==1127 else ROOT/'sr3_ddpm'/f'seed{seed}') if arm=='sr3_ddpm' else M/f'seed{seed}'
    if not (path/'EVAL_COMPLETE.txt').exists():return None
    l=rd(path/'MODEL_LOCK.json');assert l['step']==67020 and sha(Path(l['checkpoint']))==l['sha256']
    rr=sorted((path/role).glob('*.json'));refs=sorted((B/role).glob('*.json'));assert len(rr)==len(refs)==COUNTS[role] and [x.name for x in rr]==[x.name for x in refs]
    scope=role.split('_')[0];cal=rd(path/(scope.upper()+'_CALIBRATION.json'));assert cal['model_sha256']==l['sha256']
    crows=[rd(p) for p in (path/(scope+'_cal')).glob('*.json')];assert len(crows)==COUNTS[scope+'_cal']
    for cond,v in cal['multipliers'].items():
        r=[x for x in crows if x['condition']==cond];assert len(r)==9 and len({x['group'] for x in r})==9 and all(x['known_exact'] and x['model_sha256']==l['sha256'] for x in r)
        assert v==max(x['metrics']['group_cal_score'] for x in r)
    ret=[]
    for a,b in zip(rr,refs):
        d=rd(a);r=rd(b)
        assert d['known_exact'] and d['metrics']['known_exact'] and d['model_sha256']==l['sha256']
        assert d['source_json_sha256']==sha(b) and d['source_npz_sha256']==sha(b.with_suffix('.npz'))
        assert (d['id'],d['condition'],d['group'],d['seed'])==(r['id'],r['condition'],r['group'],r['seed'])
        ret.append(d)
    return ret
def main():
    assert sha(FROZEN)==EXPECTED
    rows=[];missing=[];dev={}
    for arm in ('full',*ARMS):
        dev[arm]={s:read_dev(arm,s) for s in S}
        missing.extend((arm,s,'dev') for s,v in dev[arm].items() if v is None)
    full=dev['full'];assert full[1127]
    for arm in ARMS:
        for s in S:
            if dev[arm][s] is not None and full[s] is not None:assert dev[arm][s][1]==full[s][1]
        for c in sorted(full[1127][0]):
            for m in ('rmse','vs','coverage','hf_corr','hf_amplitude'):
                vals=lambda a:{s:v[0][c].get(m) for s,v in dev[a].items() if v is not None}
                record(rows,arm,c,m,vals(arm),vals('full'),'dev')
    for role in ('old_test','bench_test'):
        a={}
        for arm in ('full','sr3_ddpm'):
            a[arm]={}
            for seed in S:
                r=read_test(role,seed,arm)
                if r is None:missing.append((arm,seed,role));continue
                a[arm][seed]={key:aggregate(v) for key,v in cohorts(role,r).items()}
        for c in sorted(a['full'][1127]):
            for m in ('rmse','VS','ES','coverage','width','hf_corr','hf_ratio','normal'):
                vals=lambda arm:{s:v[c].get(m) for s,v in a[arm].items()}
                record(rows,'sr3_ddpm','/'.join(c),m,vals('sr3_ddpm'),vals('full'),role)
    save(ROOT/'PAIRED_SUMMARY.json',dict(scope='three continuation seeds including original; deltas arm minus full, paired by seed; equal group/survey means',missing=missing,rows=rows))
    cols=['scope','arm','cohort','metric','n']+[f'{prefix}_{s}' for prefix in ('arm','full','delta') for s in S]+['arm_mean','arm_sd','full_mean','full_sd','paired_delta_mean','paired_delta_sd']
    with (ROOT/'PAIRED_SUMMARY.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    fm=lambda x:'—' if x is None else f'{x:.3f}'
    lines=['# Paired-seed matched experiments','','All deltas are control minus SoftParent-CFM. Each seed is a continuation from the same precursor, not from-scratch independent training. No selection among seeds or endpoints. Seed 4127 was deferred by user scope decision before any control training for that seed; it is not a missing run. Missing/failed rows are explicitly listed.','',f'Missing: {missing}','', '|Scope|Arm|Condition|Metric|Pairs|Control mean ± SD|Full mean ± SD|Paired delta mean ± SD|','|---|---|---|---|---:|---:|---:|---:|']
    for r in rows:
        if r['metric'] not in ('rmse','VS','vs','coverage','width'):continue
        lines.append('|'+ '|'.join(str(r[k]) for k in ('scope','arm','cohort','metric','n'))+'|'+ '|'.join(fm(r[k])+' ± '+fm(r[k2]) for k,k2 in [('arm_mean','arm_sd'),('full_mean','full_sd'),('paired_delta_mean','paired_delta_sd')])+'|')
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if missing:raise SystemExit('Incomplete paired arms; report retained')
if __name__=='__main__':main()
