"""Fixed-endpoint seed variability and matched deterministic baseline; never select models."""
from pathlib import Path
from collections import defaultdict
import csv,math,json
import numpy as np
from final_v231_prepare import sha
from train_gebco_unet_flow import save
from v231_seed_final_eval import ROOT,B,FROZEN,EXPECTED,COUNTS
ARMS=("seed2127","seed3127","seed4127")
def rd(p):return json.loads(p.read_text())
fields={'rmse':lambda m:m['mean']['rmse'],'first_rmse':lambda m:m['first']['rmse'],'normal':lambda m:m['mean']['normal_deg'],'hf_corr':lambda m:m['first']['hf_corr'],'hf_ratio':lambda m:m['first']['hf_ratio'],'ES':lambda m:m['probability']['energy_score_m'],'VS':lambda m:m['probability']['variogram_score'],'coverage':lambda m:m.get('cal_coverage'),'width':lambda m:m.get('cal_width')}
def aggregate(rows):
    gr=defaultdict(list)
    for r in rows:gr[r['group']].append(r['metrics'])
    out={}
    for key,func in fields.items():
        vv=[]
        for g in gr.values():
            vals=[x for m in g if (x:=func(m)) is not None]
            if vals:vv.append(float(np.mean(vals)))
        out[key]=float(np.mean(vv)) if vv else None
    return out
def collect(role,orig,arm):
    reg=arm=='matched_regression';o=ROOT/arm
    assert (o/'EVAL_COMPLETE.txt').exists()
    l=rd(o/'MODEL_LOCK.json');assert sha(Path(l['checkpoint']))==l['sha256']
    refs=sorted((B/role).glob('*.json'));files=sorted((o/role).glob('*.json'));assert len(refs)==len(files)==COUNTS[role] and [p.name for p in refs]==[p.name for p in files]
    rows=[]
    for p,q in zip(refs,files):
        r=rd(q);a=rd(p)
        assert r['model_sha256']==l['sha256'] and r['source_json_sha256']==sha(p) and r['source_npz_sha256']==sha(p.with_suffix('.npz'))
        assert r['known_exact'] and r['metrics']['known_exact'] and r['draws']==(1 if reg else 16)
        assert (r['id'],r['condition'],r['group'],r['seed'])==(a['id'],a['condition'],a['group'],a['seed'])
        assert (q.with_suffix('.npz')).exists()
        rows.append(r)
    if not reg:
        scope=role.split('_')[0]; cr=[rd(p) for p in (o/(scope+'_cal')).glob('*.json')]; assert len(cr)==COUNTS[scope+'_cal']
        cal=rd(o/(scope.upper()+'_CALIBRATION.json'));assert cal['model_sha256']==l['sha256']
        for c,v in cal['multipliers'].items():
            rr=[r for r in cr if r['condition']==c];assert len(rr)==9 and len({r['group'] for r in rr})==9
            assert v==max(r['metrics']['group_cal_score'] for r in rr)
    return rows
def cohorts(role,rows):
    rr=defaultdict(list)
    for r in rows:
        region='benchmark' if role=='bench_test' else 'GEBCO' if r['source']=='GEBCO2026' else 'external'
        rr[region,r['condition']].append(r)
    return rr
def main():
    assert sha(FROZEN)==EXPECTED
    agg=defaultdict(dict);complete=[a for a in ARMS if (ROOT/a/'EVAL_COMPLETE.txt').exists()]
    for role,file in [('old_test','OLD_TEST_SUMMARY.json'),('bench_test','BENCH_TEST_SUMMARY.json')]:
        old=rd(B/file)['rows'];assert len(old)==COUNTS[role]
        # Original summary contains independently calibrated metrics; immutable archive.
        for key,r in cohorts(role,[{**x,'metrics':x['metrics']['v231']} for x in old]).items():
            agg[key]['seed1127']=aggregate(r)
        for arm in complete:
            for key,r in cohorts(role,collect(role,old,arm)).items():agg[key][arm]=aggregate(r)
    summary=[]
    for (region,cond),arms in sorted(agg.items()):
        for metric in fields:
            seeds={k:v[metric] for k,v in arms.items() if k.startswith('seed') and v[metric] is not None}
            v=list(seeds.values());
            summary.append(dict(region=region,condition=cond,metric=metric,n=len(v),**seeds,mean=float(np.mean(v)) if v else None,sd=float(np.std(v,ddof=1)) if len(v)>1 else None))
    save(ROOT/'SEED_SUMMARY.json',dict(scope='equal spatial-group/survey average within condition; sample SD across continuation seeds; not independent full pretraining, not a new test selection',complete=complete,missing=[a for a in ARMS if a not in complete],metrics=summary))
    cols=['region','condition','metric','n','seed1127','seed2127','seed3127','seed4127','mean','sd']
    with (ROOT/'SEED_SUMMARY.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(summary)
    def fmt(x):return '—' if x is None else f'{x:.3f}'
    lines=['# Seed reproducibility','',f'Completed new arms: {complete}. Missing/failed: {[a for a in ARMS if a not in complete]}. Original frozen seed 1127 retained.', '', 'All seed results are fixed-endpoint continuation runs, not independent full pretraining. Report all completed arms, do not choose best. Matched regression was cancelled before training at user request. Equal group/cruise aggregation.','', '|Region|Condition|Metric|1127|2127|3127|4127|mean ± SD|','|---|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['metric'] not in ('rmse','VS','coverage','width'):continue
        lines.append('|'+ '|'.join([r['region'],r['condition'],r['metric']]+[fmt(r.get(f'seed{i}')) for i in (1127,2127,3127,4127)]+[fmt(r['mean'])+' ± '+fmt(r['sd'])])+'|')
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if len(complete)!=len(ARMS):raise SystemExit('Incomplete arms: report retained; inspect failure receipts')
if __name__=='__main__':main()
