"""Fixed endpoint replays only archived inputs; separate seed calibration; deterministic regression K=1."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from final_v231_eval import score,save_npz
from final_v231_prepare import sha
from train_gebco_unet_flow import save
from benchmark_eval import selected_draw,rd
from learning.reliable_correctable_flow import CorrectableScaleUNet
ROOT = Path('outputs/tgrs_seed_repro_v1')
B = Path('outputs/tgrs_benchmark_p0_v1')
FROZEN = Path('outputs/tgrs_v231_global_scale/node075/ema.pt')
EXPECTED = '91ae1aa9a570b7a189eda56b5cdb75bd7140151e408affb5e30d0d44c579ed74'
COUNTS = {'old_cal':54,'bench_cal':81,'old_test':126,'bench_test':108}
ARMS = ('seed2127','seed3127','seed4127','matched_regression')

def lock(arm):
    o=ROOT/arm
    assert sha(FROZEN)==EXPECTED
    p=o/'train/node075/ema.pt'
    done=rd(o/'train/stop.json')
    assert done['step']==67020 and done['all_nodes_complete']
    assert all((o/f'train/node{x:03d}/summary.json').exists() for x in (25,50,75))
    receipt=dict(status='fixed endpoint; no test selection',checkpoint=str(p),step=67020,sha256=sha(p),original_frozen_sha256=EXPECTED,arm=arm)
    dst=o/'MODEL_LOCK.json'
    if dst.exists():assert rd(dst)==receipt
    else:save(dst,receipt)
    return receipt

def run(arm,role,rank):
    o=ROOT/arm;reg=arm=='matched_regression'
    assert not reg or role.endswith('_test')
    lockinfo=lock(arm);digest=lockinfo['sha256']
    c=torch.load(lockinfo['checkpoint'],map_location='cpu',weights_only=True);assert c['step']==67020
    model=CorrectableScaleUNet(c['widths']).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(c['model']);assert sum(p.numel() for p in model.parameters())==39202945
    del c
    if reg:
        from matched_regression_modes import install
        install()
    refs=sorted((B/role).glob('*.json'));assert len(refs)==COUNTS[role]
    out=o/role;out.mkdir(exist_ok=True)
    test=role.endswith('_test');cal=None
    if test and not reg:
        cal=rd(o/(role.split('_')[0].upper()+'_CALIBRATION.json'));assert cal['model_sha256']==digest
    for path in refs[rank::2]:
        dst=out/path.name;npz=dst.with_suffix('.npz');orig=path.with_suffix('.npz')
        hj,hn=sha(path),sha(orig)
        if dst.exists() and npz.exists():
            a=rd(dst);assert a['model_sha256']==digest and a['source_json_sha256']==hj and a['source_npz_sha256']==hn;continue
        r=rd(path);cond=r['condition'];present=cond not in ('VF','junction60_VF');uncertain=cond=='real_product' or cond.endswith('_real')
        with np.load(orig) as a:
            z=a['reference'];q=a['quality'].astype(bool);m=a['mask'].astype(bool);co=a['coarse'];sp=(float(a['dx']),float(a['dy']))
            assert np.array_equal(a['v231'][:,m],np.broadcast_to(z[m],a['v231'][:,m].shape))
        k=1 if reg else 16
        v,elapsed=selected_draw(model,z,m,co,float(r['ratio']),sp,int(r['seed']),present,uncertain,k)
        assert v.shape==(k,*z.shape) and np.isfinite(v).all() and np.array_equal(v[:,m],np.broadcast_to(z[m],v[:,m].shape))
        metrics=score(v,z,q,m,sp,int(r['seed']),None if cal is None else cal['multipliers'][cond])
        save_npz(npz,predictions=v)
        save(dst,dict(id=r['id'],group=r['group'],source=r['source'],condition=cond,role=role,ratio=r['ratio'],seed=r['seed'],model_sha256=digest,source_json_sha256=hj,source_npz_sha256=hn,known_exact=True,metrics=metrics,draws=k,steps_per_stage=1 if reg else 32,timing_s=elapsed))
        print('DONE',arm,role,rank,r['id'],cond,metrics['mean']['rmse'],flush=True)
    save(o/f'{role}_rank{rank}_complete.json',dict(status='complete',n=len(refs[rank::2]),model_sha256=digest))
def calibrate(arm):
    o=ROOT/arm;l=lock(arm);assert arm!='matched_regression'
    for scope in ('old','bench'):
        rows=[rd(p) for p in (o/(scope+'_cal')).glob('*.json')];assert len(rows)==COUNTS[scope+'_cal']
        cond=sorted({r['condition'] for r in rows});assert len(cond)==(6 if scope=='old' else 9)
        factors={}
        for c in cond:
            rr=[r for r in rows if r['condition']==c];assert len(rr)==9 and len({r['group'] for r in rr})==9 and all(r['known_exact'] and r['model_sha256']==l['sha256'] for r in rr)
            factors[c]=max(r['metrics']['group_cal_score'] for r in rr)
        save(o/(scope.upper()+'_CALIBRATION.json'),dict(scope='same independent nine GEBCO groups; max per-condition group score; external transfer empirical',groups=9,rank=9,model_sha256=l['sha256'],multipliers=factors))
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=ARMS);p.add_argument('--role',required=True,choices=list(COUNTS)+['calibrate']);p.add_argument('--rank',type=int,default=0);a=p.parse_args()
    if a.role=='calibrate':calibrate(a.arm)
    else:run(a.arm,a.role,a.rank)
