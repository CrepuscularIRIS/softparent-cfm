"""Evaluate the fixed DDPM endpoint using the exact archived observation tensors.

All calibration/test conditions are replayed from the locked prior benchmark, without
changing that benchmark, selecting weights, or fitting on blind unknown elevations.
"""
import argparse,json,time,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import learning.reliable_correctable_flow as R
from sr3_ddpm_modes import install
from final_v231_eval import score,save_npz,load_all
from final_v231_prepare import sha
from train_gebco_unet_flow import save,dev_cases
from benchmark_eval import selected_draw,regression,regsim,rd,exact
from delivery_sota import diff_prediction,norm
from learning.gebco_unet_flow import prepare_inputs
O=Path('outputs/tgrs_fair_sr3_ddpm_v1');B=Path('outputs/tgrs_benchmark_p0_v1')
FROZEN=Path('outputs/tgrs_v231_global_scale/node075/ema.pt')
EXPECTED='91ae1aa9a570b7a189eda56b5cdb75bd7140151e408affb5e30d0d44c579ed74'
COUNTS={'old_cal':54,'bench_cal':81,'old_test':126,'bench_test':108}
CFM_STEP=R.soft_step
def locked_model():
    assert sha(FROZEN)==EXPECTED
    p=O/'train/node075/ema.pt';done=rd(O/'train/stop.json')
    assert done['step']==67020 and done['all_nodes_complete']
    ck=torch.load(p,map_location='cpu',weights_only=True);assert ck['step']==67020
    m=R.CorrectableScaleUNet(ck['widths']).cuda().to(memory_format=torch.channels_last).eval();m.load_state_dict(ck['model']);assert sum(v.numel() for v in m.parameters())==39202945
    return m,sha(p)
def receipt(model_hash):
    p=O/'MODEL_LOCK.json'
    data=dict(status='fixed endpoint; no test-based selection',checkpoint=str(O/'train/node075/ema.pt'),step=67020,sha256=model_hash,original_frozen_sha256=EXPECTED,phase='test after independent calibration only')
    if p.exists():assert rd(p)==data
    else:save(p,data)
def sample(model,z,m,c,ratio,sp,seed,present,uncertain,k=16,mode='ddpm'):
    # CFM and DDPM share the exact observation tensors, stages, seeds and batching.
    if mode=='ddpm':install()
    else:R.soft_step=CFM_STEP
    return selected_draw(model,z,m,c,ratio,sp,seed,present,uncertain,k)
def run(role,rank):
    assert role in COUNTS and 0<=rank<2
    mdl,digest=locked_model();receipt(digest);install()
    refs=sorted((B/role).glob('*.json'));assert len(refs)==COUNTS[role]
    out=O/role;out.mkdir(exist_ok=True,parents=True)
    is_test=role.endswith('_test')
    if is_test:
        scope=role.split('_')[0];cal=rd(O/(scope.upper()+'_CALIBRATION.json'));assert cal['model_sha256']==digest
    for path in refs[rank::2]:
        dest=out/path.name;npz=dest.with_suffix('.npz')
        r=rd(path)
        if dest.exists() and npz.exists():
            a=rd(dest);assert a['model_sha256']==digest and a['source_json_sha256']==sha(path);continue
        orig=path.with_suffix('.npz');cond=r['condition'];present=cond not in ('VF','junction60_VF');uncertain=cond=='real_product' or cond.endswith('_real')
        with np.load(orig) as a:
            z=a['reference'];q=a['quality'].astype(bool);m=a['mask'].astype(bool);co=a['coarse'];sp=(float(a['dx']),float(a['dy']))
            # Original receipt asserts these anchors are exact. Verify once more before copying.
            assert np.array_equal(a['v231'][:,m],np.broadcast_to(z[m],a['v231'][:,m].shape))
        ratio=float(r['ratio']);seed=int(r['seed'])
        draws,elapsed=sample(mdl,z,m,co,ratio,sp,seed,present,uncertain)
        assert draws.shape==(16,*z.shape) and np.isfinite(draws).all()
        mult=cal['multipliers'][cond] if is_test else None
        metrics=score(draws,z,q,m,sp,seed,mult)
        k4=score(draws[:4],z,q,m,sp,seed) if not present else None
        save_npz(npz,reference=z,quality=q,mask=m,coarse=co,dx=sp[0],dy=sp[1],sr3_ddpm=draws)
        save(dest,dict(id=r['id'],group=r['group'],source=r['source'],condition=cond,role=role,ratio=ratio,seed=seed,model_sha256=digest,source_json_sha256=sha(path),source_npz_sha256=sha(orig),known_exact=True,metrics=metrics,K4_VF=k4,timing_s=elapsed,draws=16,steps_per_stage=32))
        print('DONE',role,rank,r['id'],cond,'RMSE',round(metrics['mean']['rmse'],3),'sec',round(elapsed,3),flush=True)
    save(O/f'{role}_rank{rank}_complete.json',dict(status='complete',model_sha256=digest,rank=rank,role=role,n=len(refs[rank::2])))
def calibrate():
    lock=rd(O/'MODEL_LOCK.json')
    for scope in ('old','bench'):
        rows=[rd(p) for p in (O/(scope+'_cal')).glob('*.json')];assert len(rows)==COUNTS[scope+'_cal']
        cond=sorted({r['condition'] for r in rows});assert len(cond)==(6 if scope=='old' else 9)
        factors={}
        for c in cond:
            rr=[r for r in rows if r['condition']==c];assert len(rr)==9 and len({r['group'] for r in rr})==9 and all(r['known_exact'] and r['model_sha256']==lock['sha256'] for r in rr)
            factors[c]=max(x['metrics']['group_cal_score'] for x in rr)
        save(O/(scope.upper()+'_CALIBRATION.json'),dict(scope='same 9 independent GEBCO groups, separately fitted per method and condition; max group score; no test data, external transfer empirical',groups=9,rank=9,model_sha256=lock['sha256'],multipliers=factors))
def timing():
    mdl,digest=locked_model();models=load_all();a=next(dev_cases());z,m=a['z'],a['m'];sp=(a['row']['dx_m'],a['row']['dy_m']);seed=a['seed'];co=exact(z,8);srtm0=np.zeros_like(z);mm=np.zeros_like(m)
    def measure(fn):
        torch.cuda.synchronize();t=time.perf_counter();v=fn();torch.cuda.synchronize();return time.perf_counter()-t
    def det(kind,present,mask):
        if kind=='bicubic':return np.where(mask,z,co)
        if kind=='difference_fusion':
            _,b,_,_=prepare_inputs_t(mask,present);return b
        if kind=='regression':return regression(models['regression'],z,mask,co if present else srtm0,8 if present else 16,present)
        if kind=='prob_regression':return regsim(models['regression'],z,a['q'],mask,co if present else srtm0,8 if present else 16,present,False,seed,rd(B/'REGSIM_DEV_PRIOR.json'))
        if kind=='swinir':
            y=torch.as_tensor(z,device='cuda')[None,None];low=F.avg_pool2d(y,8);ce,sc=norm(low)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):pr=models['swin8']((low-ce)/sc)
            return np.where(mask,z,(pr.float()*sc+ce)[0,0].cpu().numpy())
        raise ValueError(kind)
    def prepare_inputs_t(mask,present):
        y=torch.as_tensor(z,device='cuda')[None,None];ma=torch.as_tensor(mask,device='cuda')[None,None];cc=torch.as_tensor(co if present else srtm0,device='cuda')[None,None];f,b,sc=prepare_inputs(cc,torch.where(ma,y,torch.nan),ma,torch.full_like(ma[:,:,:1,:1],present),8);return f,b.cpu().numpy(),sc,ma
    result={}
    # warm-up all methods separately, then one recorded synchronized call per setting.
    for kind,mask,present in [('fusion8',m,True),('SR8',mm,True),('VF',m,False)]:
        row={}
        for method,m_model in [('SoftParent-CFM',models['v231']),('SR3-DDPM',mdl)]:
            mode='ddpm' if method=='SR3-DDPM' else 'cfm'
            for k in (4,16) if not present else (16,):
                fun=lambda:sample(m_model,z,mask,co if present else srtm0,8. if present else 16.,sp,seed,present,False,k,mode)[0]
                fun();row[f'{method}_K{k}']=measure(fun)
        for method in ('bicubic','difference_fusion','regression','prob_regression','swinir'):
            if (not present and method in ('bicubic','swinir')) or (kind=='SR8' and method=='difference_fusion'):continue
            fun=lambda:det(method,present,mask);fun();row[method]=measure(fun)
        if not present:
            y=torch.as_tensor(z,device='cuda')[None,None];maskt=torch.as_tensor(mask,device='cuda')[None,None]
            for k in (4,16):
                f=lambda:diff_prediction(models['diffdem'],y,maskt,seed,k=k,steps=1000)
                f();row[f'Diff-DEM_K{k}']=measure(f)
        result[kind]=row
    save(O/'MATCHED_TIMING.json',dict(scope='same fixed original 256-pixel development tile, per-condition full wall time includes result to CPU, warm-up then synchronized one run on one GPU; equal K not equal FLOPs; independent comparison with archived timing receipt',model_sha256=digest,results=result))
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    p=argparse.ArgumentParser();p.add_argument('--role',required=True,choices=list(COUNTS)+['calibrate','timing']);p.add_argument('--rank',type=int,default=0);a=p.parse_args()
    if a.role=='calibrate':calibrate()
    elif a.role=='timing':timing()
    else:run(a.role,a.rank)
