"""Four frozen-development checkpoints; exact matched seeds and observation projection."""
import json,math
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
import torch.distributed as dist
from torch.nn.functional import avg_pool2d,interpolate
from learning.reliable_correctable_flow import correctable_sample
from train_gebco_unet_flow import save
from train_gebco_r1 import stats
from eval_external_survey_v1 import record
from eval_scale_progressive_v2_stress import OLD,EXT,ETO,load_npz
BASE=Path('outputs/tgrs_v21b_reliable_scale/epoch100');BPREV=Path('outputs/tgrs_v21c_simple_audit/base')
def read(p):return json.loads(p.read_text())
def tensor(a):return torch.as_tensor(a,device='cuda')[None,None]
@torch.inference_mode()
def draws(model,z,m,c,sp,seed,ratio,uncertain):
    factor=2**int(math.floor(math.log2(ratio)));y=tensor(z);mask=tensor(m);fine=torch.where(mask,y,0.);co=tensor(c);spacing=torch.tensor([sp],device='cuda',dtype=torch.float32);arr=[]
    for a,n in ((0,1),(1,4),(5,4),(9,4),(13,3)):
        ex=lambda t:t.expand(n,-1,-1,-1);g=[torch.Generator(device='cuda').manual_seed(seed+10000*i) for i in range(a,a+n)]
        pred,_=correctable_sample(model,ex(co),ex(fine),ex(mask),spacing.expand(n,-1),g,factor,actual_ratio=ratio,steps=32,coarse_uncertain=uncertain);arr.append(pred[:,0].cpu().numpy())
    v=np.concatenate(arr);assert np.isfinite(v).all() and np.array_equal(v[:,m],np.broadcast_to(z[m],v[:,m].shape));return v

def metrics(rows):
    a=lambda k,f:float(np.mean([r['metrics'][k][f] for r in rows]))
    if 'draw_average' in rows[0]['metrics']:
        return dict(n=len(rows),rmse=a('mean','rmse_m'),vs=a('probability','variogram_score'),coverage=a('probability','raw_picp90'),hf_corr=a('draw_average','detail_correlation'),hf_amplitude=a('draw_average','detail_std_ratio'))
    return dict(n=len(rows),rmse=a('mean','rmse_m'),vs=a('probability','variogram_score'),coverage=float(np.mean([r['metrics']['raw_picp90'] for r in rows])),hf_corr=a('first','hf_corr'),hf_amplitude=a('first','hf_ratio'))

def report(root):
    from report_scale_progressive_v2 import grid
    allrows=[read(p) for p in root.glob('case_*.json')];assert len(allrows)==96,(root,len(allrows));assert all(r['known_exact'] for r in allrows)
    groups=defaultdict(list)
    for r in allrows:groups[r['cohort']].append(r)
    assert sorted([len(v) for v in groups.values()])==[7,7,8,8,22,22,22],groups.keys()
    summary={k:metrics(v) for k,v in groups.items()}; b=read(BASE/'summary.json');old=read(Path('outputs/tgrs_v21c_simple_audit/summary.json'))['base'];base={f'fusion{f}':dict(rmse=b[f'fusion{f}']['mean']['rmse_m'],vs=b[f'fusion{f}']['probability']['variogram_score'],coverage=b[f'fusion{f}']['probability']['raw_picp90']) for f in (4,8)}
    base.update({k:dict(rmse=v['rmse']) for k,v in old['external'].items()});checks={k:summary[k]['rmse']<=v['rmse']+1e-10 for k,v in base.items() if k not in ('fusion4','fusion8')};checks.update(fusion8_rmse=summary['fusion8']['rmse']<=base['fusion8']['rmse']+1e-10,fusion8_vs=summary['fusion8']['vs']<=base['fusion8']['vs']+1e-10,fusion8_coverage=summary['fusion8']['coverage']>=base['fusion8']['coverage']-1e-10)
    save(root/'summary.json',dict(metrics=summary,baseline=base,quantitative_gates=checks,quantitative_pass=all(checks.values()),visual_gate='manual review required; do not automatically release sealed tests',known_exact=True))
    for tag,oldp,band in [('fusion4_259fe1b1000e7f05',BASE/'fusion4_259fe1b1000e7f05.npz',(80,176)),('fusion8_259fe1b1000e7f05',BASE/'fusion8_259fe1b1000e7f05.npz',(80,176)),('NA180_a1_07_real_coarse_band',BPREV/'stress/NA180_a1_07_real_coarse_band.npz',(40,88)),('AT50-38_a1_02_real_coarse_band',BPREV/'stress/AT50-38_a1_02_real_coarse_band.npz',(40,88))]:
        a=root/(tag+'.npz');assert a.exists() and oldp.exists(),(a,oldp)
        with np.load(a) as v,np.load(oldp) as o:
            assert np.array_equal(v['reference'],o['reference']) and np.array_equal(v['mask'],o['mask']);sp=(float(v['dx']),float(v['dy']));items=[('Reference',v['reference'],sp),('Frozen draw',o['draws'][0],sp),('Frozen mean16',o['draws'].mean(0),sp),('SR3-DDPM draw',v['draws'][0],sp),('SR3-DDPM mean16',v['draws'].mean(0),sp)];grid(items,root/(tag+'_comparison.png'),band=band)
    print('NODE_SUMMARY',root,summary,checks,flush=True)

@torch.inference_mode()
def run(model,cases,rank,root):
    root.mkdir(parents=True,exist_ok=True);model.eval()
    def write(tag,cohort,z,m,v,sp,score,group=None):
        dst=root/('case_'+tag+'.json');save(dst,dict(id=tag,cohort=cohort,group=group,metrics=score,known_exact=True));print('eval',root.name,rank,tag,round(score['mean']['rmse_m'],3),flush=True)
        if tag in ('fusion4_259fe1b1000e7f05','fusion8_259fe1b1000e7f05','NA180_a1_07_real_coarse_band','AT50-38_a1_02_real_coarse_band'):np.savez_compressed(root/(tag+'.npz'),reference=z,mask=m,draws=v,dx=sp[0],dy=sp[1])
    for case in cases[rank::2]:
        cid=case['row']['id'];z=case['z'];m=case['m'];sp=(case['row']['dx_m'],case['row']['dy_m']);seed=case['seed']
        for f in (4,8,20):
            cohort=f'fusion{f}' if f<20 else 'ETOPO20';tag=f'{cohort}_{cid}'
            if (root/('case_'+tag+'.json')).exists():continue
            if f<20:c=interpolate(avg_pool2d(tensor(z),f),size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy()
            else:
                old=load_npz(ETO/(cid+'.npz'));assert np.array_equal(old['reference'],z) and np.array_equal(old['mask'],m);c=old['corrected_coarse']
            v=draws(model,z,m,c,sp,seed,float(f),f==20);write(tag,cohort,z,m,v,sp,stats(case,v,m),case['row']['group_id'])
    rows=read(EXT/'manifest.json')['cases'];meta={r['id']:r for r in read(EXT/'gebco_coarse/manifest.json')['cases'] if r['status']=='ok'};strict={r['id']:r['full_group_cell_disjoint'] for r in read(EXT/'group_cell_audit.json')['cases']};rows=[r for r in rows if r['id'] in meta and strict.get(r['id']) and r['aggregation']==1 and r['cruise'] in ('NA180','AT50-38')]
    assert len(rows)==15
    for r in rows[rank::2]:
        cid=r['id'];sp=(r['dx_m'],r['dy_m']);ratio=meta[cid]['actual_coarse_to_fine_ratio']
        for cond in ('real_coarse_band','real_coarse_real_mask'):
            tag=f'{cid}_{cond}'
            if (root/('case_'+tag+'.json')).exists():continue
            old=load_npz(OLD/cid/(cond+'.npz'));z=old['reference'];m=old['mask'];v=draws(model,z,m,old['corrected_coarse'],sp,r['seed'],ratio,True);write(tag,r['cruise']+'/'+cond,z,m,v,sp,record(v,z,m,*sp,r['seed'],cond.endswith('band')))
    dist.barrier()
    if rank==0:report(root)
    dist.barrier()
