"""Four frozen-development checkpoints; exact matched seeds and observation projection."""
import json,math
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
import torch.distributed as dist
from torch.nn.functional import avg_pool2d,interpolate
from learning.reliable_correctable_flow import correctable_sample
from train_gebco_unet_flow import save
from final_v231_eval import score
from eval_external_survey_v1 import record
from eval_scale_progressive_v2_stress import OLD,EXT,ETO,load_npz
BASE=Path('outputs/tgrs_v21b_reliable_scale/epoch100');BPREV=Path('outputs/tgrs_v21c_simple_audit/base')
def read(p):return json.loads(p.read_text())
def tensor(a):return torch.as_tensor(a,device='cuda')[None,None]
@torch.inference_mode()
def draws(model,z,m,c,sp,seed,ratio,uncertain):
    factor=2**int(math.floor(math.log2(ratio)));y=tensor(z);mask=tensor(m);fine=torch.where(mask,y,0.);co=tensor(c);spacing=torch.tensor([sp],device='cuda',dtype=torch.float32);arr=[]
    g=[torch.Generator(device='cuda').manual_seed(seed)]
    pred,_=correctable_sample(model,co,fine,mask,spacing,g,factor,actual_ratio=ratio,steps=1,coarse_uncertain=uncertain)
    v=pred[:,0].cpu().numpy();assert v.shape==(1,*z.shape) and np.isfinite(v).all() and np.array_equal(v[:,m],np.broadcast_to(z[m],v[:,m].shape));return v

def report(root):
    rows=[read(p) for p in root.glob('case_*.json')];assert len(rows)==96 and all(r['known_exact'] for r in rows)
    groups=defaultdict(list)
    for r in rows:groups[r['cohort']].append(r)
    assert sorted(map(len,groups.values()))==[7,7,8,8,22,22,22]
    summary={k:dict(n=len(v),rmse=float(np.mean([r['metrics']['mean']['rmse'] for r in v])),vs=float(np.mean([r['metrics']['probability']['variogram_score'] for r in v]))) for k,v in groups.items()}
    save(root/'summary.json',dict(metrics=summary,known_exact=True,draws=1,scope='deterministic regression, no raw interval'))
    print('NODE_SUMMARY',root,summary,flush=True)

@torch.inference_mode()
def run(model,cases,rank,root):
    root.mkdir(parents=True,exist_ok=True);model.eval()
    def write(tag,cohort,z,m,v,sp,score,group=None):
        dst=root/('case_'+tag+'.json');save(dst,dict(id=tag,cohort=cohort,group=group,metrics=score,known_exact=True));print('eval',root.name,rank,tag,round(score['mean']['rmse'],3),flush=True)
        if tag in ('fusion4_259fe1b1000e7f05','fusion8_259fe1b1000e7f05','NA180_a1_07_real_coarse_band','AT50-38_a1_02_real_coarse_band'):np.savez_compressed(root/(tag+'.npz'),reference=z,mask=m,draws=v,dx=sp[0],dy=sp[1])
    for case in cases[rank::2]:
        cid=case['row']['id'];z=case['z'];m=case['m'];sp=(case['row']['dx_m'],case['row']['dy_m']);seed=case['seed']
        for f in (4,8,20):
            cohort=f'fusion{f}' if f<20 else 'ETOPO20';tag=f'{cohort}_{cid}'
            if (root/('case_'+tag+'.json')).exists():continue
            if f<20:c=interpolate(avg_pool2d(tensor(z),f),size=z.shape,mode='bicubic',align_corners=False)[0,0].cpu().numpy()
            else:
                old=load_npz(ETO/(cid+'.npz'));assert np.array_equal(old['reference'],z) and np.array_equal(old['mask'],m);c=old['corrected_coarse']
            v=draws(model,z,m,c,sp,seed,float(f),f==20);write(tag,cohort,z,m,v,sp,score(v,z,case['q'],m,sp,seed),case['row']['group_id'])
    rows=read(EXT/'manifest.json')['cases'];meta={r['id']:r for r in read(EXT/'gebco_coarse/manifest.json')['cases'] if r['status']=='ok'};strict={r['id']:r['full_group_cell_disjoint'] for r in read(EXT/'group_cell_audit.json')['cases']};rows=[r for r in rows if r['id'] in meta and strict.get(r['id']) and r['aggregation']==1 and r['cruise'] in ('NA180','AT50-38')]
    assert len(rows)==15
    for r in rows[rank::2]:
        cid=r['id'];sp=(r['dx_m'],r['dy_m']);ratio=meta[cid]['actual_coarse_to_fine_ratio']
        for cond in ('real_coarse_band','real_coarse_real_mask'):
            tag=f'{cid}_{cond}'
            if (root/('case_'+tag+'.json')).exists():continue
            old=load_npz(OLD/cid/(cond+'.npz'));z=old['reference'];m=old['mask'];v=draws(model,z,m,old['corrected_coarse'],sp,r['seed'],ratio,True);write(tag,r['cruise']+'/'+cond,z,m,v,sp,score(v,z,np.ones_like(m,dtype=bool),m,sp,r['seed']))
    dist.barrier()
    if rank==0:report(root)
    dist.barrier()
