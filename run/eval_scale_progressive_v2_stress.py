"""Development stress for previously opened products; never final test evidence.
Compare old frozen predictions using exactly the same existing observed coarse field.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from learning.scale_progressive_flow import ScaleTerrainUNet,progressive_sample,progressive_from_coarse,area_operator
from train_gebco_unet_flow import dev_cases,save
from train_gebco_r1 import stats
from eval_external_survey_v1 import record

OUT=Path('outputs/tgrs_v2_scale_progressive_pilot');D=OUT/'stress';OLD=Path('outputs/tgrs_external_survey_v1/cases');EXT=Path('data/external_survey_v1');ETO=Path('outputs/tgrs_delivery_v1/step2/etopo5')

def tensor(a):return torch.as_tensor(a,device='cuda')[None,None]
def load_npz(path):
    with np.load(path) as a:return {k:a[k] for k in a.files}

@torch.inference_mode()
def draws(model,z,m,spacing,seed,factor,parent,steps=32,trust=False):
    y=tensor(z);mask=tensor(m);fine=torch.where(mask,y,0.);sp=torch.tensor([spacing],device='cuda',dtype=torch.float32)
    a=[];conflicts=[];native_errors=[]
    for k,n in ((0,1),(1,4),(5,4),(9,4),(13,3)):
        gen=[torch.Generator(device='cuda').manual_seed(seed+10000*i) for i in range(k,k+n)]
        ex=lambda x:x.expand(n,-1,-1,-1)
        if trust:
            pp,audit=progressive_from_coarse(model,ex(parent),ex(fine),ex(mask),sp.expand(n,-1),gen,steps,trust_area_means=True)
            cc=audit['conflicts'];native_errors.append(float(audit['native_coarse_residual'].abs().max()))
        else:
            pp,cc=progressive_sample(model,ex(parent),ex(fine),ex(mask),sp.expand(n,-1),gen,factor,steps)
        a.append(pp[:,0].cpu().numpy());conflicts.extend(float(v.abs().max()) for v in cc)
    a=np.concatenate(a);assert np.isfinite(a).all() and np.array_equal(a[:,m],np.broadcast_to(z[m],a[:,m].shape))
    return a,dict(parent_conflict_max_m=max(conflicts),native_coarse_max_m=max(native_errors) if native_errors else None,virtual_root_factor=factor)

def root_for_aligned(c,ratio):
    s=2**int(math.floor(math.log2(ratio)));assert c.shape[0]%s==c.shape[1]%s==0
    return F.avg_pool2d(tensor(c),s),s

@torch.inference_mode()
def run(rank):
    torch.set_num_threads(2);D.mkdir(exist_ok=True,parents=True)
    ck=torch.load(OUT/'ema_020.pt',map_location='cpu',weights_only=True);model=ScaleTerrainUNet(ck['widths']).cuda().to(memory_format=torch.channels_last).eval();model.load_state_dict(ck['model'])
    for case in list(dev_cases())[rank::2]:
        cid=case['row']['id'];z=case['z'];m=case['m'];sp=(case['row']['dx_m'],case['row']['dy_m']);seed=case['seed']
        for mode in ('etopo20','area20'):
            out=D/f'{mode}_{cid}.json'
            if out.exists():continue
            if mode=='etopo20':
                old=load_npz(ETO/(cid+'.npz'));assert np.array_equal(old['reference'],z) and np.array_equal(old['mask'],m)
                p,s=root_for_aligned(old['corrected_coarse'],20.);pred,audit=draws(model,z,m,sp,seed,s,p)
                metrics={'v2':stats(case,pred,m),'v1':stats(case,old['corrected_cfm'],m),'base':stats(case,old['corrected_base'],m)}
                scope='real ETOPO5 point grid, already viewed dev. root is virtual average of aligned corrected field, not native exact conservation.'
            else:
                # An independent operator check with equal extent 13x13 area means (256/13≈19.69), not an actual product.
                p=area_operator(tensor(z).double(),(13,13)).float();pred,audit=draws(model,z,m,sp,seed,16,p,trust=True)
                metrics={'v2':stats(case,pred,m)};scope='controlled non-dyadic trusted area observation, no native point-grid assertion'
            save(out,dict(scope=scope,id=cid,group=case['row']['group_id'],audit=audit,metrics=metrics));print(mode,cid,round(metrics['v2']['mean']['rmse_m'],3),flush=True)
            if cid=='259fe1b1000e7f05':np.savez_compressed(D/f'{mode}_{cid}.npz',reference=z,mask=m,draws=pred,dx=sp[0],dy=sp[1],**({'v1':old['corrected_cfm'],'base':old['corrected_base']} if mode=='etopo20' else {}))
    cases=json.loads((EXT/'manifest.json').read_text())['cases'];meta={r['id']:r for r in json.loads((EXT/'gebco_coarse/manifest.json').read_text())['cases'] if r['status']=='ok'}
    strict={r['id']:r['full_group_cell_disjoint'] for r in json.loads((EXT/'group_cell_audit.json').read_text())['cases']}
    cases=[r for r in cases if r['id'] in meta and strict.get(r['id']) and r['aggregation']==1 and r['cruise'] in ('NA180','AT50-38')]
    for r in cases[rank::2]:
        cid=r['id'];sp=(r['dx_m'],r['dy_m']);ratio=meta[cid]['actual_coarse_to_fine_ratio'];seed=r['seed']
        for cond in ('real_coarse_band','real_coarse_real_mask','fusion4','fusion8'):
            out=D/f'{cid}_{cond}.json'
            if out.exists():continue
            old=load_npz(OLD/cid/(cond+'.npz'));z=old['reference'];m=old['mask']
            if cond.startswith('real'):
                p,s=root_for_aligned(old['corrected_coarse'],ratio);scope='previously opened independent survey: real corrected coarse; virtual parent from aligned field, not native physical constraint';base=old['corrected_base']
            else:
                s=int(cond[-1]);p=F.avg_pool2d(tensor(z),s);scope='previously opened independent survey, same-reference controlled downsample';base=old['base']
            pred,audit=draws(model,z,m,sp,seed,s,p);met={k:record(v,z,m,*sp,seed,cond.endswith('band') or cond.startswith('fusion')) for k,v in [('v2',pred),('v1',old['cfm']),('base',base)]}
            save(out,dict(scope=scope,id=cid,cruise=r['cruise'],condition=cond,actual_ratio=ratio,audit=audit,metrics=met));print(cid,cond,round(met['v2']['mean']['rmse_m'],3),flush=True)
            if cid in ('NA180_a1_07','AT50-38_a1_02'):
                np.savez_compressed(D/f'{cid}_{cond}.npz',reference=z,mask=m,draws=pred,v1=old['cfm'],base=base,dx=sp[0],dy=sp[1])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rank',type=int,choices=[0,1],required=True);run(p.parse_args().rank)
