"""Final train-only admission per user-authorized v2.3.1 appended plan."""
import json,hashlib
from pathlib import Path
import numpy as np
from prepare_v23_fresh_gebco import exclusions
from audit_v23_global_tid import overlap,sha,rows
ROOT=Path('data/tgrs_v23_global_scale');OUT=ROOT/'v231_training';OUT.mkdir(exist_ok=True)
BANK=Path('data/gebco2026_reference_12k_v1');CTX=Path('data/tgrs_v21_outer_context');OLD=Path('data/tgrs_v2_training_surveys');NOAA=ROOT/'noaa_surveys';PAIR=Path('data/etopo5_gebco_pairs_v1');ROLE=Path('data/tgrs_v2_protocol/CANDIDATE_LOCK.json');INIT=Path('outputs/tgrs_v21b_reliable_scale/ema_100.pt')

def main():
    xs=[]; files={}; verify=lambda p: files.setdefault(str(p),sha(p))
    old=rows(BANK/'references.jsonl');assert len(old)==12480 and len({r['group_id'] for r in old})==119 and all(r['split']=='train' and r['index']==i for i,r in enumerate(old)); _,ex=exclusions();
    # Existing frozen train-side bank: use original original hash receipts, not held-out rasters.
    for p in (BANK/'elevation_m.npy',BANK/'quality_tid11.npy',BANK/'references.jsonl',CTX/'z2.npy',CTX/'q2.npy',PAIR/'train.npz',ROLE,INIT):verify(p)
    ctx=json.loads((CTX/'audit.json').read_text());assert {x:files[str(CTX/x)] for x in ctx['files']}==ctx['files']
    assert files[str(INIT)]=='7d94c79fe3eca638ff6d02e475d6759a84df474b4514a1e1388faccf70b5c8a9'
    z=np.load(BANK/'elevation_m.npy',mmap_mode='r');q=np.load(BANK/'quality_tid11.npy',mmap_mode='r');assert z.shape==q.shape==(12480,256,256)
    with np.load(PAIR/'train.npz') as p:assert np.array_equal(p['ids'],[r['id'] for r in old])
    g=[]
    for name in ('fresh_gebco','fresh_gebco_exact'):
        bank=ROOT/name; a=json.loads((bank/'audit.json').read_text());rr=rows(bank/'references.jsonl');assert len(rr)==a['count'] and all(r['split']=='train' and not any(overlap(r['bounds'],b) for b in ex) for r in rr)
        for n,h in a['array_sha256'].items():assert verify(bank/n)==h
        assert verify(bank/'references.jsonl')==a['reference_sha256'];g.extend([dict(**r,bank=name) for r in rr])
    assert len(g)==77 and len({r['group_id'] for r in g})==76 and not {r['group_id'] for r in g}&{r['group_id'] for r in old}
    bad={'PD19T501','PD20AL01','PD20RS01','PD20RS03'};sdata={};new_survey_ids=set();excluded=0
    ia=json.loads((NOAA/'independent_audit.json').read_text());assert ia['no_sealed_raster_opened'] and ia['old_survey_window_overlap_gt25_count']==0
    for n,h in ia['arrays_sha256'].items():assert verify(NOAA/n)==h
    assert verify(NOAA/'source_receipts.jsonl')==ia['source_receipts_sha256']
    for size in (128,256):
        suffix='' if size==256 else '128'; old_r=rows(OLD/f'references{suffix}.jsonl'); old_z=np.load(OLD/f'z{suffix}.npy',mmap_mode='r');old_sp=np.load(OLD/f'spacing{suffix}.npy',mmap_mode='r');assert len(old_z)==len(old_r)==len(old_sp)
        for p in (OLD/f'z{suffix}.npy',OLD/f'spacing{suffix}.npy',OLD/f'references{suffix}.jsonl'):verify(p)
        rr=rows(NOAA/f'references{size}_qa.jsonl');assert len(rr)==len(np.load(NOAA/f'z{size}.npy',mmap_mode='r'));verify(NOAA/f'references{size}_qa.jsonl')
        take=[]
        for r in rr:
            if r['survey'] in bad or r['visual_qc_flag']=='quarantine_obvious_block_or_grid_artifact':excluded+=1;assert r['survey'] in bad;continue
            assert not any(overlap(r['bounds'],b) for b in ex) and 25<=max(r['dx_m'],r['dy_m'])<=100
            take.append(r['index']);new_survey_ids.add(r['survey'])
        sdata[str(size)]={'old':len(old_r),'new':len(take),'take':take}
    assert len(new_survey_ids)==24 and excluded==69 and sum(x['new'] for x in sdata.values())==1654 and sum(x['old'] for x in sdata.values())==401
    receipt={'status':'TRAIN_AUTHORIZED_V231','scope':'explicit revised plan: train on frozen existing assets plus admitted new GEO and non-quarantined NOAA candidates; no sealed elevations','GEBCO_count':12557,'GEBCO_groups':195,'GEBCO_new':77,'highres_count':2055,'highres_surveys':26,'highres_new':1654,'highres_index':sdata,'excluded_surveys':sorted(bad),'excluded_samples':excluded,'known_limit':'per latest user plan includes 24 NOAA candidate surveys; some source vertical datum metadata or full per-window visual QA still incomplete; not assertion of full geodetic independence or artifact-free data','mix':[.6,.4],'D4':'4 rotations x reflection, transform all aligned fields and swap dx/dy on odd rotations','files_sha256':files,'new_geographic_manifest_sha256':verify(ROOT/'partial_references.jsonl')}
    path=OUT/'TRAIN_LOCK.json';payload=json.dumps(receipt,indent=2)+'\n'
    if path.exists():assert path.read_text()==payload
    else:path.write_text(payload)
    print({k:v for k,v in receipt.items() if k not in ('files_sha256','highres_index')},flush=True);print({k:{x:y for x,y in v.items() if x!='take'} for k,v in sdata.items()},flush=True)
if __name__=='__main__':main()
