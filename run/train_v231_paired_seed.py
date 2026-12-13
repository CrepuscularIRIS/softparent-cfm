"""Re-run locked prior matched arms with only the continuation RNG seed changed."""
import argparse,importlib,os,json,hashlib
from pathlib import Path

ROOT=Path('outputs/tgrs_paired_seed_repro_v1')
ARMS=('direct','hard','no_floor','sr3_ddpm','no_spacing')
SEEDS=(2127,3127,4127)

def original(arm):
    if arm in ('direct','hard','no_floor'):
        return Path('outputs/tgrs_benchmark_p0_v1')/arm
    if arm=='sr3_ddpm':
        return Path('outputs/tgrs_fair_sr3_ddpm_v1/train')
    assert arm=='no_spacing'
    return Path('outputs/tgrs_paper_ablation_v1/A2_no_spacing_train')

def run(arm,seed):
    if arm in ('direct','hard','no_floor'):
        os.environ['P0_ARM']=arm
        t=importlib.import_module('train_paper_p0')
    elif arm=='sr3_ddpm':
        t=importlib.import_module('train_sr3_ddpm_matched')
    else:
        t=importlib.import_module('train_paper_a2_no_spacing')
    pristine=original(arm)
    assert t.OUT==pristine and t.SEED==1127 and t.STOP_STEP==67020
    baseline=json.loads((pristine/'protocol.json').read_text())
    assert baseline['seed']==1127 and baseline['global_batch']==112 and baseline['stop_step']==67020 and baseline['original_lr_schedule_total']==89360
    assert t.sha(t.LOCK)==baseline['data_lock_sha256'] and t.sha(t.INIT)==baseline['init_sha256']
    t.OUT=ROOT/arm/f'seed{seed}'/'train'
    t.SEED=seed
    # The original implementations are untouched. Guard the actual protocol emitted by each rank.
    old_save=t.save
    def checked_save(path,value):
        if path.name=='protocol.json':
            assert value=={**baseline,'seed':seed}, (arm, 'protocol drift', {k:(baseline.get(k),value.get(k)) for k in set(baseline)|set(value) if k!='seed' and baseline.get(k)!=value.get(k)})
        old_save(path,value)
    t.save=checked_save
    if (t.OUT/'protocol.json').exists():
        assert json.loads((t.OUT/'protocol.json').read_text())=={**baseline,'seed':seed}
    t.main(56)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',required=True,choices=ARMS);p.add_argument('--seed',type=int,required=True,choices=SEEDS);a=p.parse_args();run(a.arm,a.seed)
