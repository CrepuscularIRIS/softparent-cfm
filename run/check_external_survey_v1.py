"""Receipt for the post-lock cross-survey supplement; verify only saved files."""
import json
from pathlib import Path
import numpy as np,rasterio
from eval_external_survey_v1 import D,OUT,CONDS
from delivery_cases import ROOT as LOCKROOT
from data_module.manifest import sha256_file
from train_gebco_unet_flow import save
def main():
    lock=json.loads((LOCKROOT/'FINAL_LOCK.json').read_text());checks={}
    for p,h in lock['checkpoint_sha256'].items():checks['locked:'+p]=sha256_file(Path(p))==h
    cal=json.loads((LOCKROOT/'step4/calibration.json').read_text());checks['existing_calibration_lock']=cal['final_lock_sha256']==sha256_file(LOCKROOT/'FINAL_LOCK.json')
    for r in json.loads((D/'raw/sources.json').read_text()):checks['source:'+r['filename']]=sha256_file(D/'raw'/r['filename'])==r['sha256']
    rows=json.loads((D/'manifest.json').read_text())['cases']
    actual={r['id']:r for r in json.loads((D/'gebco_coarse/manifest.json').read_text())['cases'] if r['status']=='ok'}
    n=0;fields=0;exact=True;finite=True
    for r in rows:
        id=r['id'];p=D/'cases'/(id+'.tif');assert sha256_file(p)==r['reference_sha256']
        with rasterio.open(p) as ds:z=ds.read(1);assert z.shape==(128,128)
        for cond in CONDS+('real_coarse_band','real_coarse_real_mask'):
            if cond.startswith('real_coarse') and id not in actual:continue
            path=OUT/'cases'/id/(cond+'.npz')
            with np.load(path) as a:
                assert np.array_equal(a['reference'],z);m=a['mask'];n+=1
                for k in a.files:
                    v=a[k]
                    if v.ndim!=3:continue
                    finite &= bool(np.isfinite(v).all());exact &= bool(np.array_equal(v[:,m],np.broadcast_to(z[m],v[:,m].shape)));fields+=len(v)
            assert (OUT/'cases'/id/(cond+'.json')).is_file()
    co=json.loads((OUT/'complete.json').read_text())
    checks.update(expected_predictions=n==18*7+17*2,all_known_exact=exact,all_finite=finite,figures=co['comparison_figures']==n and co['profile_figures']==n,
                  actual_coarse_source=len(actual)==17,strict_native_windows=co['strict_native_cases']==16)
    for id,r in actual.items():
        assert sha256_file(D/'gebco_coarse'/(id+'_aligned.tif'))==r['aligned_sha256']
        if r['native_support_available']:assert sha256_file(D/'gebco_coarse'/(id+'_native.npz'))==r['native_sha256']
    res=dict(passed=all(checks.values()),checks=checks,conditions=n,verified_prediction_fields=fields)
    save(OUT/'RECEIPT.json',res);print(json.dumps(res,indent=2));assert res['passed']
if __name__=='__main__':main()
