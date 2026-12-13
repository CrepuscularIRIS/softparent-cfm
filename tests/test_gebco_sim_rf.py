import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"run"))
from eval_gebco_sim_rf import construct, estimate, pool_np, variance_decomposition


@pytest.mark.parametrize("factor",[4,8])
def test_observed_support_returns_same_result_for_zero_and_unobservable_bias(factor):
    z=np.full((256,256),-3500.,np.float32)
    m=np.ones_like(z,dtype=bool);m[:,80:176]=False
    clean=pool_np(z,factor).astype(np.float32)
    for condition in ("zero","unidentifiable"):
        y,_,_=construct(clean,factor,463.,463.,61127,condition)
        mu,V,draws,audit=estimate(y,np.where(m,z,np.nan),m,factor,463.,463.,61127)
        assert audit["mode"]=="no_detectable_innovation"
        assert not mu.any() and not V.any() and not draws.any()


@pytest.mark.parametrize("factor",[4,8])
def test_affine_estimator_uses_only_observed_footprints(factor):
    z=np.full((256,256),-3500.,np.float32)
    m=np.ones_like(z,dtype=bool);m[:,80:176]=False
    y,truth,_=construct(pool_np(z,factor).astype(np.float32),factor,463.,463.,61127,"smooth")
    a=estimate(y,np.where(m,z,np.nan),m,factor,463.,463.,61127)
    b=estimate(y,np.where(m,z,123456.),m,factor,463.,463.,61127)
    assert a[3]["mode"]=="affine"
    np.testing.assert_allclose(a[0],truth,atol=10)
    for i in range(3):np.testing.assert_array_equal(a[i],b[i])
    assert np.linalg.eigvalsh(a[1]).min()>=0
    assert a[3]["verification"]["affine"]<a[3]["verification"]["constant"]


def test_variance_removes_finite_conditional_mean_variance():
    # Exact constant conditional samples with four distinct means: no within variance.
    vals=np.repeat(np.array([-2.,-1.,1.,2.]),4)
    samples=np.broadcast_to(vals[:,None,None],(16,256,256))
    case={"q":np.ones((256,256),bool),"m":np.zeros((256,256),bool)}
    r,within,between=variance_decomposition(samples,case)
    assert r["conditional_variance_m2"]==0
    np.testing.assert_allclose(r["mismatch_variance_mc_corrected_m2"],np.var(vals[::4],ddof=1))
    assert np.all(within==0) and np.all(between>0)
