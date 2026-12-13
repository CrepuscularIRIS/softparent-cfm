import numpy as np
from data_module.oceanic_dual_grid import block_mean, make_observations, fuse

def test_grid_contract_and_reference_preservation():
    z=np.arange(64*64,dtype=np.float32).reshape(64,64)-5000
    q=np.ones(z.shape,bool)
    o=make_observations(z,q,4,1,32)
    assert o['Yc'].shape==(16,16)
    assert o['Yc'][0,0]==z[:4,:4].mean()
    assert np.isnan(o['Yf'][o['gap']]).all()
    p,d=fuse(o['Yc'],o['Mc'],o['Yf'],o['Mf'],4,400,450)
    assert np.array_equal(p['rir_harmonic'][o['Mf']],z[o['Mf']])
    assert np.array_equal(p['hard_paste'][o['Mf']],z[o['Mf']])
    assert np.array_equal(p['hard_paste'][~o['Mf']],p['bicubic'][~o['Mf']])
    assert all(np.isfinite(a).all() for a in p.values())

def test_anchor_and_clean_and_coarse_only():
    z=np.full((64,64),-4000,dtype=np.float32)
    m=np.zeros(z.shape,bool);m[:,:4]=True
    yf=np.where(m,z+20,np.nan).astype(np.float32)
    c=block_mean(z,4)
    p,d=fuse(c,np.ones_like(c,bool),yf,m,4,500,500)
    assert np.array_equal(p['rir_harmonic'][d>=10000],p['bicubic'][d>=10000])
    assert np.array_equal(p['rir_harmonic'][m],yf[m])
    assert np.all((p['rir_harmonic']>=-4000)&(p['rir_harmonic']<=-3980))
    p,_=fuse(c,np.ones_like(c,bool),np.full_like(z,np.nan),np.zeros_like(m),4,500,500)
    assert np.array_equal(p['rir_harmonic'],p['bicubic'])
    p,_=fuse(c,np.ones_like(c,bool),z,np.ones_like(m),4,500,500)
    assert np.array_equal(p['rir_harmonic'],z)

def test_profile_uses_common_observed_shoulders():
    import runpy
    from pathlib import Path
    fn=runpy.run_path(str(Path(__file__).resolve().parents[1]/"run/oceanic_dual_grid_diagnostic.py"))
    z=np.zeros((256,256),np.float32)
    z[:,128]=30
    q=np.ones_like(z,bool)
    o=make_observations(z,q,4,1,48)
    plist=fn["profiles"](z,q,o["gap"],1,400)
    assert plist
    a=z.copy();b=z.copy();b[~o["gap"]]+=100
    assert fn["profile_errors"](a,1,plist)==fn["profile_errors"](b,1,plist)
