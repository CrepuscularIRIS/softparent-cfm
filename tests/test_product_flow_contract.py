"""Regression checks for observation visibility, native registration and terrain diagnostics."""
import sys
from pathlib import Path

import numpy as np
import torch

from data_module.product_pairs import coarse_field
from learning.product_flow import conditions

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run'))
from verify_product_flow import metrics,native_difference
from oceanic_dual_grid_diagnostic import profiles


def test_only_visible_heights_condition_the_flow():
    g=torch.Generator().manual_seed(12)
    c=torch.randn(1,1,256,256,generator=g)
    h=torch.randn(c.shape,generator=g)
    m=torch.zeros_like(c,dtype=torch.bool)
    m[:,:,:,:47]=True
    for available in [True,False]:
        present=torch.tensor(available).reshape(1,1,1,1)
        a=conditions(c,h,m,present)
        b=conditions(c if available else c+12345,torch.where(m,h,torch.nan),m,present)
        assert all(torch.equal(left,right) for left,right in zip(a,b))
        assert torch.equal(a[1][m],h[m])
    # SR observation-free fine layer must support NaN at every pixel.
    sr=conditions(c,torch.full_like(h,torch.nan),torch.zeros_like(m),torch.ones(1,1,1,1,dtype=torch.bool))
    assert torch.equal(sr[1],c)
    assert all(torch.isfinite(field).all() for field in sr)


def test_native_node_difference_recovers_tilted_plane():
    row,col=np.indices((16,16))
    nodes=(3*row-2*col-2000).astype(np.float32)
    offset=np.array([.075,.925],np.float32)
    z=coarse_field(torch.from_numpy(nodes[None]),torch.from_numpy(offset[None]))[0,0].numpy()
    q=np.ones_like(z,dtype=bool)
    assert native_difference(z,q,nodes,offset)<.001
    assert abs(native_difference(z+30,q,nodes,offset)-30)<.001


def test_verifier_detects_peak_shift_and_false_flat_texture():
    y,x=np.indices((256,256))
    z=(-4000+100*np.exp(-((x-121)/7)**2)).astype(np.float32)
    q=np.ones_like(x,dtype=bool)
    m=(x<80)|(x>=176)
    lanes=profiles(z,q,~m,1,400.)
    truth=metrics(z,z,q,m,400.,450.,lanes,False)
    assert truth['peak_offset_m']==truth['rmse_m']==0.
    assert truth['normal_native_deg']<1e-5
    shifted=metrics(np.roll(z,4,axis=1),z,q,m,400.,450.,lanes,False)
    assert shifted['peak_offset_m']==1600.
    assert shifted['slope_native_deg']>0
    flat=np.full_like(z,-4000)
    noisier=flat+3*((x+y)%2)
    assert metrics(noisier,flat,q,m,400.,450.,[],True)['flat_roughness_excess_m']>1.
