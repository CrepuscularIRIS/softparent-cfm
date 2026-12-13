import sys
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run'))
from train_gebco_method_ablation import normal_loss


def test_normal_loss_uses_physical_spacing_and_both_scales():
    yy,xx=torch.meshgrid(torch.arange(32),torch.arange(32),indexing='ij')
    spacing=torch.tensor([[20.,30.],[15.,45.]])
    target=torch.zeros(2,1,32,32)
    px=spacing[:,0,None,None,None]
    py=spacing[:,1,None,None,None]
    h=(px*xx+py*yy*.5).requires_grad_()
    mask=torch.ones_like(target,dtype=torch.bool)
    value=normal_loss(h,target,mask,mask,spacing)
    torch.testing.assert_close(value,torch.tensor(1-1/(1+1+.25)**.5))
    value.backward()
    assert h.grad.isfinite().all() and h.grad.abs().max()>0


def test_normal_loss_ignores_invalid_template_and_fully_observed_tiles():
    h=torch.zeros(1,1,32,32)
    h[:,:,12,12]=2000
    valid=torch.ones_like(h,dtype=torch.bool)
    valid[:,:,12,12]=False
    spacing=torch.tensor([[25.,40.]])
    assert normal_loss(h,torch.zeros_like(h),valid,torch.ones_like(valid),spacing).item()==0
    assert normal_loss(h,torch.zeros_like(h),~valid,torch.zeros_like(valid),spacing).item()==0
