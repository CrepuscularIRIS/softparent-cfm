"""Matched continuation interventions; frozen selected model untouched."""
import math,torch
from learning import reliable_correctable_flow as R
from learning.scale_progressive_flow import project_parent,tangent,masked_level,dyadic_levels
import train_reliable_v21b as TR
ORIG_SCALE=R.reliable_scale
ORIG_STEP=R.soft_step
ORIG_PAIR=R.training_pair

def no_floor(scale,spacing,relative_ratio,present,uncertain):return scale

def hard_base(coarse,present,parent,has,fine,mask,ratio,spacing,uncertain):
    f,b,s=R.condition(coarse,present,parent,has,fine,mask,ratio,spacing,uncertain)
    if parent.shape[-2:]!=(fine.shape[-2]//2,fine.shape[-1]//2):
        assert not bool(has.any());return f,b,s,None
    pv=has.expand_as(parent)
    b,_=project_parent(b,fine,mask,parent,pv)
    return f,b,s,pv

def hard_pair(z,mask,coarse,present,parent,has,ratio,spacing,uncertain,noise,t):
    f,b,s,pv=hard_base(coarse,present,parent,has,z,mask,ratio,spacing,uncertain)
    if pv is None:return ORIG_PAIR(z,mask,coarse,present,parent,has,ratio,spacing,uncertain,noise,t)
    # Project the supervised endpoint into the same feasible affine parent set;
    # otherwise the target is mathematically infeasible under the hard constraint.
    target,_=project_parent(z,z,mask,parent,pv)
    r=tangent((target-b)/s,mask,pv);noise=tangent(noise,mask,pv)
    return f,b,s,noise.lerp(r,t),r-noise

def hard_velocity(v,mask,has):
    valid=has.expand(v.shape[0],1,v.shape[-2]//2,v.shape[-1]//2)
    return tangent(v,mask,valid)

@torch.no_grad()
def hard_step(model,coarse,present,parent,has,fine,mask,spacing,ratio,noise,steps=32,uncertain=None):
    if uncertain is None:uncertain=torch.zeros_like(present)
    f,b,s,pv=hard_base(coarse,present,parent,has,fine,mask,ratio,spacing,uncertain)
    if pv is None:return ORIG_STEP(model,coarse,present,parent,has,fine,mask,spacing,ratio,noise,steps,uncertain)
    r=tangent(noise,mask,pv)
    for i in range(steps):
        t=b.new_full((len(b),1,1,1),i/steps)
        with torch.autocast(device_type=b.device.type,dtype=torch.bfloat16,enabled=b.is_cuda):v=model(r,t,f,spacing)
        r=tangent(r+tangent(v,mask,pv)/steps,mask,pv)
    p,_=project_parent(b+s*r,fine,mask,parent,pv)
    return p

@torch.inference_mode()
def direct_sample(model,coarse_native,fine_native,mask_native,spacing,generators,initial_factor,actual_ratio=None,steps=32,coarse_present=True,outer_crop=None,ignore_parent=False,coarse_uncertain=False):
    assert outer_crop is None
    b=len(fine_native);p=torch.full((b,1,1,1),coarse_present,device=fine_native.device,dtype=torch.bool);h=torch.zeros_like(p);u=torch.full_like(p,coarse_uncertain);f=torch.where(mask_native,fine_native,0.);ratio=f.new_full((b,1,1,1),float(initial_factor if actual_ratio is None else actual_ratio));noise=R.gaussian_draw(f.shape,f.device,generators)
    z=R.soft_step(model,coarse_native,p,f.new_zeros((b,1,1,1)),h,f,mask_native,spacing,ratio,noise,steps,u)
    return z,[z]

def install(mode):
    # Each process runs one arm. Original modules on disk are not changed.
    if mode=='hard':
        R.soft_step=hard_step;TR.soft_step=hard_step
    elif mode=='no_floor':
        R.reliable_scale=no_floor;TR.reliable_scale=no_floor
    elif mode=='direct':
        import eval_v231
        eval_v231.correctable_sample=direct_sample
    else:raise ValueError(mode)
