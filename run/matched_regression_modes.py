"""Matched deterministic residual regression: same observation representation, no noise or ODE."""
import torch
import learning.reliable_correctable_flow as R
import train_reliable_v21b as T

def regression_pair(z,mask,coarse,present,parent,has_parent,ratio,spacing,uncertain,noise,t):
    features,base,s=R.condition(coarse,present,parent,has_parent,z,mask,ratio,spacing,uncertain)
    target=torch.where(mask,0.,(z-base)/s)
    # Consume the original noise/time RNG draws in the caller, but never condition on them.
    return features,base,s,torch.zeros_like(z),target,torch.zeros_like(t)

@torch.no_grad()
def regression_step(model,coarse,present,parent,has_parent,fine,mask,spacing,ratio,noise,steps=32,uncertain=None):
    if uncertain is None:uncertain=torch.zeros_like(present)
    f,b,s=R.condition(coarse,present,parent,has_parent,fine,mask,ratio,spacing,uncertain)
    t=b.new_zeros((len(b),1,1,1))
    with torch.autocast(device_type=b.device.type,dtype=torch.bfloat16,enabled=b.is_cuda):
        residual=model(torch.zeros_like(b),t,f,spacing)
    return torch.where(mask,fine,b+s*residual)

def install():
    R.soft_step=regression_step
    T.soft_step=regression_step # original proposal schedule, deterministic one-pass parent
