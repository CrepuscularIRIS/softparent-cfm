"""Matched conditional epsilon-DDPM intervention on the established metric residual hierarchy.

Same observation condition, scale, soft-parent proposal recipe and observation projection.
Discrete 1000-step cosine beta schedule, leading DDIM timestep spacing, eta=0.
Time is expressed in the existing network's clean-end convention (1=noise-free).
"""
import math
import torch
from learning import reliable_correctable_flow as R

N=1000
S=0.008
def cosine_schedule(device):
    # Nichol-Dhariwal cosine schedule with standard max beta .999.
    t=torch.arange(N+1,dtype=torch.float64,device=device)/N
    f=torch.cos((t+S)/(1+S)*math.pi/2).square()
    ab=f/f[0]
    beta=(1-ab[1:]/ab[:-1]).clamp(1e-8,.999)
    return torch.cumprod(1-beta,dim=0).float()
_CACHE={}
def alpha_bar(device):
    dev=torch.device(device)
    if dev not in _CACHE:_CACHE[dev]=cosine_schedule(dev)
    return _CACHE[dev]
def net_time(i,like):
    # Existing CFM time convention: near-zero = very noisy, one = clean.
    return (1-i.float()/float(N-1)).to(like.dtype)
def training_pair(z,mask,coarse,present,parent,has_parent,ratio,spacing,uncertain,noise,t):
    f,b,s=R.condition(coarse,present,parent,has_parent,z,mask,ratio,spacing,uncertain)
    free=(~mask).float()
    r=(z-b)/s*free
    eps=noise*free
    i=(t*N).long().clamp(0,N-1)
    ab=alpha_bar(z.device)[i]
    x=ab.sqrt()*r+(1-ab).sqrt()*eps
    return f,b,s,x,eps,net_time(i,t)

def ddim_indices(steps):
    assert 1<=steps<=N
    # Leading spacing is standard deterministic DDIM; avoids the near-singular cosine endpoint.
    return [j*(N//steps) for j in reversed(range(steps))]

@torch.no_grad()
def ddim_step(model,coarse,present,parent,has_parent,fine,mask,spacing,ratio,noise,steps=32,uncertain=None):
    if uncertain is None:uncertain=torch.zeros_like(present)
    f,b,s=R.condition(coarse,present,parent,has_parent,fine,mask,ratio,spacing,uncertain)
    free=(~mask).float();x=noise*free
    ab=alpha_bar(b.device);ts=ddim_indices(steps)
    for j,i in enumerate(ts):
        t=net_time(torch.full((len(b),1,1,1),i,device=b.device,dtype=torch.long),b)
        with torch.autocast(device_type=b.device.type,dtype=torch.bfloat16,enabled=b.is_cuda):
            eps=model(x,t,f,spacing)
        eps=eps.float()*free
        x0=(x-(1-ab[i]).sqrt()*eps)/ab[i].sqrt()
        prev=ab[ts[j+1]] if j+1<len(ts) else ab.new_tensor(1.)
        x=(prev.sqrt()*x0+(1-prev).sqrt()*eps)*free
    return torch.where(mask,fine,b+s*x)

def install():
    # Process-local substitution only; no edits to the frozen CFM implementation.
    import train_reliable_v21b as TR
    R.soft_step=ddim_step
    TR.soft_step=ddim_step
