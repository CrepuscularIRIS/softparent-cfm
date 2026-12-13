import torch
from learning.scale_progressive_flow import project_parent,tangent,masked_level,make_condition,flow_training_pair,ScaleTerrainUNet,progressive_sample

def test_exact_and_infeasible():
    torch.manual_seed(8);x=torch.randn(2,1,16,16)*40-3000;fine=x.clone();m=torch.rand_like(x)<.35
    m[:,:,:2,:2]=True;p=torch.nn.functional.avg_pool2d(x,2)+7;pv=torch.ones_like(p,dtype=torch.bool);pv[1]=False
    o,c=project_parent(x,fine,m,p,pv)
    assert torch.equal(o[m],fine[m]);active=pv & (torch.nn.functional.avg_pool2d((~m).float(),2)>0)
    assert (torch.nn.functional.avg_pool2d(o,2)[active]-p[active]).abs().max() < .002
    assert c[0,0,0,0].abs()>6.9 and torch.count_nonzero(c[1])==0
    v=tangent(torch.randn_like(x),m,pv);assert torch.count_nonzero(v[m])==0
    assert torch.nn.functional.avg_pool2d(v,2)[pv].abs().max()<1e-6

def test_projected_flow_pair_and_spacing():
    z=torch.randn(2,1,32,32)*5-3500;m=torch.rand_like(z)<.3;p=torch.nn.functional.avg_pool2d(z,2);pv=torch.ones_like(p,dtype=torch.bool)
    f,b,s,x,v=flow_training_pair(z,m,p,pv,torch.randn_like(z),torch.ones(2,1,1,1)*.4)
    assert f.shape==(2,7,32,32) and torch.isfinite(f).all() and torch.isfinite(v).all()
    assert torch.nn.functional.avg_pool2d(x,2).abs().max()<1e-5
    assert torch.nn.functional.avg_pool2d(v,2).abs().max()<1e-5
    model=ScaleTerrainUNet((8,16,32,48,64));a=model(x,torch.ones(2,1,1,1)*.4,f,torch.tensor([[25.,25.],[450.,450.]]));assert a.shape==z.shape
    g=torch.Generator().manual_seed(7);out,c=progressive_sample(model,torch.nn.functional.avg_pool2d(z,4),z,m,torch.tensor([[25.,25.],[450.,450.]]),g,4,steps=2)
    assert torch.equal(out[m],z[m]) and torch.isfinite(out).all()
    # Same-source complete hierarchy: coarse area averages remain exact at all compatible cells.
    assert (torch.nn.functional.avg_pool2d(out,4)-torch.nn.functional.avg_pool2d(z,4)).abs().max()<.003

def test_nondyadic_area_projection():
    from learning.scale_progressive_flow import area_operator,project_area
    g=torch.Generator().manual_seed(5);z=torch.randn((2,1,64,64),generator=g)*30-3000;mask=torch.rand(z.shape,generator=g)<.2
    coarse=area_operator(z.double(),(5,7)).float()
    x=torch.ones_like(z)*-2900
    out,err=project_area(x,z,mask,coarse,torch.ones_like(coarse,dtype=torch.bool))
    assert torch.equal(out[mask],z[mask]) and err.abs().max()<.0005
