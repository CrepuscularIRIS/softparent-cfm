import torch
from learning.gebco_unet_flow import TerrainUNet, generate, observations, prepare_inputs


def test_training_and_reference_free_inputs_match():
    z=torch.randn(1,1,64,64)
    m=torch.rand_like(z)>.5
    fine=torch.where(m,z,torch.nan)
    present=torch.ones_like(m[:,:,:1,:1])
    f,b,s,c=observations(z,fine,m,present,4)
    actual=prepare_inputs(c,fine,m,present,4)
    for expected,result in zip((f,b,s),actual):
        torch.testing.assert_close(result,expected)
        assert torch.isfinite(result).all()
    model=TerrainUNet()
    out=model(torch.zeros_like(z),torch.zeros(1,1,1,1),f)
    out.mean().backward()
    assert out.shape==z.shape
    assert all(p.requires_grad and p.grad is not None for p in model.parameters())


def test_known_pixels_are_fixed_at_every_solver_step():
    class Endpoint(torch.nn.Module):
        def forward(self,x,t,features):
            assert not torch.any(x[mask])
            return torch.ones_like(x)
    base=torch.ones(1,1,4,4)
    mask=torch.zeros_like(base,dtype=torch.bool)
    mask[:,:,:,2:]=True
    result=generate(Endpoint(),None,base,torch.ones_like(base),mask,torch.randn_like(base),4)
    assert torch.equal(result[mask],base[mask])
    torch.testing.assert_close(result[~mask],base[~mask]+1)


def test_velocity_solver_integrates_equal_time_steps():
    class ConstantVelocity(torch.nn.Module):
        prediction='velocity'
        def forward(self,x,t,features):
            assert not torch.any(x[mask])
            return torch.full_like(x,2.)
    base=torch.ones(1,1,4,4)
    mask=torch.zeros_like(base,dtype=torch.bool)
    mask[:,:,:,2:]=True
    noise=torch.full_like(base,-.5)
    result=generate(ConstantVelocity(),None,base,torch.full_like(base,4.),mask,noise,32)
    torch.testing.assert_close(result,torch.where(mask,base,base+4*(-.5+2)))
