"""Pretrained JiT-B/16 residual endpoint and an optional adjacent-flow-state critic."""
import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

VENDOR=Path(__file__).resolve().parents[2]/'vendor/jit_pinned'
CHECKPOINT=Path('data/raw/jit_b16/checkpoint-last.pth')


class ConditionalJiT(nn.Module):
    def __init__(self,base_checkpoint=CHECKPOINT):
        super().__init__()
        sys.path.insert(0,str(VENDOR))
        import model_jit
        for cls in (model_jit.FinalLayer,model_jit.JiTBlock):
            if hasattr(cls.forward,'__wrapped__'):
                cls.forward=cls.forward.__wrapped__
        model_jit.scaled_dot_product_attention=F.scaled_dot_product_attention
        net=model_jit.JiT_B_16(input_size=256,in_channels=3)
        if base_checkpoint is not None:
            with torch.serialization.safe_globals([argparse.Namespace]):
                ck=torch.load(base_checkpoint,mmap=True,weights_only=True,map_location='cpu')
            state={k.removeprefix('module.').removeprefix('net.'):v for k,v in ck['model_ema1'].items()}
            net.load_state_dict(state,strict=True)
        net.requires_grad_(False)
        self.net=net
        self.cut=len(net.blocks)-2
        self.cond=nn.Conv2d(6,net.hidden_size,16,stride=16)
        nn.init.normal_(self.cond.weight,std=.001)
        nn.init.zeros_(self.cond.bias)
        for block in net.blocks[self.cut:]:block.requires_grad_(True)
        net.final_layer.requires_grad_(True)
        old=net.final_layer.linear
        new=nn.Linear(old.in_features,256)
        with torch.no_grad():
            new.weight.copy_(old.weight.reshape(256,3,-1).mean(1))
            new.bias.copy_(old.bias.reshape(256,3).mean(1))
        net.final_layer.linear=new
        net.out_channels=1

    def forward(self,x,t,features):
        net=self.net
        time=t.reshape(-1)
        # Numerical channels in the frozen encoder share the pretrained RGB stem.
        inp=torch.cat((x,features[:,0:1].clamp(-4,4),features[:,2:3].clamp(-4,4)),1)
        with torch.no_grad():
            y=net.y_embedder(torch.full_like(time,net.num_classes,dtype=torch.long))
            cond=net.t_embedder(time)+y
            h=net.x_embedder(inp)+net.pos_embed
        spatial=net.pos_embed.shape[1]
        for i,block in enumerate(net.blocks):
            if i==net.in_context_start and net.in_context_len:
                h=torch.cat((y[:,None,:]+net.in_context_posemb,h),1)
            if i==self.cut:
                extra=self.cond(features).flatten(2).transpose(1,2)
                h=torch.cat((h[:,:-spatial],h[:,-spatial:]+extra),1)
            rope=net.feat_rope if i<net.in_context_start else net.feat_rope_incontext
            h=block(h,cond,rope)
        return net.unpatchify(net.final_layer(h[:,-spatial:],cond),16).float()


class TransitionCritic(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a,b):
            return nn.Sequential(nn.utils.parametrizations.spectral_norm(nn.Conv2d(a,b,4,stride=2,padding=1)),
                                 nn.LeakyReLU(.2))
        self.score=nn.Sequential(block(9,24),block(24,48),block(48,64),nn.Conv2d(64,1,3,padding=1))

    def forward(self,current,later,t,features,eligible):
        spatial=self.score(torch.cat((current,later,t.expand_as(current),features),1))
        mass=F.adaptive_avg_pool2d(eligible.float(),spatial.shape[-2:])
        return (spatial*mass).sum((1,2,3))/mass.sum((1,2,3)).clamp_min(1)
