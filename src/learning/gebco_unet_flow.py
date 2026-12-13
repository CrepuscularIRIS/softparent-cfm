"""Fully trainable, native-grid convolutional residual flow with bottleneck attention."""

import torch
from torch import nn
from torch.nn import functional as F

from learning.product_flow import conditions, prior_noise


def flow_noise(like, generator, kind):
    if kind == "iid":
        return torch.randn(like.shape, device=like.device, dtype=like.dtype, generator=generator)
    if kind == "multiscale":
        return prior_noise(like, generator)
    raise ValueError(f"Unknown source noise {kind}")


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.GroupNorm(4, width)
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.norm2 = nn.GroupNorm(4, width)
        self.out = nn.Conv2d(width, width, 3, padding=1)
        self.film = nn.Linear(64, width * 2)

    def forward(self, x, time):
        h = self.conv(F.silu(self.norm(x)))
        scale, bias = self.film(time)[:, :, None, None].chunk(2, 1)
        return x + self.out(F.silu(self.norm2(h) * (1 + scale) + bias))


class TerrainUNet(nn.Module):
    def __init__(self, widths=(8, 16, 32, 48, 64), prediction="endpoint"):
        super().__init__()
        self.prediction = prediction
        channels = widths[-1]
        self.time = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64))
        self.register_buffer("freq", 2 ** torch.arange(8).float() * torch.pi)
        self.stem = nn.Conv2d(8, widths[0], 3, padding=1)
        self.encoder = nn.ModuleList(ResidualBlock(w) for w in widths)
        self.down = nn.ModuleList(
            nn.Conv2d(a, b, 3, stride=2, padding=1) for a, b in zip(widths, widths[1:])
        )
        self.attn_norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, 4, dropout=0.0, batch_first=True)
        self.merge = nn.ModuleList(
            nn.Conv2d(b + a, a, 3, padding=1) for a, b in reversed(list(zip(widths, widths[1:])))
        )
        self.decoder = nn.ModuleList(ResidualBlock(w) for w in reversed(widths[:-1]))
        self.out = nn.Conv2d(widths[0], 1, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, features):
        phase = t.flatten()[:, None] * self.freq
        time = self.time(torch.cat((phase.sin(), phase.cos()), 1))
        h = self.stem(torch.cat((x, features), 1).contiguous(memory_format=torch.channels_last))
        skips = []
        for layer, down in zip(self.encoder[:-1], self.down):
            h = layer(h, time)
            skips.append(h)
            h = down(h)
        h = self.encoder[-1](h, time)
        seq = self.attn_norm(h.flatten(2).transpose(1, 2))
        attn, _ = self.attn(seq, seq, seq, need_weights=False)
        h = h + attn.transpose(1, 2).reshape_as(h)
        for merge, block, skip in zip(self.merge, self.decoder, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = block(merge(torch.cat((h, skip), 1)), time)
        return self.out(h).float()


def prepare_inputs(coarse, fine, mask, present, factor):
    features, base, scale = conditions(coarse, fine, mask, present)
    indicator = torch.full_like(base, factor / 8.0) * present
    return torch.cat((features, indicator), 1), base, scale


def observations(z, fine, mask, present, factor):
    coarse = F.interpolate(
        F.avg_pool2d(z, factor), size=z.shape[-2:], mode="bicubic", align_corners=False
    )
    return (*prepare_inputs(coarse, fine, mask, present, factor), coarse)


def regress(model, features, base, scale, mask):
    zeros = torch.zeros_like(base)
    with torch.autocast(base.device.type, dtype=torch.bfloat16, enabled=base.is_cuda):
        residual = model(zeros, zeros[:, :, :1, :1], features)
    return torch.where(mask, base, base + scale * residual)


@torch.inference_mode()
def generate(model, features, base, scale, mask, noise, steps):
    residual = noise * (~mask)
    with torch.autocast(base.device.type, dtype=torch.bfloat16, enabled=base.is_cuda):
        for i in range(steps):
            t = torch.full((len(base), 1, 1, 1), i / steps, device=base.device)
            prediction = model(residual, t, features) * (~mask)
            if getattr(model, "prediction", "endpoint") == "velocity":
                residual = residual + prediction / steps
            else:
                residual = residual + (prediction - residual) / (steps - i)
    return torch.where(mask, base, base + scale * residual)
