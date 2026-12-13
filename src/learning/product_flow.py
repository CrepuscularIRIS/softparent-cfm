"""A single endpoint network per experiment, conditioned on real coarse water depths."""

import torch
from torch import nn
from torch.nn import functional as F


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def conditions(c, fine, mask, coarse_present):
    c = torch.where(coarse_present, c, 0.0)
    m = mask.float()
    n = m.sum((2, 3), keepdim=True).clamp_min(1)
    residual = torch.where(mask, fine - c, 0.0)
    bias = residual.sum((2, 3), keepdim=True) / n
    scale = ((residual - bias).square() * m).sum((2, 3), keepdim=True).div(n).sqrt()
    scale = torch.where(n > 1, scale.clamp(40, 900), torch.full_like(scale, 350))
    extension = bias
    for k in (64, 32, 8):
        mass = up(F.avg_pool2d(m, k), c.shape[-2:])
        total = up(F.avg_pool2d(residual, k), c.shape[-2:])
        weight = (mass * 4).clamp(0, 1)
        extension = torch.lerp(extension, total / mass.clamp_min(1e-5), weight)
    base = torch.where(mask, fine, c + extension)
    center = base.mean((2, 3), keepdim=True)
    features = torch.cat(
        (
            (base - center) / scale,
            (c - c.mean((2, 3), keepdim=True)) / scale,
            residual / scale,
            m,
            coarse_present.expand_as(c).float(),
            base / 6000,
        ),
        1,
    )
    return features, base, scale


def prior_noise(like, generator=None):
    # Multiscale Gaussian noise supplies correlated starting heights on the target grid.
    n = len(like)
    result = torch.zeros_like(like)
    for side, weight in ((8, 0.55), (32, 0.7), (128, 0.35), (256, 0.06)):
        field = torch.randn(n, 1, side, side, device=like.device, generator=generator)
        result = result + weight * up(field, like.shape[-2:])
    return result


def pair_conv(a, b):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1),
        nn.GroupNorm(4, b),
        nn.SiLU(),
        nn.Conv2d(b, b, 3, padding=1),
        nn.GroupNorm(4, b),
        nn.SiLU(),
    )


class LocalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = pair_conv(8, 32)
        self.middle = pair_conv(32, 56)
        self.bottleneck = pair_conv(56, 64)
        self.dec = pair_conv(120, 40)
        self.out = pair_conv(72, 24)

    def forward(self, x):
        a = self.down(x)
        b = self.middle(F.avg_pool2d(a, 2))
        c = self.bottleneck(F.avg_pool2d(b, 2))
        d = self.dec(torch.cat((up(c, b.shape[-2:]), b), 1))
        return self.out(torch.cat((up(d, a.shape[-2:]), a), 1))


class GlobalEndpoint(nn.Module):
    """Compact patch transformer with global self-attention and a local decoding skip."""

    def __init__(self):
        super().__init__()
        self.skip = pair_conv(8, 24)
        self.embed = nn.Conv2d(24, 64, 4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, 256, 64))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    64, 4, 128, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
                )
                for _ in range(3)
            )
        )
        self.out = pair_conv(88, 24)

    def forward(self, x):
        a = self.skip(x)
        tokens = self.embed(a).flatten(2).transpose(1, 2)
        tokens = self.blocks(tokens + self.pos)
        context = tokens.transpose(1, 2).reshape(len(x), 64, 16, 16)
        return self.out(torch.cat((up(context, a.shape[-2:]), a), 1))


class ProductFlow(nn.Module):
    def __init__(self, arch):
        super().__init__()
        self.body = LocalUNet() if arch == "unet" else GlobalEndpoint()
        self.decode = nn.Conv2d(24, 1, 3, padding=1)
        # Native-grid convolution is shared over all subpixel positions.
        self.fine = nn.Sequential(
            nn.Conv2d(5, 8, 3, padding=1), nn.SiLU(), nn.Conv2d(8, 1, 3, padding=1)
        )

    def forward(self, x, t, features):
        pooled = F.avg_pool2d(torch.cat((x, features), 1), 4)
        h = self.body(torch.cat((pooled, t.expand_as(pooled[:, :1])), 1))
        low = up(self.decode(h), x.shape[-2:])
        return low + self.fine(torch.cat((low, x, features[:, :2], features[:, 3:4]), 1))


@torch.no_grad()
def sample(model, c, fine, mask, present, seed, steps=8):
    features, base, scale = conditions(c, fine, mask, present)
    generator = torch.Generator(device=c.device).manual_seed(seed)
    x = prior_noise(base, generator) * (~mask)
    for i in range(steps):
        t = c.new_full((len(c), 1, 1, 1), i / steps)
        endpoint = model(x, t, features).float() * (~mask)
        x = x + (endpoint - x) / (steps - i)
    return torch.where(mask, fine, base + scale * x), base
