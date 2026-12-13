"""Correctable next-octave CFM: original observations persist, parents are soft proposals.
Only genuine fine observations are hard-constrained. No generated parent is projected.
"""

import torch
from torch import nn
from torch.nn import functional as F
from learning.scale_progressive_flow import ScaleTerrainUNet, masked_level, rms, dyadic_levels


def soft_anchor(coarse, present, fine, mask):
    """Observation-only innovation extension, with no access to unknown fine values."""
    coarse = torch.where(present, coarse, 0.0)
    m = mask.float()
    n = m.sum((2, 3), keepdim=True).clamp_min(1)
    res = torch.where(mask, fine - coarse, 0.0)
    bias = res.sum((2, 3), keepdim=True) / n
    size = fine.shape[-2:]
    extension = bias
    for nominal in (64, 32, 8, 2):
        k = min(nominal, *size)
        mass = F.interpolate(F.avg_pool2d(m, k), size=size, mode="bilinear", align_corners=False)
        total = F.interpolate(F.avg_pool2d(res, k), size=size, mode="bilinear", align_corners=False)
        extension = torch.lerp(extension, total / mass.clamp_min(1e-6), (mass * 4).clamp(0, 1))
    anchor = torch.where(mask, fine, coarse + extension)
    rstd = ((res - bias).square() * m).sum((2, 3), keepdim=True).div(n).sqrt()
    # Coarse-grid standard deviation at the current target size, and observable innovation spread.
    g1 = rms(coarse[..., 1:] - coarse[..., :-1])
    g2 = rms(coarse[..., 1:, :] - coarse[..., :-1, :])
    relief = rms(coarse - coarse.mean((2, 3), keepdim=True))
    scale = torch.maximum(torch.maximum(rstd * 0.6, (g1 + g2) * 0.5), relief * 0.035).clamp(
        1.0, 1200.0
    )
    scale = torch.where(present, scale, rstd.clamp(25.0, 1200.0))
    return anchor, scale, res


def reliable_scale(scale, spacing, relative_ratio, present, uncertain):
    # Dimensioned numerical conditioning, not a calibrated uncertainty estimate.
    root_spacing = spacing.float().prod(-1).sqrt()[:, None, None, None] * relative_ratio
    clean = (root_spacing * 0.008).clamp(1.0, 100.0)
    mismatch = (root_spacing * 0.025).clamp(5.0, 400.0)
    floor = torch.where(uncertain, mismatch, clean)
    return torch.where(present, torch.maximum(scale, floor), scale)


def condition(coarse, present, parent, has_parent, fine, mask, relative_ratio, spacing, uncertain):
    """Soft parent is a residual anchor, not an observed equality. Root persists at every stage."""
    coarse = torch.where(present, coarse, 0.0)
    anchor, scale, res = soft_anchor(coarse, present, fine, mask)
    if parent.shape[-2:] != fine.shape[-2:]:
        parent = F.interpolate(parent, size=fine.shape[-2:], mode="bicubic", align_corners=False)
    base = torch.where(mask, fine, torch.where(has_parent, parent, anchor))
    scale = reliable_scale(scale, spacing, relative_ratio, present, uncertain)
    # Parent discrepancy is an observable proposal–anchor difference, not target error.
    scale = torch.maximum(scale, rms(base - anchor) * 0.6).clamp(1.0, 1500.0)
    center = base.mean((2, 3), keepdim=True)
    cp = present.expand_as(base).float()
    hp = has_parent.expand_as(base).float()
    ratio = torch.log2(relative_ratio.float().clamp_min(1.0)) / 4
    f = torch.cat(
        (
            (base - center) / scale,
            (coarse - coarse.mean((2, 3), keepdim=True)) / scale,
            res / scale,
            mask.float(),
            cp,
            base / 6000,
            ratio.expand_as(base) * cp,
            (anchor - base) / scale,
            hp,
            uncertain.expand_as(base).float() * cp,
        ),
        1,
    )
    return f, base, scale


class CorrectableScaleUNet(ScaleTerrainUNet):
    def __init__(self, widths=(64, 128, 256, 512, 768)):
        super().__init__(widths)
        self.stem = nn.Conv2d(11, widths[0], 3, padding=1)

    def init_from_v2(self, old):
        # Old condition semantics differ; copying overlapping weights is only initialization.
        new = self.state_dict()
        old = dict(old)
        w = old.pop("stem.weight")
        new["stem.weight"].zero_()
        new["stem.weight"][:, : w.shape[1]].copy_(w)
        new.update(old)
        self.load_state_dict(new)


def training_pair(
    z, mask, coarse, present, parent, has_parent, ratio, spacing, uncertain, noise, t
):
    f, b, s = condition(coarse, present, parent, has_parent, z, mask, ratio, spacing, uncertain)
    free = (~mask).float()
    residual = (z - b) / s * free
    noise = noise * free
    return f, b, s, noise.lerp(residual, t), residual - noise


def gaussian_draw(shape, device, generators):
    if isinstance(generators, (tuple, list)):
        return torch.cat(
            [torch.randn((1, *shape[1:]), device=device, generator=g) for g in generators]
        )
    return torch.randn(shape, device=device, generator=generators)


@torch.no_grad()
def soft_step(
    model,
    coarse,
    present,
    parent,
    has_parent,
    fine,
    mask,
    spacing,
    ratio,
    noise,
    steps=32,
    uncertain=None,
):
    if uncertain is None:
        uncertain = torch.zeros_like(present)
    f, b, s = condition(coarse, present, parent, has_parent, fine, mask, ratio, spacing, uncertain)
    free = (~mask).float()
    r = noise * free
    for i in range(steps):
        t = b.new_full((len(b), 1, 1, 1), i / steps)
        with torch.autocast(device_type=b.device.type, dtype=torch.bfloat16, enabled=b.is_cuda):
            v = model(r, t, f, spacing)
        r = (r + v / steps) * free
    return torch.where(mask, fine, b + s * r)


def root_at(coarse, factor):
    return F.avg_pool2d(coarse, factor) if factor > 1 else coarse


@torch.inference_mode()
def correctable_sample(
    model,
    coarse_native,
    fine_native,
    mask_native,
    spacing,
    generators,
    initial_factor,
    actual_ratio=None,
    steps=32,
    coarse_present=True,
    outer_crop=None,
    ignore_parent=False,
    coarse_uncertain=False,
):
    """Original aligned coarse product is a distinct conditioning channel at all scales.

    outer_crop=256: process the 512 footprint at mid scales, crop final state to 256.
    On synthetic and real products alike only the true fine mask is exact.
    """
    fine_native = torch.where(mask_native, fine_native, 0.0)
    b = len(fine_native)
    device = fine_native.device
    actual_ratio = float(initial_factor if actual_ratio is None else actual_ratio)
    present = torch.full((b, 1, 1, 1), coarse_present, device=device, dtype=torch.bool)
    uncertain = torch.full_like(present, coarse_uncertain)
    has = torch.zeros_like(present)
    parent = coarse_native.new_zeros((b, 1, 1, 1))
    stages = []
    for fac in dyadic_levels(initial_factor):
        if fac == 1 and outer_crop is not None and fine_native.shape[-1] > outer_crop:
            size = fine_native.shape[-1]
            a = (size - outer_crop) // 2
            zslice = (slice(None), slice(None), slice(a, a + outer_crop), slice(a, a + outer_crop))
            fine_native = fine_native[zslice]
            mask_native = mask_native[zslice]
            coarse_native = coarse_native[zslice]
            if has.any():
                parent = parent[..., a // 2 : (a + outer_crop) // 2, a // 2 : (a + outer_crop) // 2]
        fine, mask = masked_level(fine_native, mask_native, fac)
        coarse = root_at(coarse_native, fac)
        ratio = coarse.new_full((b, 1, 1, 1), actual_ratio / fac)
        noise = gaussian_draw(fine.shape, device, generators)
        p = soft_step(
            model,
            coarse,
            present,
            parent,
            has if not ignore_parent else torch.zeros_like(has),
            fine,
            mask,
            spacing * fac,
            ratio,
            noise,
            steps,
            uncertain,
        )
        stages.append(p)
        parent = p
        has = torch.ones_like(has)
    return parent, stages
