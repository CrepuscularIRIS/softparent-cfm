"""Physical-space, next-octave residual CFM. Fine data take priority over infeasible coarse constraints.

All fields are signed elevation metres. Exact conservation applies to footprint-average
parents with a declared trustworthy measurement operator, not arbitrary product nodes.
"""

import torch
from torch import nn
from torch.nn import functional as F
from learning.gebco_unet_flow import TerrainUNet


def sum2(x):
    return F.avg_pool2d(x, 2) * 4


def up2(x):
    return x.repeat_interleave(2, -2).repeat_interleave(2, -1)


def project_parent(x, fine, mask, parent, parent_valid):
    """Minimum Euclidean correction on unknown cells of each independent 2x2 parent.

    Fully observed conflicting blocks cannot satisfy both constraints; fine is retained.
    Returns field and signed unresolved coarse residual in such blocks (metres).
    """
    x = torch.where(mask, fine, x).float()
    free = (~mask).float()
    count = sum2(free)
    constrained = parent_valid & (count > 0)
    delta = torch.where(constrained, (4 * parent - sum2(x)) / count.clamp_min(1), 0.0)
    out = torch.where(mask, fine, x + up2(delta) * free)
    conflict = torch.where(parent_valid & (count == 0), F.avg_pool2d(out, 2) - parent, 0.0)
    return out, conflict


def tangent(v, mask, parent_valid):
    free = (~mask).float()
    v = v.float() * free
    count = sum2(free)
    mean = torch.where(parent_valid, sum2(v) / count.clamp_min(1), 0.0)
    return (v - up2(mean) * free) * free


def masked_level(z, mask, factor):
    """A cell average is exact only if every native constituent is measured."""
    if factor == 1:
        return torch.where(mask, z, 0.0), mask
    m = F.avg_pool2d(mask.float(), factor) == 1
    return torch.where(m, F.avg_pool2d(torch.where(mask, z, 0.0), factor), 0.0), m


def rms(x):
    return x.square().mean((2, 3), keepdim=True).sqrt()


def make_condition(parent, parent_valid, fine, mask):
    """Physical-unit normalization estimated from available observations (not targets)."""
    size = fine.shape[-2:]
    pv = up2(parent_valid.float())
    # Bicubic prior where parent observations exist; zero where no parent exists.
    coarse = (
        F.interpolate(
            torch.where(parent_valid, parent, 0.0), size=size, mode="bicubic", align_corners=False
        )
        * pv
    )
    m = mask.float()
    n = m.sum((2, 3), keepdim=True).clamp_min(1)
    res = torch.where(mask, fine - coarse, 0.0)
    bias = res.sum((2, 3), keepdim=True) / n
    rstd = ((res - bias).square() * m).sum((2, 3), keepdim=True).div(n).sqrt()
    g1 = rms(parent[..., 1:] - parent[..., :-1]) if parent.shape[-1] > 1 else torch.zeros_like(n)
    g2 = (
        rms(parent[..., 1:, :] - parent[..., :-1, :])
        if parent.shape[-2] > 1
        else torch.zeros_like(n)
    )
    rough = (g1 + g2) * 0.25
    scale = torch.maximum(rstd * 0.5, rough).clamp(1.0, 900.0)
    # For VF (no parent) observed local spread supplies the prior scale; no target statistics.
    scale = torch.where(parent_valid.any((2, 3), keepdim=True), scale, rstd.clamp(25.0, 900.0))
    extension = bias
    for nominal in (64, 32, 8, 2):
        k = min(nominal, *size)
        mass = F.interpolate(F.avg_pool2d(m, k), size=size, mode="bilinear", align_corners=False)
        total = F.interpolate(F.avg_pool2d(res, k), size=size, mode="bilinear", align_corners=False)
        extension = torch.lerp(extension, total / mass.clamp_min(1e-6), (mass * 4).clamp(0, 1))
    base, _ = project_parent(
        torch.where(mask, fine, coarse + extension), fine, mask, parent, parent_valid
    )
    center = base.mean((2, 3), keepdim=True)
    f = torch.cat(
        (
            (base - center) / scale,
            (coarse - coarse.mean((2, 3), keepdim=True)) / scale,
            res / scale,
            m,
            pv,
            base / 6000,
            up2(parent_valid.float()) * 0.25,
        ),
        1,
    )
    return f, base, scale


class ScaleTerrainUNet(TerrainUNet):
    """Same residual convolution/attention family; explicit physical spacing in FiLM."""

    def __init__(self, widths=(64, 128, 256, 512, 768)):
        super().__init__(widths=widths, prediction="velocity")
        self.time = nn.Sequential(nn.Linear(18, 64), nn.SiLU(), nn.Linear(64, 64))

    def forward(self, x, t, features, spacing_m):
        phase = t.flatten()[:, None] * self.freq
        physical = torch.log(spacing_m.float().clamp_min(1e-3) / 100.0)
        time = self.time(torch.cat((phase.sin(), phase.cos(), physical), 1))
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


def flow_training_pair(z, mask, parent, parent_valid, noise, t):
    f, b, s = make_condition(parent, parent_valid, z, mask)
    # All targets in the same affine observation set as the integration state.
    residual = tangent((z - b) / s, mask, parent_valid)
    noise = tangent(noise, mask, parent_valid)
    return f, b, s, noise.lerp(residual, t), residual - noise


@torch.inference_mode()
def step_sample(model, parent, parent_valid, fine, mask, spacing_m, noise, steps=32):
    f, b, s = make_condition(parent, parent_valid, fine, mask)
    residual = tangent(noise, mask, parent_valid)
    for i in range(steps):
        t = b.new_full((len(b), 1, 1, 1), i / steps)
        with torch.autocast(device_type=b.device.type, dtype=torch.bfloat16, enabled=b.is_cuda):
            v = model(residual, t, f, spacing_m)
        residual = tangent(residual + tangent(v, mask, parent_valid) / steps, mask, parent_valid)
    return project_parent(b + s * residual, fine, mask, parent, parent_valid)


def dyadic_levels(factor):
    assert factor >= 2 and factor & (factor - 1) == 0
    levels = []
    while factor >= 2:
        factor //= 2
        levels.append(factor)
    return levels


@torch.inference_mode()
def progressive_sample(
    model,
    parent,
    fine_native,
    mask_native,
    spacing_m,
    generator,
    initial_factor,
    steps=32,
    coarse_present=True,
):
    """One shared next-scale model; parent is a native/virtual dyadic area grid.

    If parent was generated at the previous level, exact conservation is hierarchical
    sample coherence, not independent physical evidence. Fully observed child blocks
    override incompatible parents; report conflicts rather than distort observations.
    """
    valid = torch.full_like(parent, coarse_present, dtype=torch.bool)
    conflicts = []
    for factor in dyadic_levels(initial_factor):
        fine, mask = masked_level(fine_native, mask_native, factor)
        if isinstance(generator, (list, tuple)):
            assert len(generator) == len(fine)
            noise = torch.cat(
                [torch.randn(fine[:1].shape, device=fine.device, generator=g) for g in generator]
            )
        else:
            noise = torch.randn(fine.shape, device=fine.device, generator=generator)
        parent, conflict = step_sample(
            model, parent, valid, fine, mask, spacing_m * factor, noise, steps
        )
        conflicts.append(conflict)
        valid = torch.ones_like(parent, dtype=torch.bool)
    return parent, conflicts


def area_weights(nfine, ncoarse, device, dtype=torch.float64):
    """Exact overlap of equal-extent uniform pixel areas, normalized by coarse cell area."""
    a = torch.arange(nfine, device=device, dtype=dtype) / nfine
    b = torch.arange(1, nfine + 1, device=device, dtype=dtype) / nfine
    c = torch.arange(ncoarse, device=device, dtype=dtype) / ncoarse
    d = torch.arange(1, ncoarse + 1, device=device, dtype=dtype) / ncoarse
    return (torch.minimum(b[None], d[:, None]) - torch.maximum(a[None], c[:, None])).clamp_min(
        0
    ) * ncoarse


def area_operator(x, shape):
    wy = area_weights(x.shape[-2], shape[0], x.device, x.dtype)
    wx = area_weights(x.shape[-1], shape[1], x.device, x.dtype)
    return wy @ x @ wx.T


def project_area(x, fine, mask, observed, valid, max_iter=100, tolerance_m=0.0001):
    """Masked least-norm projection for aligned equal-extent non-dyadic cell means.

    Solves (A D A^T) lambda = y - A x in coarse space (D = unknown-cell mask).
    Returns residual for every valid observation, including infeasible conflicts.
    This is NOT a point-sampled grid operator, or a CRS/datum transformation.
    """
    dtype = x.dtype
    x = torch.where(mask, fine, x).double()
    free = (~mask).double()
    wy = area_weights(x.shape[-2], observed.shape[-2], x.device)
    wx = area_weights(x.shape[-1], observed.shape[-1], x.device)

    def A(a):
        return wy @ a @ wx.T

    def AT(a):
        return wy.T @ a @ wx

    active = valid & (A(free) > 1e-10)

    def H(a):
        return A(free * AT(a)) * active

    r = torch.where(active, observed.double() - A(x), 0.0)
    p = r.clone()
    lam = torch.zeros_like(r)
    norm = lambda z: z.square().sum((-2, -1), keepdim=True)
    rr = norm(r)
    for _ in range(max_iter):
        if r.abs().max().item() < tolerance_m:
            break
        hp = H(p)
        den = (p * hp).sum((-2, -1), keepdim=True)
        alpha = torch.where(den.abs() > 1e-20, rr / den.clamp_min(1e-20), 0.0)
        lam = lam + alpha * p
        rnew = r - alpha * hp
        new = norm(rnew)
        beta = torch.where(rr > 1e-20, new / rr.clamp_min(1e-20), 0.0)
        p = rnew + beta * p
        r = rnew
        rr = new
    out = torch.where(mask, fine, x + free * AT(lam)).to(dtype)
    error = torch.where(valid, A(out.double()) - observed.double(), 0.0)
    return out, error


@torch.inference_mode()
def progressive_from_coarse(
    model, coarse, fine, mask, spacing_m, generator, steps=32, trust_area_means=False
):
    """Regrid aligned equal-extent native coarse to a virtual dyadic parent then refine.

    A fractional initial regrid is not learned; if the native coarse measurements are
    genuinely trusted area means, finish with A-consistency while preserving fine data.
    For actual node-sampled or biased products, trust_area_means must remain false.
    """
    h, w = fine.shape[-2:]
    ch, cw = coarse.shape[-2:]
    ratio = min(h / ch, w / cw)
    factor = 2
    while factor * 2 <= ratio and h % (factor * 2) == 0 and w % (factor * 2) == 0:
        factor *= 2
    if ratio < 2:
        raise ValueError("Initial native scale ratio must be >=2 for octave model")
    if h % factor or w % factor:
        raise ValueError(
            "Target dimensions must align with pyramid; pad/crop with explicit georeferencing upstream."
        )
    root = (
        F.interpolate(coarse, size=(h // factor, w // factor), mode="bilinear", align_corners=False)
        if (ch, cw) != (h // factor, w // factor)
        else coarse
    )
    pred, conflicts = progressive_sample(
        model, root, fine, mask, spacing_m, generator, factor, steps=steps
    )
    err = None
    if trust_area_means:
        pred, err = project_area(
            pred, fine, mask, coarse, torch.ones_like(coarse, dtype=torch.bool)
        )
    return pred, dict(
        initial_factor=factor,
        conflicts=conflicts,
        native_coarse_residual=err,
        virtual_parent=(ch, cw) != (h // factor, w // factor),
    )
