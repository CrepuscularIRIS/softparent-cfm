"""Single-window inference on aligned signed elevations in metres."""

import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from learning.reliable_correctable_flow import CorrectableScaleUNet, correctable_sample
from softparent_cfm.weights import CATALOG, verify


def load_model(path, device="cpu"):
    """Only the published SoftParent endpoints share this sampler and architecture."""
    path = Path(path)
    if path.name not in CATALOG or not path.name.startswith("softparent-cfm_seed"):
        raise ValueError(
            "use an official softparent-cfm_seed checkpoint with its original filename"
        )
    verify(path, path.name)
    if path.suffix == ".safetensors":
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]
    # Bind the mapped tensors directly, avoiding a second set of random parameters.
    with torch.device("meta"):
        model = CorrectableScaleUNet()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().to(device=device, memory_format=torch.channels_last)


def demo_inputs():
    """A synthetic, inclined seabed with a curved gap and a biased background."""
    y, x = np.mgrid[-1:1:64j, -1:1:64j]
    background = -1800 + 85 * x + 24 * y + 95 * np.exp(-4 * (x**2 + (y - 0.25) ** 2))
    fine = background + 14 * np.sin(10 * x - 3 * y) + 8 * np.cos(14 * y + 2 * x)
    mask = np.abs(x - 0.24 * np.sin(3 * y)) > 0.49
    return dict(
        coarse=background + 12,
        fine=np.where(mask, fine, np.nan),
        mask=mask,
        dx=100.0,
        dy=100.0,
        ratio=4.0,
    )


def prepare(data, exact=False):
    """Validate an NPZ or mapping, discarding all unobserved values before registration."""
    present = "coarse" in data
    observed = "fine" in data
    if observed != ("mask" in data) or not (present or observed):
        raise ValueError("provide coarse, fine with mask, or both")
    if exact and not present:
        raise ValueError("--exact requires a coarse field")

    def scalar(key):
        if key not in data or np.ndim(data[key]) != 0:
            raise ValueError(f"expected scalar {key}")
        value = float(data[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        return value

    spacing = (scalar("dx"), scalar("dy"))
    ratio = scalar("ratio") if present else 16.0
    if present and ratio < 1:
        raise ValueError("coarse-to-target ratio must be at least one")
    shape = np.shape(data["coarse" if present else "fine"])
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] not in (16, 32, 64, 128, 256):
        raise ValueError("expected a square 16, 32, 64, 128 or 256 pixel window")
    coarse = np.asarray(data["coarse"], np.float32) if present else np.zeros(shape, np.float32)
    mask = np.zeros(shape, bool)
    fine = np.zeros(shape, np.float32)
    if observed:
        mask = np.asarray(data["mask"])
        field = np.asarray(data["fine"])
        if mask.shape != shape or field.shape != shape or mask.dtype != np.bool_ or not mask.any():
            raise ValueError("fine and boolean mask must match the grid and contain observations")
        fine[mask] = field[mask]
        if present and not exact:
            coarse = coarse + (fine[mask] - coarse[mask]).mean()
    if not (np.isfinite(coarse).all() and np.isfinite(fine).all()):
        raise ValueError("coarse and observed elevations must be finite")
    return dict(
        coarse=coarse,
        fine=fine,
        mask=mask,
        spacing=spacing,
        ratio=ratio,
        present=present,
        uncertain=present and not exact,
    )


@torch.inference_mode()
def predict(model, window, *, draws=16, steps=32, batch_size=4, seed=1127):
    """Use the benchmark schedule and one independent random stream per trajectory."""
    if min(draws, steps, batch_size) < 1 or seed < 0 or seed + 10000 * (draws - 1) >= 2**63:
        raise ValueError(
            "positive draws, steps and batch size and a nonnegative 63-bit seed required"
        )
    device = next(model.parameters()).device
    ratio = window["ratio"]
    mask = window["mask"]
    factor = min(2 ** max(1, math.floor(math.log2(ratio))), len(mask) // 8)
    fields = [
        torch.as_tensor(window[key], device=device)[None, None]
        for key in ("coarse", "fine", "mask")
    ]
    spacing = torch.tensor(window["spacing"], dtype=torch.float32, device=device)
    samples = []
    for start in range(0, draws, batch_size):
        count = min(draws - start, batch_size)
        generators = [
            torch.Generator(device=device).manual_seed(seed + 10000 * j)
            for j in range(start, start + count)
        ]
        values, _ = correctable_sample(
            model,
            *(t.expand(count, -1, -1, -1) for t in fields),
            spacing.expand(count, -1),
            generators,
            factor,
            actual_ratio=ratio,
            steps=steps,
            coarse_present=window["present"],
            coarse_uncertain=window["uncertain"],
        )
        samples.append(values[:, 0].cpu().numpy())
    samples = np.concatenate(samples)
    if not np.isfinite(samples).all() or not np.all(samples[:, mask] == window["fine"][mask]):
        raise RuntimeError("nonfinite output or changed observed elevation")
    lo, hi = np.quantile(samples, [0.05, 0.95], axis=0).astype(np.float32)
    return dict(
        draws=samples,
        mean=np.where(mask, window["fine"], samples.mean(0)),
        raw_p05=lo,
        raw_p95=hi,
        mask=mask,
        dx=window["spacing"][0],
        dy=window["spacing"][1],
        seed=seed,
        steps=steps,
    )
