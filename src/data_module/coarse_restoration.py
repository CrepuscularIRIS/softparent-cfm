"""Basic numerical baselines for coarse, non-georeferenced height-field fixtures."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, zoom
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def nearest_fill(y: np.ndarray) -> np.ndarray:
    good = np.isfinite(y)
    if not good.any():
        raise ValueError("no observed values")
    _, ix = distance_transform_edt(~good, return_indices=True)
    return y[tuple(ix)].astype(np.float32)


def harmonic_fill(y: np.ndarray) -> np.ndarray:
    """Four-neighbor discrete Laplace interpolation; preserve all observed values."""
    y = np.asarray(y, dtype=np.float32)
    missing = ~np.isfinite(y)
    n = int(missing.sum())
    if n == 0:
        return y.copy()
    if missing.all():
        raise ValueError("no boundary values")
    h, w = y.shape
    rr, cc = np.nonzero(missing)
    ids = np.full(y.shape, -1, dtype=np.int32)
    ids[rr, cc] = np.arange(n)
    rhs = np.zeros(n, dtype=np.float64)
    degree = np.zeros(n, dtype=np.float64)
    row, col, val = [], [], []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r, c = rr + dr, cc + dc
        valid = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        i = np.flatnonzero(valid)
        r, c = r[valid], c[valid]
        degree[i] += 1
        j = ids[r, c]
        unknown = j >= 0
        row.append(i[unknown])
        col.append(j[unknown])
        val.append(-np.ones(int(unknown.sum())))
        rhs[i[~unknown]] += y[r[~unknown], c[~unknown]]
    row.append(np.arange(n))
    col.append(np.arange(n))
    val.append(degree)
    matrix = coo_matrix(
        (np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(n, n)
    ).tocsr()
    filled = y.copy()
    filled[rr, cc] = spsolve(matrix, rhs).astype(np.float32)
    return filled


def upscale(z: np.ndarray, factor: int, order: int = 1) -> np.ndarray:
    return zoom(z, factor, order=order, mode="nearest", grid_mode=True, prefilter=order > 1).astype(
        np.float32
    )


def stripe_field(
    shape: tuple[int, int], amplitude_m: float, axis: int, width: int, seed: int
) -> np.ndarray:
    """Artificial aligned offsets by row/column groups; not a survey sensor model."""
    if axis not in (0, 1) or width < 1 or amplitude_m < 0:
        raise ValueError("invalid stripe specification")
    n = shape[axis]
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1, 1, (n + width - 1) // width)
    line = np.repeat(a, width)[:n]
    line -= line.mean()
    if np.max(np.abs(line)) > 0:
        line *= amplitude_m / np.max(np.abs(line))
    line = line[:, None] if axis == 0 else line[None, :]
    return np.broadcast_to(line, shape).astype(np.float32).copy()


def naive_destripe(y: np.ndarray, axis: int, sigma: float = 4.0) -> np.ndarray:
    """Known-axis row/column median high-pass control, not calibrated to observations."""
    line = np.median(y, axis=1 - axis)
    bias = line - gaussian_filter1d(line, sigma=sigma, mode="nearest")
    bias = bias[:, None] if axis == 0 else bias[None, :]
    return (y - bias).astype(np.float32)


def rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    delta = a.astype(np.float64) - b.astype(np.float64)
    if mask is not None:
        delta = delta[mask]
    return float(np.sqrt(np.mean(delta**2)))
