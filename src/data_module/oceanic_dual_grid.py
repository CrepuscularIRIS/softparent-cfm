"""Controlled dual-resolution bathymetry observations and remove/interpolate/restore proxy."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from data_module.coarse_restoration import harmonic_fill, upscale


def block_mean(z, scale):
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 2 or scale < 1 or any(n % scale for n in z.shape):
        raise ValueError("grid must be 2D and evenly divisible by scale")
    if not np.isfinite(z).all():
        raise ValueError("complete reference required for controlled coarse observation")
    h,w = z.shape
    return z.reshape(h//scale,scale,w//scale,scale).mean((1,3), dtype=np.float32)


def gap_mask(shape, axis, width):
    if axis not in (0,1) or width <= 0 or width >= shape[axis]:
        raise ValueError("invalid gap")
    lo = (shape[axis]-width)//2
    gap=np.zeros(shape,dtype=bool)
    if axis==0:
        gap[lo:lo+width,:]=True
    else:
        gap[:,lo:lo+width]=True
    return gap


def make_observations(z, quality, scale=4, axis=1, width=96):
    z=np.asarray(z,dtype=np.float32)
    quality=np.asarray(quality,dtype=bool)
    if quality.shape!=z.shape: raise ValueError("quality/reference shape mismatch")
    gap=gap_mask(z.shape,axis,width)
    mf=(~gap)&quality
    yc=block_mean(z,scale)
    return dict(Yc=yc, Mc=np.ones(yc.shape,bool), Yf=np.where(mf,z,np.float32(np.nan)),
                Mf=mf, gap=gap, scale=scale)


def fuse(yc, mc, yf, mf, scale, dx_m, dy_m, anchor_m=10000.0):
    """Same visible input for all baselines; harmonic RIR proxy, not GMT reproduction.

    Coarse pixels are block-centered; grid-mode upsampling preserves alignment.
    The RIR residual is fixed to zero >= 10 km from a fine observation (Tozer et al.
    2019 §3.1.2) and extended with an ordinary discrete harmonic solve locally.
    """
    yc=np.asarray(yc,dtype=np.float32);yf=np.asarray(yf,dtype=np.float32)
    mc=np.asarray(mc,dtype=bool);mf=np.asarray(mf,dtype=bool)
    if yc.shape!=mc.shape or yf.shape!=mf.shape or any(f!=c*scale for f,c in zip(yf.shape,yc.shape,strict=True)):
        raise ValueError("unaligned inputs")
    if not mc.all() or not np.isfinite(yc).all():
        raise ValueError("diagnostic requires complete coarse background")
    if not np.array_equal(np.isfinite(yf),mf):
        raise ValueError("fine values must exist exactly on observed mask")
    if min(dx_m,dy_m,anchor_m)<=0: raise ValueError("invalid physical dimensions")
    c=upscale(yc,scale,order=3)
    hard=c.copy();hard[mf]=yf[mf]
    if not mf.any():
        return dict(bicubic=c,hard_paste=hard,rir_harmonic=hard.copy()),np.full(yf.shape,np.inf,dtype=np.float64)
    dist=distance_transform_edt(~mf,sampling=(dy_m,dx_m))
    r=np.full_like(yf,np.nan)
    r[dist>=anchor_m]=0
    r[mf]=yf[mf]-c[mf]
    b=c+harmonic_fill(r)
    b[mf]=yf[mf]
    return dict(bicubic=c,hard_paste=hard,rir_harmonic=b.astype(np.float32)),dist
