"""Frozen development-only, no-training paired diagnostic for ocean-first fusion."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import numpy as np
import rasterio
from rasterio.transform import Affine
from scipy.ndimage import binary_erosion, gaussian_filter

from data_module.manifest import read_jsonl, sha256_file, write_json, write_jsonl
from data_module.oceanic_dual_grid import make_observations, block_mean, fuse

METHODS=("bicubic","hard_paste","rir_harmonic")
WIDTHS=(48,96)
AXES=(0,1)
SCALE=4
ANCHOR_M=10000.


def rmse(pred,ref,mask):
    return float(np.sqrt(np.mean((pred[mask].astype(float)-ref[mask])**2))) if mask.any() else None


def grad(z,dx,dy):
    gy,gx=np.gradient(z.astype(float),dy,dx)
    return np.stack((gx,gy),-1)


def profiles(reference,q,gap,axis,spacing):
    # Transects across the missing band; strongest signed relief relative to its
    # two observed shoulders. Reference is used for evaluation selection only.
    z=reference.T if axis==0 else reference
    q=q.T if axis==0 else q
    m=gap.T if axis==0 else gap
    lo,hi=np.flatnonzero(m[0])[[0,-1]]
    a,b=lo-1,hi+1
    result=[]
    for line in range(16,240,16):
        if not q[line,a:b+1].all():continue
        vals=z[line,a:b+1].astype(float)
        trend=np.linspace(vals[0],vals[-1],len(vals))
        diff=vals-trend
        i=1+int(np.argmax(np.abs(diff[1:-1])))
        if abs(diff[i])<10:continue
        result.append(dict(line=line,a=int(a),b=int(b),peak=int(a+i),sign=float(np.sign(diff[i])),
                           relief_m=float(abs(diff[i])),left_shoulder_m=float(vals[0]),
                           right_shoulder_m=float(vals[-1]),spacing_m=spacing))
    return result


def profile_errors(pred,axis,plist):
    a=pred.T if axis==0 else pred
    out=[]
    for p in plist:
        v=a[p["line"],p["a"]:p["b"]+1].astype(float)
        d=p["sign"]*(v-np.linspace(p["left_shoulder_m"],p["right_shoulder_m"],len(v)))
        i=1+int(np.argmax(d[1:-1]))
        out.append(dict(peak_offset_m=float(abs(p["a"]+i-p["peak"])*p["spacing_m"]),
                        relief_error_m=float(abs(d[i]-p["relief_m"]))))
    return {k:float(np.mean([e[k] for e in out])) if out else None
            for k in ("peak_offset_m","relief_error_m")}


def sample_metrics(pred,z,q,o,d,dx,dy,plist,axis):
    hole=q&o["gap"];obs=o["Mf"]
    interior=binary_erosion(q,iterations=1)&hole
    coarse_support=binary_erosion(q,iterations=6)&hole
    pg,rg=grad(pred,dx,dy),grad(z,dx,dy)
    ps=np.degrees(np.arctan(np.linalg.norm(pg,axis=-1)))
    rs=np.degrees(np.arctan(np.linalg.norm(rg,axis=-1)))
    p2,r2=grad(gaussian_filter(pred,2),dx,dy),grad(gaussian_filter(z,2),dx,dy)
    ps2=np.degrees(np.arctan(np.linalg.norm(p2,axis=-1)))
    rs2=np.degrees(np.arctan(np.linalg.norm(r2,axis=-1)))
    normp,normr=np.linalg.norm(pg[interior]),np.linalg.norm(rg[interior])
    return dict(hole_rmse_m=rmse(pred,z,hole),near_rmse_m=rmse(pred,z,hole&(d<ANCHOR_M)),
                far_rmse_m=rmse(pred,z,hole&(d>=ANCHOR_M)),observed_rmse_m=rmse(pred,z,obs),
                coarse_grid_rmse_m=float(np.sqrt(np.mean((block_mean(pred,SCALE)-o["Yc"])**2))),
                slope_mae_deg=float(np.mean(np.abs(ps[interior]-rs[interior]))) if interior.any() else None,
                coarse_slope_mae_deg=float(np.mean(np.abs(ps2[coarse_support]-rs2[coarse_support]))) if coarse_support.any() else None,
                native_gradient_alignment=float(np.sum(pg[interior]*rg[interior])/(normp*normr)) if normp*normr else None,
                native_gradient_strength_ratio=float(normp/normr) if normr else None,
                profile_count=len(plist),**profile_errors(pred,axis,plist))


def write_tif(path,a,transform):
    with rasterio.open(path,"w",driver="GTiff",height=a.shape[0],width=a.shape[1],count=1,
                       dtype="float32",crs="EPSG:4326",transform=transform,nodata=np.nan,
                       compress="deflate") as d:
        d.write(np.asarray(a,dtype=np.float32),1)


def plot_example(out,row,z,o,preds,plist,axis,dx,dy,transform,metric_rows):
    stem=f"{row['id']}_a{axis}_w96"
    fig,ax=plt.subplots(3,4,figsize=(14,10),layout="constrained")
    cmap=plt.get_cmap("terrain").copy();cmap.set_bad("#e2e2e2")
    vals=[z,preds["bicubic"],preds["hard_paste"],preds["rir_harmonic"]]
    titles=["Reference","Bicubic coarse only","Hard paste","Harmonic RIR proxy"]
    vmin,vmax=float(z.min()),float(z.max());ls=LightSource(azdeg=315,altdeg=45)
    profile=max(plist,key=lambda p:p["relief_m"]) if plist else None
    for j,(a,name) in enumerate(zip(vals,titles)):
        im=ax[0,j].imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,interpolation="nearest")
        shade=ls.hillshade(a,vert_exag=1,dx=dx,dy=dy)
        ax[1,j].imshow(shade,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        gap=o["gap"].astype(float)
        for p in (ax[0,j],ax[1,j]):
            p.contour(gap,levels=[.5],colors=['#00a9cb'],linewidths=.8)
            if profile:
                if axis==0:p.axvline(profile["line"],color="orange",lw=.8)
                else:p.axhline(profile["line"],color="orange",lw=.8)
            p.axis("off")
        if j:
            metric=metric_rows[j-1]
            name+=f"\nGap RMSE {metric['hole_rmse_m']:.1f} m"
        ax[0,j].set_title(name)
    fig.colorbar(im,ax=ax[0,:].tolist(),shrink=.7,label="Elevation (m)")
    ax[2,0].imshow(o["Yf"],cmap=cmap,vmin=vmin,vmax=vmax);ax[2,0].set_title("Fine input (gap masked)");ax[2,0].axis("off")
    ax[2,1].imshow(o["Yc"],cmap=cmap,vmin=vmin,vmax=vmax,interpolation="nearest");ax[2,1].set_title(f"Coarse input {256//SCALE}²");ax[2,1].axis("off")
    # Profile spans two existing axes, no model-specific selection.
    gs=ax[2,2].get_gridspec();ax[2,2].remove();ax[2,3].remove();pa=fig.add_subplot(gs[2,2:])
    if profile:
        lane=profile["line"];spacing=profile["spacing_m"]
        for a,label in zip(vals,titles):
            arr=a.T if axis==0 else a
            pa.plot(np.arange(256)*spacing/1000,arr[lane],label=label,lw=1.4)
        pa.axvspan((profile["a"]+.5)*spacing/1000,(profile["b"]-.5)*spacing/1000,color="grey",alpha=.17)
        pa.set(xlabel="Distance (km)",ylabel="Elevation (m)",title="Fixed cross-gap transect");pa.legend(fontsize=8)
    else:pa.text(.5,.5,"No quality-qualified relief profile",ha="center")
    fig.suptitle(f"Controlled ×{SCALE} dual-source development diagnostic • same height scale / illumination")
    fig.savefig(out/(stem+".png"),dpi=150);plt.close(fig)
    for name,a in zip(("reference","bicubic","hard_paste","rir_harmonic"),vals):
        write_tif(out/(stem+"_"+name+".tif"),a,transform)
    write_tif(out/(stem+"_fine.tif"),o["Yf"],transform)
    write_tif(out/(stem+"_coarse.tif"),o["Yc"],transform*Affine.scale(SCALE,SCALE))


def run(root,out):
    out.mkdir(parents=True,exist_ok=False)
    source=root/"data/gebco2026_spatial_v2"
    manifest=source/"references.jsonl"
    rows=sorted((r for r in read_jsonl(manifest) if r["split"]=="dev"),key=lambda r:r["id"])
    assert len(rows)==len({r["group_id"] for r in rows})==22
    # Declare all masks, metric selection and example IDs before running predictions.
    directions=[r for r in rows if r["directional_candidate"]]
    flat=[r for r in rows if r["flat_candidate"]]
    chosen={max(directions,key=lambda r:r["anisotropy"])["id"]: "directional"}
    if flat:chosen[flat[0]["id"]]="flat"
    protocol=dict(split="dev",source_manifest_sha256=sha256_file(manifest),
        groups=[r["id"] for r in rows],scale=SCALE,axes=AXES,widths_px=WIDTHS,
        mask="central two-sided artificial coverage, fine support intersects Q",
        coarse="aligned block means from the same reference (not real satellite observations)",
        methods=METHODS,rir="SRTM15+ remove/interpolate/restore inspired harmonic proxy; 10km residual-zero anchors; no GMT spline",
        near_far_threshold_m=ANCHOR_M,profile="fixed every 16th transverse lane, signed largest reference relief within gap relative to two shoulders, all quality support, >=10m; common observed reference shoulders for every method; evaluation only",
        examples=chosen,example_width=96,example_axis=1)
    write_json(protocol,out/"protocol.json")
    metric_rows=[]
    cases=out/"cases";cases.mkdir()
    gallery=out/"gallery";gallery.mkdir()
    for r in rows:
        # Only the selected dev records' arrays are opened.
        src={}
        for k in ("elevation","quality"):
            f=r["files"][k];p=source/f["path"]
            assert sha256_file(p)==f["sha256"]
            with rasterio.open(p) as d:
                if k=="elevation": transform=d.transform*Affine.translation(128,128); assert d.crs.to_epsg()==4326
                src[k]=d.read(1)[128:384,128:384]
        z=src["elevation"].astype(np.float32);q=src["quality"].astype(bool)
        dx,dy=r["dx_m"],r["dy_m"]
        assert q.mean()>=.95 and np.isfinite(z).all() and (z<0).all()
        for axis in AXES:
            for width in WIDTHS:
                o=make_observations(z,q,SCALE,axis,width)
                preds,d=fuse(o["Yc"],o["Mc"],o["Yf"],o["Mf"],SCALE,dx,dy,ANCHOR_M)
                assert np.array_equal(preds["rir_harmonic"][o["Mf"]],z[o["Mf"]])
                assert np.array_equal(preds["hard_paste"][q&o["gap"]],preds["bicubic"][q&o["gap"]])
                plist=profiles(z,q,o["gap"],axis,dy if axis==0 else dx)
                mrows=[]
                for name,pred in preds.items():
                    mrow=dict(id=r["id"],group_id=r["group_id"],axis=axis,width=width,method=name,
                              **sample_metrics(pred,z,q,o,d,dx,dy,plist,axis))
                    mrows.append(mrow);metric_rows.append(mrow)
                np.savez_compressed(cases/f"{r['id']}_a{axis}_w{width}.npz",Z=z,Q=q,
                                    **o,**preds,distance_m=d.astype(np.float32))
                if r["id"] in chosen and width==96 and axis==1:
                    plot_example(gallery,r,z,o,preds,plist,axis,dx,dy,transform,mrows)
        print("dev completed",r["id"],flush=True)
    write_jsonl(metric_rows,out/"per_group_case.jsonl")
    metrics=[k for k,v in metric_rows[0].items() if k not in ("id","group_id","axis","width","method","profile_count")]
    grouped=defaultdict(list)
    for r in metric_rows:grouped[(r["method"],r["group_id"])].append(r)
    group_rows=[]
    for (m,g),rs in grouped.items():
        group_rows.append(dict(method=m,group_id=g,**{k:float(np.mean(v)) if (v:=[r[k] for r in rs if r[k] is not None]) else None for k in metrics}))
    write_jsonl(group_rows,out/"per_group.jsonl")
    summary={}
    for m in METHODS:
        rs=[r for r in group_rows if r["method"]==m]
        summary[m]={k:dict(mean=float(np.mean(v)),median=float(np.median(v)),n=len(v)) if (v:=[r[k] for r in rs if r[k] is not None]) else None for k in metrics}
    rng=np.random.default_rng(20261127)
    pair={}
    by={(r["method"],r["group_id"]):r for r in group_rows}
    for k in metrics:
        d=np.array([by[("rir_harmonic",g)][k]-by[("bicubic",g)][k]
                    for g in sorted({r["group_id"] for r in rows})
                    if by[("rir_harmonic",g)][k] is not None and by[("bicubic",g)][k] is not None])
        if len(d):
            boot=d[rng.integers(len(d),size=(10000,len(d)))].mean(1)
            pair[k]=dict(mean_delta=float(d.mean()),ci95=list(map(float,np.quantile(boot,[.025,.975]))),n=len(d),lower_count=int((d<0).sum()))
    write_json(dict(scope="22 groups, 4 mask cases per group, equal case then equal group mean",summary=summary,rir_minus_bicubic=pair,
                    cases=len(metric_rows)//3,metrics= len(metric_rows)),out/"summary.json")
    print("summary saved",out/"summary.json",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,default=Path("."))
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--scale",type=int,choices=(4,8),default=4)
    x=a.parse_args();SCALE=x.scale;run(x.root,x.out)
