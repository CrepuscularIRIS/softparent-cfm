"""Frozen GEBCO development-only SIM-RF falsification; no optimizer or heldout raster IO."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter
from scipy.optimize import nnls
from scipy.spatial.distance import pdist
import torch
from torch.nn import functional as F

from learning.gebco_unet_flow import TerrainUNet, prepare_inputs, generate, regress, flow_noise
from train_gebco_unet_flow import dev_cases, measure

ROOT = Path("outputs/gebco_sim_rf_phase2_v1")
FROZEN = Path("outputs/gebco_method_ablation_v1/frozen_baseline.json")
FLOW = Path("outputs/gebco_unet_flow_standard_v1/best_ema.pt")
REG = Path("outputs/gebco_method_ablation_v1/regression/best_ema.pt")
REG_SHA = "f38183ab24b88244662adcae98dad5810583379046de184f5f4e90d714de4293"
SCENARIOS = ("zero", "constant", "smooth", "unidentifiable")
ARMS = ("original_cfm", "original_regression", "corrected_regression",
        "corrected_cfm", "sim_rf", "regression_simulation")
K = 16
BETA_DRAWS = NOISE_DRAWS = 4
STEPS = 32
PRIOR_STD = np.array([100., 75., 75.])
SIGMA = 12.0
NUGGET = 1.0
LENGTH_M = 10000.
BATCH = 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def pool_np(a, s):
    return a.reshape(256//s, s, 256//s, s).mean((1, 3), dtype=np.float64)


def basis(s, dx, dy):
    p = (np.arange(256//s)+.5)*s-128
    y, x = np.meshgrid(p*dy, p*dx, indexing="ij")
    b = np.stack((np.ones_like(x), x/(128*dx), y/(128*dy)), -1)
    return b, x, y


def correlated_coarse(s, dx, dy, rng):
    p = np.arange(256//s)*s
    rx = np.exp(-.5*((p[:, None]-p[None, :])*dx/LENGTH_M)**2)
    ry = np.exp(-.5*((p[:, None]-p[None, :])*dy/LENGTH_M)**2)
    lx = np.linalg.cholesky(rx+1e-10*np.eye(len(p)))
    ly = np.linalg.cholesky(ry+1e-10*np.eye(len(p)))
    return SIGMA*(ly@rng.standard_normal((len(p), len(p)))@lx.T)+NUGGET*rng.standard_normal((len(p), len(p)))


def construct(clean, s, dx, dy, seed, scenario):
    """Construct the supplied native observation; oracle clean values never enter the fitter."""
    b, x, y = basis(s, dx, dy)
    rng = np.random.default_rng(seed+900000+s*101)
    sign = rng.choice([-1., 1.], size=3)
    coeff = np.zeros(3)
    if scenario == "zero":
        field = np.zeros_like(clean)
    elif scenario == "constant":
        coeff[0] = 80.*sign[0]
        field = b@coeff + correlated_coarse(s, dx, dy, rng)
    elif scenario == "smooth":
        coeff = np.array([40., 100., 65.])*sign
        field = b@coeff + correlated_coarse(s, dx, dy, rng)
    elif scenario == "unidentifiable":
        px = x/dx+128
        a = np.clip((px-80)/96, 0, 1)
        field = 120.*sign[0]*np.sin(np.pi*a)**2*(.8+.2*np.cos(np.pi*y/(128*dy)))
        field[(px<=80)|(px>=176)] = 0.
    else:
        raise ValueError(scenario)
    return (clean+field).astype(np.float32), coeff, field


def posterior(X, d, xy, dims):
    """Gaussian posterior over selected low-rank modes, conditional on the visible innovations only."""
    sq = ((xy[:, None]-xy[None, :])**2).sum(-1)
    R = SIGMA**2*np.exp(-.5*sq/LENGTH_M**2)+NUGGET**2*np.eye(len(xy))
    L = np.linalg.cholesky(R)
    white_X = np.linalg.solve(L, X[:, :dims])
    white_d = np.linalg.solve(L, d)
    A = white_X*PRIOR_STD[:dims]
    u, sv, vh = np.linalg.svd(A, full_matrices=False)
    precision = A.T@A+np.eye(dims)
    chol = cho_factor(precision)
    mu = PRIOR_STD[:dims]*cho_solve(chol, A.T@white_d)
    cov = PRIOR_STD[:dims, None]*cho_solve(chol, np.eye(dims))*PRIOR_STD[None, :dims]
    return mu, cov, sv


def estimate(coarse, fine, mask, s, dx, dy, seed):
    """Fit using only fully observed coarse footprints; hold out spatial macro-rows."""
    b, x, y = basis(s, dx, dy)
    full = pool_np(mask.astype(float), s) == 1
    fine_agg = pool_np(np.where(mask, fine, 0), s)
    innov = coarse.astype(float)-fine_agg
    delta = innov[full]
    if len(delta)==0:
        raise ValueError("No complete observed coarse footprint")
    # Numerical equality cannot distinguish a clean tile from an undisclosed gap-only mismatch.
    if np.max(np.abs(delta)) <= .002:
        return np.zeros(3), np.zeros((3,3)), np.zeros((BETA_DRAWS,3)), {
            "mode":"no_detectable_innovation", "complete_footprints":int(full.sum()),
            "innovation_rms_m":float(np.sqrt(np.mean(delta**2))), "verification":None}
    # Select one native cell per 16 target pixels for efficient correlated likelihood.
    stride = max(1,16//s)
    rr, cc = np.indices(full.shape)
    candidates = full & (rr%stride==stride//2) & (cc%stride==stride//2)
    # Whole macro-rows are held out, not shuffled individual pixels.
    held = candidates & ((rr//stride)%4==1)
    fit = candidates & ~held
    if fit.sum()<12 or held.sum()<4:
        return np.zeros(3), np.zeros((3,3)), np.zeros((BETA_DRAWS,3)), {
            "mode":"support_insufficient", "complete_footprints":int(full.sum()), "verification":None}
    xy = np.stack((x,y), -1)
    rms = lambda v:float(np.sqrt(np.mean(v**2)))
    d_held = innov[held]
    mu1, _, sv1 = posterior(b[fit], innov[fit], xy[fit], 1)
    mu3, _, sv3 = posterior(b[fit], innov[fit], xy[fit], 3)
    err0 = rms(d_held)
    err1 = rms(d_held-b[held,:1]@mu1)
    err3 = rms(d_held-b[held]@mu3)
    dims = 0
    if err1 <= .9*err0 and err0-err1>=2 and sv1.min()>=1:
        dims=1
    if err3 <= .9*min(err0,err1) and min(err0,err1)-err3>=2 and sv3.min()>=1:
        dims=3
    mu = np.zeros(3)
    cov = np.zeros((3,3))
    samples = np.zeros((BETA_DRAWS,3))
    if dims:
        m, V, sv = posterior(b[candidates], innov[candidates], xy[candidates], dims)
        mu[:dims], cov[:dims,:dims] = m,V
        samples[:,:dims] = np.random.default_rng(seed+873091+s).multivariate_normal(m,V,size=BETA_DRAWS)
    else:
        sv = np.array([])
    audit = dict(mode={0:"verification_reject",1:"constant",3:"affine"}[dims],
                 complete_footprints=int(full.sum()), fit_count=int(fit.sum()), held_count=int(held.sum()),
                 innovation_rms_m=rms(delta), verification=dict(raw=err0,constant=err1,affine=err3),
                 whitened_singular_values=sv.tolist(), posterior_mean=mu.tolist(),
                 posterior_covariance=cov.tolist(), beta_draws=samples.tolist())
    return mu, cov, samples, audit


def models():
    frozen = json.loads(FROZEN.read_text())
    assert digest(FLOW)==frozen["baseline_files"]["best_ema.pt"]
    assert digest(REG)==REG_SHA
    out = []
    for p, epoch in ((FLOW,26),(REG,4)):
        ck = torch.load(p,map_location="cpu",weights_only=True)
        assert ck["epoch"]==epoch and ck["model_args"]["prediction"]=="velocity"
        model = TerrainUNet(**ck["model_args"]).cuda().to(memory_format=torch.channels_last).eval()
        model.load_state_dict(ck["model"])
        assert sum(v.numel() for v in model.parameters())==9898721
        model.requires_grad_(False)
        out.append(model)
    return out, frozen


def tensor(a):
    return torch.as_tensor(a,device="cuda")


def inputs(low, fine, mask, s):
    if low.ndim==2:
        low = low[None]
    coarse = F.interpolate(tensor(low.astype(np.float32))[:,None],size=(256,256),mode="bicubic",align_corners=False)
    m = tensor(mask)[None,None].expand(len(low),-1,-1,-1)
    f = tensor(np.where(mask,fine,np.nan).astype(np.float32))[None,None].expand_as(coarse)
    p = torch.ones_like(m[:,:,:1,:1])
    feat,b,scale = prepare_inputs(coarse,f,m,p,s)
    return feat,b,scale,m


@torch.inference_mode()
def flow_samples(model, low, fine, mask, s, noises):
    if low.ndim==2:
        low=np.broadcast_to(low,(K,*low.shape))
    assert len(low)==K
    res=[]
    # Keep the historically defined first draw as an independent batch-one replay.
    for a,b in [(0,1)]+[(i,min(i+BATCH,K)) for i in range(1,K,BATCH)]:
        f,base,scale,m=inputs(low[a:b],fine,mask,s)
        res.append(generate(model,f,base,scale,m,noises[a:b],STEPS)[:,0].cpu().numpy())
    return np.concatenate(res)


@torch.inference_mode()
def reg_samples(model, low, fine, mask, s):
    f,b,scale,m=inputs(np.asarray(low),fine,mask,s)
    return regress(model,f,b,scale,m)[:,0].cpu().numpy()


def residual_simulation(reg_model, corrected, beta_coarse, z_obs, mask, s, dx, dy, seed):
    """CFM-free conditional Gaussian residual comparator fitted only on held-out visible strips.

    Its regression centre uses the same beta samples as SIM-RF. No gap truth or
    other GEBCO groups are used to estimate the residual scale or covariance.
    """
    pseudo=mask.copy()
    pseudo[:,28:52]=False
    pseudo[:,204:228]=False
    hold=mask&~pseudo
    pred=reg_samples(reg_model,corrected,z_obs,pseudo,s)[0]
    residual=np.where(hold,z_obs-pred,0).astype(float)
    variance=float(np.mean(residual[hold]**2))
    scales=np.array([.65,1.5,3.,6.,12.,24.])
    lags=np.array([1,2,4,8,12,16])
    rs=[]; distances=[]; directions=[]
    for lag in lags:
        for axis, spacing in ((0,dy),(1,dx)):
            a,b=(residual[:-lag,:],residual[lag:,:]) if axis==0 else (residual[:,:-lag],residual[:,lag:])
            ma,mb=(hold[:-lag,:],hold[lag:,:]) if axis==0 else (hold[:,:-lag],hold[:,lag:])
            eligible=ma&mb
            if eligible.sum()>32:
                rs.append(float(np.mean(a[eligible]*b[eligible])/max(variance,1e-6)))
                distances.append(lag)
                directions.append(axis)
    # Positive mixture of stationary Gaussian covariances, separately in both directions.
    weights=[]
    effective=[]
    for axis in (0,1):
        idx=np.array(directions)==axis
        dist=np.array(distances)[idx]
        target=np.array(rs)[idx]
        matrix=np.exp(-dist[:,None]**2/(4*scales[None,:]**2))
        w,_=nnls(np.vstack((matrix,np.ones((1,len(scales)))*2)),np.r_[target,2.])
        w=w/max(w.sum(),1e-9)
        weights.append(w)
        effective.append(float(np.sqrt(np.sum(w*scales**2))))
    rg=np.random.default_rng(seed+319001+s)
    centers=reg_samples(reg_model,beta_coarse,z_obs,mask,s)
    centers=np.repeat(centers,NOISE_DRAWS,axis=0)
    taper=np.minimum(distance_transform_edt(~mask)/4.,1.)
    samples=[]
    for i in range(K):
        white=rg.standard_normal((256,256))
        # Mix pairwise separable Gaussian components; each separately rescaled.
        field=np.zeros_like(white)
        for j,w_y in enumerate(weights[0]):
            for k,w_x in enumerate(weights[1]):
                weight=w_y*w_x
                if weight<1e-5:
                    continue
                component=gaussian_filter(rg.standard_normal(white.shape),(scales[j],scales[k]),mode="reflect")
                component=component/max(component.std(),1e-9)
                field+=np.sqrt(weight)*component
        field*=math.sqrt(variance)/max(field.std(),1e-9)
        a=(centers[i]+field*taper).astype(np.float32)
        a[mask]=z_obs[mask]
        samples.append(a)
    return np.stack(samples), dict(visible_pseudo_gap_pixels=int(hold.sum()), residual_rms_m=math.sqrt(variance),
                                   scales_pixels=scales.tolist(), weights_y=weights[0].tolist(),
                                   weights_x=weights[1].tolist(), effective_scales_pixels=effective)


def metric_score(case, p):
    v=measure(case,p)
    interior=binary_erosion(case["q"]&~case["m"],iterations=8)
    truth=(case["z"]-gaussian_filter(case["z"],2))[interior].astype(float)
    detail=(p-gaussian_filter(p,2))[interior].astype(float)
    if truth.std()>0 and detail.std()>0:
        v.update(detail_std_ratio=float(detail.std()/truth.std()),
                 detail_correlation=float(np.corrcoef(detail,truth)[0,1]))
    return {k:float(x) for k,x in v.items() if x is not None and np.isfinite(x)}


def average_rows(rows):
    return {k:float(np.mean([r[k] for r in rows if k in r])) for k in set().union(*rows)}


def score_pairs(case):
    """Fixed, target-value-independent pairs and ridge events; masks only determine validity."""
    u=case["q"]&~case["m"]
    rng=np.random.default_rng(case["seed"]+390621)
    valid=np.flatnonzero(u)
    pairs=[]
    for axis in (0,1):
        for lag in (4,16,48):
            a,b=(u[:-lag,:],u[lag:,:]) if axis==0 else (u[:,:-lag],u[:,lag:])
            ys,xs=np.where(a&b)
            picks=rng.choice(len(ys),min(256,len(ys)),replace=False)
            ya,xa=ys[picks],xs[picks]
            yb,xb=(ya+lag,xa) if axis==0 else (ya,xa+lag)
            if len(picks):pairs.append((ya*256+xa,yb*256+xb))
    # A fixed profile event: prominence of a crest/valley >20m with its peak in middle third.
    lines=[j for j in range(8,256,16) if case["q"][j,79:177].all() and case["m"][j,79] and case["m"][j,176]]
    return valid,pairs,lines


def probability_scores(samples,case,scoring):
    valid,pairs,lines=scoring
    k=len(samples); z=case["z"].flatten().astype(float)
    x=samples.reshape(k,-1).astype(float)
    xv=x[:,valid]; zv=z[valid]
    es=float(np.sqrt(np.mean((xv-zv)**2,axis=1)).mean())
    if k>1:es-=float(pdist(xv,metric="euclidean").sum()/(k*k*np.sqrt(len(valid))))
    vs=[]
    for a,b in pairs:
        v=(np.sqrt(np.abs(x[:,a]-x[:,b])).mean(axis=0)-np.sqrt(np.abs(z[a]-z[b])))**2
        vs.append(float(v.mean()))
    events=[]; probabilities=[]; event_truth=[]
    for y in lines:
        def event(a):
            h=a[...,y,79:177]
            t=np.linspace(0.,1.,98)
            d=h-(h[...,0,None]*(1-t)+h[...,-1,None]*t)
            vals=[]
            for sign in (-1,1):
                v=sign*d[...,1:-1]
                j=v.argmax(-1)
                vals.append((j>=32)&(j<64)&(v.max(axis=-1)>20.))
            return vals
        for pred,truth in zip(event(samples),event(case["z"])):
            p=float(np.mean(pred)); t=float(truth)
            events.append((p-t)**2);probabilities.append(p);event_truth.append(t)
    lo,hi=np.quantile(xv,[.05,.95],axis=0)
    out=dict(energy_score_m=es,variogram_score=float(np.mean(vs)),
             raw_picp90=float(np.mean((lo<=zv)&(zv<=hi))),
             raw_mpiw90_m=float(np.mean(hi-lo)),
             interval_score90_m=float(np.mean((hi-lo)+20*np.maximum(lo-zv,0)+20*np.maximum(zv-hi,0))),
             event_count=len(events))
    if events:out["ridge_valley_brier"]=float(np.mean(events))
    return out


def variance_decomposition(samples, case):
    v=samples.reshape(BETA_DRAWS,NOISE_DRAWS,256,256).astype(np.float64)
    within=v.var(axis=1,ddof=1).mean(axis=0)
    between_raw=v.mean(axis=1).var(axis=0,ddof=1)
    # Independent noise replicates imply between-group variance includes E[within]/L.
    between=between_raw-within/NOISE_DRAWS
    u=case["q"]&~case["m"]
    a=float(within[u].mean()); b=float(between[u].mean())
    r=dict(conditional_variance_m2=a,between_means_raw_m2=float(between_raw[u].mean()),
           mismatch_variance_mc_corrected_m2=b,total_mc_corrected_m2=a+b,
           negative_pixel_fraction=float(np.mean(between[u]<0)),
           empirical_total_variance_m2=float(v.reshape(K,256,256).var(axis=0,ddof=1)[u].mean()))
    return r, within.astype(np.float32),between.astype(np.float32)


def run_case(case,s,scenario,flow,reg,out):
    z=case["z"]; m=case["m"]; q=case["q"]; r=case["row"]
    dx,dy=r["dx_m"],r["dy_m"]; seed=case["seed"]
    fine=np.where(m,z,np.nan).astype(np.float32)
    # Preserve exact existing torch block-average implementation for clean replay.
    clean=F.avg_pool2d(tensor(z)[None,None],s)[0,0].cpu().numpy()
    low,true_beta,true_field=construct(clean,s,dx,dy,seed,scenario)
    mu,cov,draws,audit=estimate(low,fine,m,s,dx,dy,seed)
    B,_,_=basis(s,dx,dy)
    corrected=(low-B@mu).astype(np.float32)
    beta_coarse=np.stack([(low-B@v).astype(np.float32) for v in draws])
    noise=[flow_noise(tensor(z)[None,None],torch.Generator(device="cuda").manual_seed(seed+10000*i),"iid") for i in range(K)]
    noises=torch.cat(noise)
    orig_flow=flow_samples(flow,low,fine,m,s,noises)
    orig_reg=reg_samples(reg,low,fine,m,s)
    if np.array_equal(corrected,low):
        corr_flow,corr_reg=orig_flow,orig_reg
    else:
        corr_flow=flow_samples(flow,corrected,fine,m,s,noises)
        corr_reg=reg_samples(reg,corrected,fine,m,s)
    if np.all(draws==mu[None,:]):
        sim=corr_flow
    else:
        sim=flow_samples(flow,np.repeat(beta_coarse,NOISE_DRAWS,axis=0),fine,m,s,noises)
    sim_reg,residual_audit=residual_simulation(reg,corrected,beta_coarse,fine,m,s,dx,dy,seed)
    all_samples=dict(zip(ARMS,(orig_flow,orig_reg,corr_reg,corr_flow,sim,sim_reg)))
    scoring=score_pairs(case)
    results={}
    for name,samples in all_samples.items():
        assert np.isfinite(samples).all() and np.array_equal(samples[:,m],np.broadcast_to(z[m],samples[:,m].shape)),name
        mean=samples.mean(axis=0);mean[m]=z[m]
        each=[metric_score(case,p) for p in samples]
        results[name]=dict(draws=len(samples),first=each[0],random_draw_average=average_rows(each),
                           mean=metric_score(case,mean),probability=probability_scores(samples,case,scoring))
        results[name]["native_coarse_rmse_to_clean_oracle_m"]=float(np.sqrt(np.mean((pool_np(mean,s)-clean)**2)))
        # All case samples are retained so proper scores and spatial metrics can be independently replayed.
    variances,within,between=variance_decomposition(sim,case)
    reg_var,reg_within,reg_between=variance_decomposition(sim_reg,case)
    # Exact all-zero beta covariance means there is no between-condition component; MC correction is noisy.
    if np.all(draws==draws[0]):
        variances["known_zero_mismatch_variance_m2"]=0.
        reg_var["known_zero_mismatch_variance_m2"]=0.
    hole_cells=pool_np(m.astype(float),s)==0
    bias_audit=dict(true_beta=true_beta.tolist(),raw_coarse_error_rms_m=float(np.sqrt(np.mean(true_field**2))),
                    corrected_coarse_error_rms_m=float(np.sqrt(np.mean((corrected-clean)**2))),
                    raw_hole_coarse_error_rms_m=float(np.sqrt(np.mean(true_field[hole_cells]**2))),
                    corrected_hole_coarse_error_rms_m=float(np.sqrt(np.mean((corrected-clean)[hole_cells]**2))))
    stem=f"x{s}_{r['id']}_{scenario}"
    # Atomic completion record; preserve prediction inputs and samples for development-only replay.
    path=out/"samples"/(stem+".npz")
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**all_samples,reference=z,quality=q,mask=m,coarse=low,corrected=corrected,
                        native_clean_oracle=clean,beta_draws=draws,variance_conditional=within,
                        variance_mismatch_mc_corrected=between,reg_variance_conditional=reg_within,
                        reg_variance_mismatch_mc_corrected=reg_between)
    tmp.replace(path)
    record=dict(id=r["id"],group=r["group_id"],factor=s,scenario=scenario,
                dx_m=float(dx),dy_m=float(dy),seed=seed,checkpoint_epoch=26,estimator=audit,
                bias_audit=bias_audit,regression_residual=residual_audit,arms=results,
                variance_decomposition_sim_rf=variances,variance_decomposition_regression=reg_var,
                prediction_file=str(path))
    json_save(out/"cases"/(stem+".json"),record)
    return record


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--factor",type=int,choices=[4,8],required=True)
    p.add_argument("--out",type=Path,default=ROOT)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    start=time.monotonic()
    (args.out/"cases").mkdir(parents=True,exist_ok=True)
    (args.out/"samples").mkdir(parents=True,exist_ok=True)
    (flow,reg),frozen=models()
    cases=list(dev_cases())
    assert [c["row"]["id"] for c in cases]==frozen["development_ids"]
    assert all(c["row"]["split"]=="dev" for c in cases)
    if args.smoke:cases=cases[:1]
    for i,case in enumerate(cases):
        for scenario in SCENARIOS:
            key=f"x{args.factor}_{case['row']['id']}_{scenario}"
            if not (args.out/"cases"/(key+".json")).exists():
                print("start",key,flush=True)
                record=run_case(case,args.factor,scenario,flow,reg,args.out)
                print("done",key,"mode",record["estimator"]["mode"],
                      "raw/corrected/SIM",*[round(record["arms"][a]["mean"]["rmse_m"],3)
                                             for a in ("original_cfm","corrected_cfm","sim_rf")],
                      f"elapsed={time.monotonic()-start:.1f}s",flush=True)
    print("complete",args.factor,len(cases),flush=True)


if __name__=="__main__":
    main()
