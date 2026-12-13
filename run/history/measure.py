import sys
from pathlib import Path

import numpy as np
import pandas as pd
from paths import PAIRED as Q
from paths import REPORTS as P
from scipy.ndimage import binary_erosion, label

from final_v231_eval import score
from temporal_update_eval import B, O, read, sha

P.mkdir(parents=True, exist_ok=True)
# The original run predates packaging. Check the producer and every artifact digest.
PRODUCERS = {
    sha(Path(__file__).with_name("infer.py")),
    "5f7f8ea86ae7cd57adf69d2347b0e3e4fe6be678feb6f6ef12d370beb63619d8",
}

E = Path("outputs/tgrs_temporal_extension_v2")
N = Path("outputs/tgrs_seed_repro_v1")
lock = read(E / "LOCK.json")
old = read(O / "TEMPORAL_LOCK.json")
lhash = sha(E / "LOCK.json")
assert sha(O / "TEMPORAL_LOCK.json") == lock["original_lock"]
K = pd.read_csv(E / "kriging.csv").set_index("input_sha256")
assert sha(B / "BENCH_CALIBRATION.json") == lock["calibration_sha"]
cal = read(B / "BENCH_CALIBRATION.json")["multipliers"]
seed = int(sys.argv[1])
assert seed in [1127, 2127, 3127]
if seed == 1127:
    sr3_calibration = read(Path("outputs/tgrs_fair_sr3_ddpm_v1/BENCH_CALIBRATION.json"))[
        "multipliers"
    ]
out = []
baselines = []


def depth_rmse(x, z, u):
    return np.sqrt(np.mean((x - z)[u].astype(float) ** 2))


def terrain(x, sp, v):
    gy, gx = np.gradient(x.astype(float), sp[1], sp[0], axis=(-2, -1))
    steep = (np.degrees(np.arctan(np.hypot(gy, gx))) > 5) & v

    def patch(a):
        labs, n = label(a, np.ones((3, 3)))
        return np.bincount(labs.ravel())[1:].max(initial=0)

    return 100 * steep[:, v].mean(), 100 * np.mean([patch(a) for a in steep]) / v.sum()


for c in old["conditions"] + lock["conditions"]:
    new = c["group"] in lock["dates"]
    f = Path(c["input"])
    assert sha(f) == c["input_sha256"]
    d = np.load(f)
    z = d["reference"]
    q = d["quality"].astype(bool)
    m = d["mask"].astype(bool)
    u = q & ~m
    v = binary_erosion(u)
    sp = float(d["dx"]), float(d["dy"])
    meta = dict(
        seed=seed,
        id=c["id"],
        group=c["group"],
        condition=c["condition"],
        subset="extra" if new else "initial",
    )
    if new:
        f2 = E / "eval" / str(seed) / f.name
        pred = np.load(f2)
        producer = read(f2.with_suffix(".json"))["script"]
        assert producer in PRODUCERS
        assert read(f2.with_suffix(".json")) == dict(
            lock=lhash, script=producer, input=sha(f), seed=str(seed), pred=sha(f2)
        )
        assert (
            sha(c["reference"]) == c["reference_sha256"]
            and sha(c["source"]["source_ascii"]) == c["source"]["source_sha256"]
            and sha(c["modern_path"]) == c["modern_sha"]
        )
    else:
        pred = np.load(O / "results" / f.name)
        b = np.load(B / "bench_test" / f.name)
        for key in ["reference", "quality", "mask"]:
            assert np.array_equal(d[key], b[key])
        assert np.array_equal(d["modern_coarse"], b["coarse"])

    if seed == 1127:
        base = dict(
            **meta,
            bg_depth=depth_rmse(d["coarse"], z, u),
            kriging=K.loc[c["input_sha256"], "rmse_m"],
        )
        for k in ["difference_fusion", "regression", "sr3_ddpm"]:
            x = pred[k]
            assert np.isfinite(x).all() and np.all(x[:, m] == z[m])
            base[k] = depth_rmse(x.mean(0), z, u)
        sr3_cal = sr3_calibration[c["condition"]]
        sc = score(pred["sr3_ddpm"], z, q, m, sp, c["seed"], cal=sr3_cal)
        base.update(sr3_coverage=100 * sc["cal_coverage"], sr3_width=sc["cal_width"])
        baselines.append(base)
    truth, tp = terrain(z[None], sp, v)
    for year in [2014, 2026]:
        if new:
            prefix = "" if year == 2014 else "modern_"
            r, a = pred[prefix + "matched"], pred[prefix + "v231"]
        elif year == 2014:
            if seed == 1127:
                r, a = (
                    np.load(O / "matched_regression_seed1127/results" / f.name)["predictions"],
                    pred["softparent_cfm"],
                )
            else:
                path = Q / str(seed)
                assert sha(path / f.name) == read(path / "receipt.json")["files"][f.name]
                h = np.load(path / f.name)
                r, a = h["reg"], h["cfm"]
        else:
            if seed == 1127:
                r, a = (
                    np.load(N / "matched_regression/bench_test" / f.name)["predictions"],
                    b["v231"],
                )
            else:
                r, a = [
                    np.load(folder / f"seed{seed}/bench_test" / f.name)["predictions"]
                    for folder in [N / "matched_regression", N]
                ]
        assert r.shape == (1, *z.shape) and a.shape == (16, *z.shape)
        for ar in [r, a]:
            assert np.isfinite(ar).all() and np.all(ar[:, m] == z[m])
        reg, rp = terrain(r, sp, v)
        flow, fp = terrain(a, sp, v)
        mean, mp = terrain(a.mean(0)[None], sp, v)
        metrics = dict(
            reg_depth=depth_rmse(r[0], z, u),
            flow_depth=depth_rmse(a.mean(0), z, u),
            reg_area=abs(reg - truth),
            flow_area=abs(flow - truth),
            map_area=abs(mean - truth),
            ref_pct=truth,
            reg_pct=reg,
            flow_pct=flow,
            map_pct=mean,
            reg_patch=abs(rp - tp),
            flow_patch=abs(fp - tp),
            map_patch=abs(mp - tp),
        )
        if seed == 1127:
            for key, ar in [("reg", r), ("flow", a)]:
                sc = score(ar, z, q, m, sp, c["seed"], cal=cal[c["condition"]]["v231"])
                assert abs(metrics[key + "_depth"] - sc["mean"]["rmse"]) < 1e-8
                metrics[key + "_vs"] = sc["probability"]["variogram_score"]
                metrics[key + "_es"] = sc["probability"]["energy_score_m"]
                if key == "flow":
                    for k in ["raw_coverage", "raw_width", "cal_coverage", "cal_width"]:
                        metrics[k] = sc[k] * (100 if "coverage" in k else 1)
        out.append(dict(**meta, year=year, **metrics))
df = pd.DataFrame(out)
ix = ["id", "group", "condition"]
keys = ["reg_depth", "flow_depth", "reg_area", "flow_area"]
assert len(df) == 120 and df.id.nunique() == 15 and not df.duplicated(ix + ["year"]).any()
df["depth_delta"] = df.flow_depth - df.reg_depth
df["area_delta"] = df.flow_area - df.reg_area
df.to_csv(P / f"pairs_{seed}.csv", index=False)
if seed == 1127:
    H = df[df.year == 2014].merge(pd.DataFrame(baselines), on=list(meta), validate="1:1")
    H.to_csv(P / "historical_controls.csv", index=False)
    print(
        H.groupby("condition")[
            [
                "difference_fusion",
                "kriging",
                "regression",
                "reg_depth",
                "sr3_ddpm",
                "flow_depth",
                "raw_coverage",
                "raw_width",
                "cal_coverage",
                "cal_width",
            ]
        ]
        .mean()
        .round(3)
        .to_string()
    )
for yr, t in df.groupby("year"):
    print(yr, t.groupby("group")[keys].mean().round(3).to_string())
    for group in ["none"] + list(t.group.unique()):
        s = t[t.group != group]
        a = s[keys].mean()
        print(
            group,
            *a.round(3),
            round((a.flow_depth / a.reg_depth - 1) * 100, 2),
            round(a.flow_area - a.reg_area, 3),
        )
