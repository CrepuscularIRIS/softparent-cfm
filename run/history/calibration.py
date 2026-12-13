"""Recompute calibration diagnostics with the archived seed 1127."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from paths import REPORTS as D

H = D
ROOT = Path("outputs")
B = ROOT / "tgrs_benchmark_p0_v1"
T = ROOT / "tgrs_temporal_update_v1"
E = ROOT / "tgrs_temporal_extension_v2"


def rd(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prep(d, x, spacing):
    u = d["quality"].astype(bool) & ~d["mask"].astype(bool)
    assert x.shape == (16, *u.shape)
    lo, hi = np.quantile(x, [0.05, 0.95], axis=0)[:, u]
    z = d["reference"][u]
    sd = x.std(0, ddof=1)[u]
    distance = np.maximum(0, np.maximum(lo - z, z - hi))
    return (
        distance,
        hi - lo,
        np.maximum(sd, 10),
        np.maximum(sd, 0.1 * np.sqrt(float(spacing["dx"]) * float(spacing["dy"]))),
    )


h = pd.read_csv(H / "historical_controls.csv")
new = rd(E / "LOCK.json")
assert new["calibration_sha"] == sha(B / "BENCH_CALIBRATION.json")
cal = rd(B / "BENCH_CALIBRATION.json")["multipliers"]
records = []
scores = []
for c, group in h.groupby("condition"):
    qs = []
    for p in sorted((B / "bench_cal").glob("*_" + c + ".npz")):
        d = np.load(p)
        dist, w, s, f = prep(d, d["v231"], d)
        q, r = [np.quantile(dist / v, 0.9, method="higher") for v in [s, f]]
        qs.append((q, r))
        scores.append(dict(rate=c, group=p.name.split("_")[0], fixed=q, relative=r))
    assert len(qs) == 9
    full, rel = np.max(qs, axis=0)
    reduced = sorted(v[0] for v in qs)[-2]
    np.testing.assert_allclose(full, cal[c]["v231"], atol=1e-7)
    for row in group.itertuples():
        name = f"{row.id}_{c}.npz"
        if row.subset == "initial":
            d = np.load(T / "results" / name)
            x = d["softparent_cfm"]
            spacing = np.load(B / "bench_test" / name)
        else:
            d = np.load(E / "inputs" / name)
            spacing = d
            p = E / "eval/1127" / name
            assert sha(p) == rd(p.with_suffix(".json"))["pred"]
            x = np.load(p)["v231"]
        dist, w, s, f = prep(d, x, spacing)
        for mode, k, a in [("full", full, s), ("omit_max", reduced, s), ("relative", rel, f)]:
            cov = 100 * np.mean(dist <= k * a)
            width = np.mean(w + 2 * k * a)
            if mode == "full":
                np.testing.assert_allclose(
                    [cov, width], [row.cal_coverage, row.cal_width], atol=0.0001
                )

            records.append(
                dict(
                    group=row.group,
                    id=row.id,
                    condition=c,
                    mode=mode,
                    multiplier=k,
                    coverage=cov,
                    width=width,
                    passes=int(cov >= 90),
                )
            )
a = pd.DataFrame(records)
assert len(a) == 180
a.to_csv(D / "interval_windows.csv", index=False)
pd.DataFrame(scores).to_csv(D / "calibration_scores.csv", index=False)
agg = a.groupby(["condition", "mode"]).agg(
    q=("multiplier", "mean"),
    cov=("coverage", "mean"),
    width=("width", "mean"),
    windows90=("passes", "sum"),
)
agg.to_csv(D / "interval_table.csv")
print(agg.round(3).to_string())
