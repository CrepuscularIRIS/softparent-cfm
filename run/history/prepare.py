from pathlib import Path

import numpy as np

import temporal_update_eval as t
from benchmark_eval import MASKS, SPECS, mask_for
from draft2_supplementary_eval import KRIGING_SOURCE
from temporal_matched_regression_eval import locked_setup
from temporal_update_eval import B, F, O, npz, read, save, sha

E = Path("outputs/tgrs_temporal_extension_v2")
for folder in ("inputs", "historical_source"):
    (E / folder).mkdir(parents=True, exist_ok=True)
N = Path("outputs/tgrs_seed_repro_v1")
dates = {
    "PD19TT02": ["2019-05-28", "2019-06-06"],
    "PD20JT01": ["2020-07-28", "2020-07-29"],
    "PD18PR03": ["2018-12-14", "2018-12-18"],
}
for k, v in dates.items():
    v.append(f"https://www.ngdc.noaa.gov/ships/pressure_drop/{k}_mb.html")
rows, prov = locked_setup()
lock = read(O / "TEMPORAL_LOCK.json")
protocol = read(B / "benchmark/MASK_PROTOCOL.json")
assert protocol["conditions"] == list(map(list, SPECS))
for c in rows:
    d = np.load(c["input"])
    assert np.array_equal(
        mask_for(d["mask"].shape, int(c["condition"][4:6]) / 100, "nested", c["seed"])
        & d["quality"],
        d["mask"],
    )
t.O = E
cases = (
    read(F / "data/FINAL_CASES.json")["external"]
    + read(F / "data/EXTERNAL_STRICT_CASES.json")["cases"]
)
assert len(cases) == 6 and set(c["id"] for c in cases).isdisjoint(c["id"] for c in rows)
assert set(c["source"] for c in cases) == set(dates)
out = []
for c in cases:
    assert sha(c["path"]) == c["sha256"]
    v = np.load(c["path"])
    z = v["z"]
    q = v["q"].astype(bool)
    assert q.all() and np.isfinite(z).all()
    old, ratio, src = t.historical(c, v)
    modern_path = F / "data" / (c["id"] + "_actual_coarse.npz")
    modern = np.load(modern_path)
    new = modern["coarse"]
    rr = float(modern["ratio"])
    assert np.isclose(ratio, 2 * rr) and np.isfinite(new).all()
    prev = q
    for cond, miss, mode, *_ in SPECS[:4]:
        m = mask_for(z.shape, miss, mode, c["seed"]) & q
        assert m.sum() == round(q.size * (1 - miss)) and (prev[m]).all()
        prev = m
        offsets = [float((z - a)[m].mean()) for a in [old, new]]
        path = E / "inputs" / (c["id"] + "_" + cond + ".npz")
        if not path.exists():
            npz(
                path,
                reference=z,
                quality=q,
                mask=m,
                coarse=old + offsets[0],
                modern_coarse=new + offsets[1],
                dx=v["dx"],
                dy=v["dy"],
            )
        d = np.load(path)
        for key, val in zip(
            ["reference", "quality", "mask", "coarse", "modern_coarse"],
            [z, q, m, old + offsets[0], new + offsets[1]],
            strict=True,
        ):
            assert np.array_equal(d[key], val)
        out.append(
            dict(
                id=c["id"],
                group=c["source"],
                seed=c["seed"],
                condition=cond,
                donor=protocol["donor_pool"][c["seed"] % 3],
                ratio=ratio,
                modern_ratio=rr,
                input=str(path),
                input_sha256=sha(path),
                source=src,
                modern_path=str(modern_path),
                modern_sha=sha(modern_path),
                reference=c["path"],
                reference_sha256=c["sha256"],
                offsets=offsets,
            )
        )
models = {}
for seed in [1127, 2127, 3127]:
    if seed == 1127:
        ms = dict(lock["models"])
        ms["matched"] = prov["regression_model"]
    else:
        ms = {
            k: read(p / f"seed{seed}/MODEL_LOCK.json")
            for k, p in [("v231", N), ("matched", N / "matched_regression")]
        }
    for a in ms.values():
        assert sha(a.get("path", a.get("checkpoint"))) == a["sha256"]
        if "step" in a:
            assert (
                a["step"] == 67020
                and a["original_frozen_sha256"] == prov["archived_cfm_model"]["sha256"]
            )
    models[str(seed)] = ms
meta = dict(
    scope="All six existing transfer windows, paired backgrounds, identical nested masks. "
    "No retraining or case selection.",
    dates=dates,
    original_lock=prov["temporal_lock_sha256"],
    version=lock["product"],
    mask_rule=lock["mask_protocol_sha256"],
    donor_hashes={key: sha(MASKS / (key + ".npy")) for key in protocol["donor_pool"]},
    models=models,
    conditions=out,
    kriging_sha=sha(KRIGING_SOURCE),
    calibration_sha=sha(B / "BENCH_CALIBRATION.json"),
    prepare_sha=sha(__file__),
)
dest = E / "LOCK.json"
if dest.exists():
    assert meta == read(dest)
else:
    save(dest, meta)
print("Locked", len(out), sha(dest))
