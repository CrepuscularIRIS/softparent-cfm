from pathlib import Path

import numpy as np
import pandas as pd

from draft2_supplementary_eval import KRIGING_SOURCE, OUT, original_kriging, read, sha

E = Path("outputs/tgrs_temporal_extension_v2")
lock = read(E / "LOCK.json")
orig = read(OUT / "KRIGING_COMPLETE.json")
assert lock["kriging_sha"] == sha(KRIGING_SOURCE) == orig["kriging_source_sha256"]
krige = original_kriging()
records = []
for c in lock["conditions"]:
    d = np.load(c["input"])
    assert sha(c["input"]) == c["input_sha256"]
    z, q, m = d["reference"], d["quality"], d["mask"]
    u = q & ~m
    pred = krige(z, q, m, d["coarse"], float(d["dx"]), float(d["dy"]))
    assert np.array_equal(pred[m], z[m]) and np.isfinite(pred).all()
    records.append(
        {
            **{k: c[k] for k in ["id", "group", "condition", "input_sha256"]},
            "rmse_m": np.sqrt(np.mean((pred[u].astype(float) - z[u]) ** 2)),
        }
    )
    print(c["id"], records[-1]["rmse_m"])
combined = pd.concat(
    [pd.read_csv(OUT / "KRIGING_CASES.csv"), pd.DataFrame(records)], ignore_index=True
)
assert len(combined) == 60 and combined.input_sha256.nunique() == 60
combined.to_csv(E / "kriging.csv", index=False)
