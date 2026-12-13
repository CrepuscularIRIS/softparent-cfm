import json
import sys
from pathlib import Path

import numpy as np
import torch
from paths import PAIRED

import learning.reliable_correctable_flow as R
from benchmark_eval import selected_draw
from matched_regression_modes import regression_step
from temporal_matched_regression_eval import archive_paths, locked_setup, read, receipt, sha

seed = int(sys.argv[1])
assert seed in (2127, 3127)
out = PAIRED / str(seed)
out.mkdir(parents=True, exist_ok=True)
rows, prov = locked_setup()
root = Path("outputs/tgrs_seed_repro_v1")
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
step = R.soft_step
models = {}
stamps = {}
for name, folder in [("reg", root / "matched_regression"), ("cfm", root)]:
    folder = folder / ("seed" + str(seed))
    meta = read(folder / "MODEL_LOCK.json")
    assert meta["original_frozen_sha256"] == prov["archived_cfm_model"]["sha256"]
    assert (
        sha(meta["checkpoint"]) == meta["sha256"]
        and read(folder / "train/protocol.json")["seed"] == seed
    )
    ck = torch.load(meta["checkpoint"], map_location="cpu", weights_only=True)
    assert ck["step"] == meta["step"] == 67020
    model = R.CorrectableScaleUNet(ck["widths"]).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(ck["model"])
    models[name] = model
    stamps[name] = meta
print("verified frozen weights", seed, flush=True)
files = {}
for i, j in enumerate(rows):
    p = Path(j["input"])
    f = out / p.name
    receipt(j, prov, archive_paths(j)[1])
    d = np.load(p)
    z = d["reference"]
    m = d["mask"].astype(bool)
    args = z, m, d["coarse"], j["ratio"], (float(d["dx"]), float(d["dy"])), j["seed"], True, True
    if not f.exists():
        predictions = {}
        for name, n in [("reg", 1), ("cfm", 16)]:
            R.soft_step = step if name == "cfm" else regression_step
            x, sec = selected_draw(models[name], *args, K=n)
            assert np.isfinite(x).all() and x.shape == (n, *z.shape) and (x[:, m] == z[m]).all()
            predictions[name] = x
        np.savez_compressed(f, **predictions)
    files[f.name] = sha(f)
    print(i + 1, p.name, flush=True)
(out / "receipt.json").write_text(
    json.dumps(
        dict(
            seed=seed,
            weights=stamps,
            inputs=prov["temporal_lock_sha256"],
            files=files,
            script=sha(__file__),
        ),
        indent=2,
    )
)
