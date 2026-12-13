import sys
from pathlib import Path

import numpy as np
import torch

import learning.reliable_correctable_flow as R
from benchmark_eval import regsim, selected_draw
from learning.gebco_unet_flow import TerrainUNet
from matched_regression_modes import regression_step
from sr3_ddpm_modes import ddim_step
from temporal_update_eval import B, npz, read, save, sha

rank = int(sys.argv[1])
assert rank in (0, 1) and torch.cuda.device_count() == 1
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
E = Path("outputs/tgrs_temporal_extension_v2")
lock = read(E / "LOCK.json")
prior = read(B / "REGSIM_DEV_PRIOR.json")
steps = {"v231": R.soft_step, "matched": regression_step, "sr3_ddpm": ddim_step}
for seed, mm in lock["models"].items():
    models = {}
    for name, a in mm.items():
        f = a.get("path", a.get("checkpoint"))
        assert sha(f) == a["sha256"]
        ck = torch.load(f, map_location="cpu", weights_only=True)
        if name != "regression":
            assert ck["step"] == 67020
        model = (
            TerrainUNet(**ck["model_args"])
            if name == "regression"
            else R.CorrectableScaleUNet(ck["widths"])
        )
        model.load_state_dict(ck["model"])
        models[name] = model.cuda().to(memory_format=torch.channels_last).eval()
    out = E / "eval" / seed
    out.mkdir(parents=True, exist_ok=True)
    for r in lock["conditions"][rank::2]:
        p = Path(r["input"])
        d = np.load(p)
        f = out / p.name
        j = f.with_suffix(".json")
        assert sha(p) == r["input_sha256"]
        meta = dict(lock=sha(E / "LOCK.json"), script=sha(__file__), input=sha(p), seed=seed)
        if j.exists():
            assert read(j) == dict(**meta, pred=sha(f))
            continue
        z, q, m = d["reference"], d["quality"], d["mask"]
        sp = float(d["dx"]), float(d["dy"])
        pred = {}
        for prefix in ["", "modern_"]:
            co = d[prefix + "coarse"]
            ratio = r[prefix + "ratio"]
            args = (z, m, co, ratio, sp, r["seed"], True, True)
            for name in ["matched", "v231"] + (
                ["sr3_ddpm"] if not prefix and seed == "1127" else []
            ):
                R.soft_step = steps[name]
                pred[prefix + name], _ = selected_draw(
                    models[name], *args, K=1 if name == "matched" else 16
                )
            R.soft_step = steps["v231"]
            if not prefix and seed == "1127":
                _, pred["regression"], pred["difference_fusion"], _ = regsim(
                    models["regression"], z, q, m, co, ratio, True, True, r["seed"], prior
                )
        for k, x in pred.items():
            assert (
                x.shape == ((16 if k.endswith("v231") or k == "sr3_ddpm" else 1), *z.shape)
                and np.isfinite(x).all()
                and (x[:, m] == z[m]).all()
            ), (k, x.shape)
        npz(f, **pred)
        save(j, dict(**meta, pred=sha(f)))
        print(seed, p.name, flush=True)
