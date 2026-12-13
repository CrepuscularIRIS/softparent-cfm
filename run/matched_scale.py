"""Fixed endpoint, post-hoc matched arms; only archived GEBCO fusion8 inputs and seeds."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from learning import reliable_correctable_flow as R
from p0_modes import direct_sample, hard_step

ROOT = Path("outputs/tgrs_benchmark_p0_v1")
dst = ROOT / "matched_scale"
dst.mkdir(exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def energy(e, u):
    def low(n):
        return (
            e.reshape(e.shape[0] // n, n, e.shape[1] // n, n).mean((1, 3)).repeat(n, 0).repeat(n, 1)
        )

    a, b, c = low(8), low(4), low(2)
    u = u.reshape(u.shape[0] // 8, 8, u.shape[1] // 8, 8).all((1, 3)).repeat(8, 0).repeat(8, 1)
    v = [float(np.mean(x[u] ** 2)) for x in (a, b - a, c - b, e - c)]
    assert np.isclose(sum(v), np.mean(e[u] ** 2))
    return v


torch.set_grad_enabled(False)
orig = R.soft_step
for arm in ["direct", "hard"]:
    p = ROOT / arm / "node075/ema.pt"
    ck = torch.load(p, map_location="cpu", weights_only=True)
    assert ck["step"] == 67020
    model = R.CorrectableScaleUNet(tuple(ck["widths"])).cuda().eval()
    model.load_state_dict(ck["model"])
    del ck
    R.soft_step = hard_step if arm == "hard" else orig
    fn = direct_sample if arm == "direct" else R.correctable_sample
    for q in sorted((ROOT / "old_test").glob("*fusion8.npz")):
        j = json.load(open(q.with_suffix(".json")))
        if j["source"] != "GEBCO2026":
            continue
        f = dst / (arm + "_" + j["id"] + ".json")
        if f.exists():
            continue
        with np.load(q) as a:
            z = a["reference"]
            u = a["quality"] & ~a["mask"]
            m = torch.as_tensor(a["mask"], device="cuda")[None, None]
            y = torch.as_tensor(z, device="cuda")[None, None]
            c = torch.as_tensor(a["coarse"], device="cuda")[None, None]
            fine = torch.where(m, y, 0.0)
            s = torch.tensor([[float(a["dx"]), float(a["dy"])]], device="cuda")
            samples = []
            for i in range(0, 16, 4):

                def ex(x):
                    return x.expand(4, -1, -1, -1)

                g = [
                    torch.Generator(device="cuda").manual_seed(j["seed"] + 10000 * k)
                    for k in range(i, i + 4)
                ]
                pred, _ = fn(
                    model,
                    ex(c),
                    ex(fine),
                    ex(m),
                    s.expand(4, -1),
                    g,
                    8,
                    actual_ratio=8,
                    steps=32,
                    coarse_present=True,
                    coarse_uncertain=False,
                )
                samples.append(pred[:, 0].cpu().numpy())
            x = np.concatenate(samples)
            assert np.isfinite(x).all() and np.array_equal(
                x[:, a["mask"]], np.broadcast_to(z[a["mask"]], x[:, a["mask"]].shape)
            )
            ep = energy(x.mean(0).astype(float) - z, u)
            ef = energy(a["v231"].mean(0).astype(float) - z, u)
            f.write_text(
                json.dumps(
                    dict(
                        id=j["id"],
                        group=j["group"],
                        arm=arm,
                        energy=ep,
                        soft=ef,
                        rmse=float(np.sqrt(np.mean((x.mean(0)[u] - z[u]) ** 2))),
                        input_sha256=hashlib.file_digest(q.open("rb"), "sha256").hexdigest(),
                        checkpoint_sha256=hashlib.file_digest(p.open("rb"), "sha256").hexdigest(),
                    ),
                    indent=2,
                )
            )
            print(arm, j["id"], ep, flush=True)
    del model
    torch.cuda.empty_cache()
