"""Draft2 evaluations on fixed historical cases and the original Euler development cohort."""
import argparse
import ast
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from temporal_update_eval import CONDS, DATES, O as TEMPORAL, read, save, sha

OUT = Path("outputs/tgrs_draft2_supplementary_v1")
ABLATION = Path("outputs/tgrs_paper_ablation_v1")
KRIGING_SOURCE = Path("../Paper-Polish/rewrite_audit/derive.py")
SETTINGS = [(steps, draws) for steps in (4, 8, 16, 32) for draws in (4, 16)]


def write_csv(path, rows):
    with path.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def original_kriging():
    from scipy.linalg import solve
    from scipy.optimize import least_squares
    from scipy.spatial.distance import cdist, pdist

    # The original file also writes manuscript figures at import time.
    # Reuse its unchanged kriging function without running its top-level report.
    module = ast.parse(KRIGING_SOURCE.read_text(), filename=str(KRIGING_SOURCE))
    function, = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "krige"]
    namespace = {"np": np, "solve": solve, "least_squares": least_squares, "cdist": cdist, "pdist": pdist}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(KRIGING_SOURCE), "exec"), namespace)
    return namespace["krige"]


def kriging():
    krige = original_kriging()
    lock_file = TEMPORAL / "TEMPORAL_LOCK.json"
    lock_hash = sha(lock_file)
    lock = read(lock_file)
    assert read(TEMPORAL / "COMPLETE.json") == {"conditions": 36, "known_exact": True, "lock_sha256": lock_hash}
    assert len(lock["conditions"]) == 36
    records = []
    for case in lock["conditions"]:
        assert sha(case["input"]) == case["input_sha256"]
        assert sha(case["reference_path"]) == case["reference_sha256"]
        assert sha(case["archived_mask_source"]) == case["archived_mask_sha256"]
        with np.load(case["input"]) as data:
            reference = data["reference"]
            quality, mask = data["quality"].astype(bool), data["mask"].astype(bool)
            missing = quality & ~mask
            assert mask.any() and missing.any() and np.all(quality[mask])
            estimate = krige(reference, quality, mask, data["coarse"], float(data["dx"]), float(data["dy"]))
            assert np.isfinite(estimate[quality]).all() and np.array_equal(estimate[mask], reference[mask])
            rmse = float(np.sqrt(np.mean((estimate[missing].astype(float) - reference[missing]) ** 2)))
        records.append({**{k: case[k] for k in ("id", "group", "condition", "input_sha256")}, "rmse_m": rmse})
        print(case["group"], case["id"], case["condition"], round(rmse, 3), flush=True)
    assert len({(r["id"], r["condition"]) for r in records}) == 36
    summary = []
    for group in ("ALL", *DATES):
        for condition in ("ALL", *CONDS):
            values = [r["rmse_m"] for r in records
                      if (group == "ALL" or r["group"] == group)
                      and (condition == "ALL" or r["condition"] == condition)]
            summary.append({"group": group, "condition": condition, "n": len(values), "rmse_m": float(np.mean(values))})
    write_csv(OUT / "KRIGING_CASES.csv", records)
    write_csv(OUT / "KRIGING_SUMMARY.csv", summary)
    save(OUT / "KRIGING_COMPLETE.json", {
        "conditions": len(records), "known_exact": True, "temporal_lock_sha256": lock_hash,
        "kriging_source_path": str(KRIGING_SOURCE), "kriging_source_sha256": sha(KRIGING_SOURCE),
        "aggregation": "equal window-mask weights, matching archived temporal table",
    })


def euler(rank):
    import torch
    from paper_ablation_gpu import CK, FINAL, CorrectableScaleUNet, dev_cases, generate
    from v231_matched_regression_report import functional

    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model_hash = sha(CK)
    assert model_hash == read(FINAL / "FINAL_LOCK.json")["model_sha256"]["v231"]
    checkpoint = torch.load(CK, map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 67020
    model = CorrectableScaleUNet(checkpoint["widths"]).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    rows = sorted(dev_cases(), key=lambda case: case["row"]["id"])
    assert len(rows) == len({r["row"]["group_id"] for r in rows}) == 22
    assert {r["row"]["split"] for r in rows} == {"dev"}
    archive = ABLATION / "gpu"
    assert {p.name for p in archive.glob("*_fusion8_soft32.npz")} == {
        f"{r['row']['id']}_fusion8_soft32.npz" for r in rows
    }
    records = []
    warmed = False
    for number in range(rank, len(rows), 2):
        case = rows[number]
        metadata = case["row"]
        path = archive / f"{metadata['id']}_fusion8_soft32.npz"
        with np.load(path) as old:
            for new_key, old_key in (("z", "reference"), ("m", "mask"), ("q", "quality")):
                assert np.array_equal(case[new_key], old[old_key])
            reference, mask, quality, coarse = (old[key] for key in ("reference", "mask", "quality", "coarse"))
            spacing = float(old["dx"]), float(old["dy"])
            assert spacing == (metadata["dx_m"], metadata["dy_m"])
            frozen_draws = old["draws"][:16]
        args = (model, reference, mask, coarse, spacing, 8.0, case["seed"], False)
        if not warmed:
            generate(*args, steps=4, K=4)
            warmed = True

        prefix = {}
        # Rotate configuration order across windows so one setting is not always measured first.
        offset = number % len(SETTINGS)
        for steps, draws in SETTINGS[offset:] + SETTINGS[:offset]:
            torch.cuda.synchronize()
            prediction, timing = generate(*args, steps=steps, K=draws)
            assert prediction.shape == (draws, *reference.shape) and np.isfinite(prediction).all()
            assert np.array_equal(prediction[:, mask], np.broadcast_to(reference[mask], (draws, int(mask.sum()))))
            if steps in prefix:
                assert np.array_equal(prefix.pop(steps), prediction[:4])
            else:
                prefix[steps] = prediction[:4].copy()
            if (steps, draws) == (32, 16):
                np.testing.assert_allclose(prediction, frozen_draws, rtol=0, atol=0.001)
            valid = quality & ~mask
            delta = (prediction.mean(0) - reference)[valid].astype(float)
            morphology = functional(prediction, reference, mask, quality, *spacing)
            assert morphology is not None
            record = {
                "id": metadata["id"], "group": metadata["group_id"], "steps_per_level": steps, "draws": draws,
                "rmse_m": float(np.sqrt(np.mean(delta**2))),
                "steep_area_error_pp": float(abs(morphology["steep_pct"].mean() - morphology["truth_steep_pct"])),
                "seconds_per_window": timing["ms_per_draw"] * draws / 1000, "rank": rank,
            }
            records.append({**record, "archived_input_sha256": sha(path)})
            print(metadata["id"], steps, draws, round(record["rmse_m"], 3), flush=True)
        assert not prefix
    save(OUT / f"EULER_RANK{rank}.json", {
        "cases": records, "rank": rank, "checkpoint_sha256": model_hash, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "source_sha256": sha(Path(__file__)),
        "timing": "warmed one-GPU per-window sampler latency including device-to-host output, excluding data loading and scoring",
    })


def report():
    shards = [read(OUT / f"EULER_RANK{i}.json") for i in (0, 1)]
    cases = [case for shard in shards for case in shard["cases"]]
    assert len({s["checkpoint_sha256"] for s in shards}) == len({s["source_sha256"] for s in shards}) == 1
    assert len(cases) == len({(x["id"], x["steps_per_level"], x["draws"]) for x in cases}) == 176
    assert {r["rank"] for r in cases} == {0, 1} and Counter(r["rank"] for r in cases) == {0: 88, 1: 88}
    assert len({r["group"] for r in cases}) == 22
    summary = []
    for steps, draws in SETTINGS:
        subset = [r for r in cases if (r["steps_per_level"], r["draws"]) == (steps, draws)]
        assert len({r["group"] for r in subset}) == len(subset) == 22
        line = {"steps_per_level": steps, "draws": draws, "groups": len(subset)}
        for metric in ("rmse_m", "steep_area_error_pp", "seconds_per_window"):
            values = [r[metric] for r in subset]
            assert all(math.isfinite(v) for v in values)
            line[metric] = float(np.mean(values))
        line["median_seconds_per_window"] = float(np.median([r["seconds_per_window"] for r in subset]))
        summary.append(line)
    write_csv(OUT / "EULER_CASES.csv", cases)
    write_csv(OUT / "EULER_SUMMARY.csv", summary)
    save(OUT / "EULER_COMPLETE.json", {
        "cases": len(cases), "groups": 22, "configurations": 8, "known_exact": True,
        "checkpoint_sha256": shards[0]["checkpoint_sha256"], "gpu": shards[0]["gpu"], "timing": shards[0]["timing"],
        "fixed_32_step_K16_archived_tolerance_m": 0.001,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("kriging", "euler", "report"))
    parser.add_argument("--rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.action == "euler":
        if args.rank is None:
            parser.error("euler requires --rank")
        euler(args.rank)
    else:
        {"kriging": kriging, "report": report}[args.action]()
