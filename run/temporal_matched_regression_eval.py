"""Evaluate the fixed seed1127 matched regression on the archived GEBCO 2014 cases."""

import argparse
import csv
from pathlib import Path

import numpy as np

from temporal_update_eval import B, CONDS, DATES, O, npz, read, save, sha

OUT = O / "matched_regression_seed1127"
MODEL_DIR = Path("outputs/tgrs_seed_repro_v1/matched_regression")
TEMPORAL_LOCK = O / "TEMPORAL_LOCK.json"
PROTOCOL = "GEBCO 2014 archival fusion, fixed seed1127, regression K1, archived CFM K16"


def locked_setup():
    lock = read(TEMPORAL_LOCK)
    lock_hash = sha(TEMPORAL_LOCK)
    assert read(O / "COMPLETE.json") == {
        "conditions": 36, "known_exact": True, "lock_sha256": lock_hash
    }
    assert lock["product"] == "GEBCO_2014 30 arc-second, version 20150318"
    assert lock["draws"] == 16 and lock["steps_per_stage"] == 32
    assert sha(B / "benchmark/BENCHMARK_LOCK.json") == lock["benchmark_lock_sha256"]
    assert sha(B / "benchmark/MASK_PROTOCOL.json") == lock["mask_protocol_sha256"]
    assert sha(O / "historical_source/GEBCO_2014.das") == lock["version_metadata_sha256"]
    rows = lock["conditions"]
    assert len(rows) == 36 and len({(r["id"], r["condition"]) for r in rows}) == 36
    assert {r["group"] for r in rows} == set(DATES)
    assert len({r["id"] for r in rows}) == 9
    for window_id in {r["id"] for r in rows}:
        assert {r["condition"] for r in rows if r["id"] == window_id} == set(CONDS)

    cfm = lock["models"]["v231"]
    model = read(MODEL_DIR / "MODEL_LOCK.json")
    train = read(MODEL_DIR / "train/protocol.json")
    assert (MODEL_DIR / "EVAL_COMPLETE.txt").is_file()
    assert train["seed"] == train["matched_original_protocol"]["seed"] == 1127
    assert train["params"] == 39202945 and model["step"] == train["stop_step"] == 67020
    assert sha(cfm["path"]) == cfm["sha256"] == model["original_frozen_sha256"]
    assert sha(model["checkpoint"]) == model["sha256"]
    return rows, {
        "protocol": PROTOCOL, "temporal_lock_sha256": lock_hash,
        "regression_model": model, "archived_cfm_model": cfm,
        "eval_source_sha256": sha(Path(__file__)),
    }


def archive_paths(row):
    name = f"{row['id']}_{row['condition']}"
    return OUT / "results" / f"{name}.npz", O / "results" / f"{name}.npz"


def receipt(row, provenance, archived):
    assert sha(row["input"]) == row["input_sha256"]
    summary = read(archived.with_suffix(".json"))
    assert all(summary[key] == row[key] for key in ("id", "group", "condition", "ratio", "input_sha256"))
    assert summary["scores"]["softparent_cfm"]["known_exact"]
    return {
        **{key: row[key] for key in ("id", "group", "condition", "missing", "input_sha256")},
        "model_sha256": provenance["regression_model"]["sha256"],
        "eval_source_sha256": provenance["eval_source_sha256"],
        "archived_npz_sha256": sha(archived),
        "archived_json_sha256": sha(archived.with_suffix(".json")),
    }


def evaluate(rank):
    import torch
    from benchmark_eval import selected_draw
    from final_v231_eval import score
    from learning.reliable_correctable_flow import CorrectableScaleUNet
    from matched_regression_modes import install

    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    rows, provenance = locked_setup()
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(provenance["regression_model"]["checkpoint"], map_location="cpu", weights_only=True)
    assert checkpoint["step"] == 67020
    model = CorrectableScaleUNet(checkpoint["widths"]).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(checkpoint["model"])
    assert sum(p.numel() for p in model.parameters()) == 39202945
    install()
    for row in rows[rank::2]:
        output, archived = archive_paths(row)
        metadata = receipt(row, provenance, archived)
        if output.exists() and output.with_suffix(".json").exists():
            existing = read(output.with_suffix(".json"))
            assert all(existing[key] == value for key, value in metadata.items())
            assert sha(output) == existing["prediction_sha256"]
            continue
        assert sha(row["reference_path"]) == row["reference_sha256"]
        assert sha(row["archived_mask_source"]) == row["archived_mask_sha256"]
        assert sha(row["source"]["source_ascii"]) == row["source"]["source_sha256"]
        with np.load(row["input"]) as data, np.load(archived) as old:
            for key in ("reference", "quality", "mask", "coarse"):
                assert np.array_equal(data[key], old[key])
            reference, quality, mask, coarse = (data[k] for k in ("reference", "quality", "mask", "coarse"))
            spacing = (float(data["dx"]), float(data["dy"]))
            predictions, seconds = selected_draw(
                model, reference, mask, coarse, row["ratio"], spacing, row["seed"], True, True, K=1
            )
            assert predictions.shape == (1, *reference.shape)
            scores = score(predictions, reference, quality, mask, spacing, row["seed"])
        npz(output, predictions=predictions)
        save(output.with_suffix(".json"), {
            **metadata, "scores": scores, "rank": rank, "seconds": seconds, "prediction_sha256": sha(output),
        })
        print(row["group"], row["id"], row["condition"], f"RMSE={scores['mean']['rmse']:.3f}", flush=True)
    save(OUT / f"rank{rank}_complete.json", {"rank": rank, "conditions": len(rows[rank::2]), **provenance})


def report():
    from v231_matched_regression_report import functional

    rows, provenance = locked_setup()
    for rank in (0, 1):
        assert read(OUT / f"rank{rank}_complete.json") == {"rank": rank, "conditions": 18, **provenance}

    cases = []
    for row in rows:
        output, archived = archive_paths(row)
        expected = receipt(row, provenance, archived)
        new = read(output.with_suffix(".json"))
        assert all(new[key] == value for key, value in expected.items())
        assert sha(output) == new["prediction_sha256"]
        reg = new["scores"]
        cfm = read(archived.with_suffix(".json"))["scores"]["softparent_cfm"]
        assert reg["known_exact"] and cfm["known_exact"] and reg["draws"] == 1 and cfm["draws"] == 16
        with np.load(row["input"]) as data, np.load(archived) as old, np.load(output) as result:
            reference = data["reference"]
            mask, quality = data["mask"].astype(bool), data["quality"].astype(bool)
            spacing = (float(data["dx"]), float(data["dy"]))
            r, c = result["predictions"], old["softparent_cfm"]
            for predictions, draws in ((r, 1), (c, 16)):
                assert predictions.shape == (draws, *reference.shape) and np.isfinite(predictions).all()
                assert np.array_equal(predictions[:, mask], np.broadcast_to(reference[mask], (draws, mask.sum())))
            rf = functional(r, reference, mask, quality, *spacing)
            cf = functional(c, reference, mask, quality, *spacing)
            assert rf is not None and cf is not None
        pair = {
            "rmse_m": (reg["mean"]["rmse"], cfm["mean"]["rmse"]),
            "normal_deg": (reg["mean"]["normal_deg"], cfm["mean"]["normal_deg"]),
            "hf_ratio": (reg["first"]["hf_ratio"], cfm["first"]["hf_ratio"]),
            "hf_corr": (reg["first"]["hf_corr"], cfm["first"]["hf_corr"]),
            "steep_area_error_pp": (
                float(abs(rf["steep_pct"].mean() - rf["truth_steep_pct"])),
                float(abs(cf["steep_pct"].mean() - cf["truth_steep_pct"])),
            ),
            "vs": (reg["probability"]["variogram_score"], cfm["probability"]["variogram_score"]),
            "es_m": (reg["probability"]["energy_score_m"], cfm["probability"]["energy_score_m"]),
        }
        case = {key: row[key] for key in ("id", "group", "condition", "missing")}
        for metric, (a, b) in pair.items():
            case[f"reg_{metric}"] = a
            case[f"cfm_{metric}"] = b
            case[f"delta_{metric}"] = a - b if a is not None and b is not None else None
        cases.append(case)
    assert len(cases) == 36

    summary = []
    for group in ("ALL", *DATES):
        for condition in ("ALL", *CONDS):
            subset = [r for r in cases if (group == "ALL" or r["group"] == group)
                      and (condition == "ALL" or r["condition"] == condition)]
            line = {"group": group, "condition": condition, "n": len(subset)}
            for metric in pair:
                valid = [r for r in subset if r[f"delta_{metric}"] is not None]
                line[f"n_{metric}"] = len(valid)
                for prefix in ("reg", "cfm", "delta"):
                    key = f"{prefix}_{metric}"
                    line[key] = float(np.mean([r[key] for r in valid])) if valid else None
            line["reg_rmse_wins"] = sum(r["delta_rmse_m"] < 0 for r in subset)
            line["cfm_rmse_wins"] = sum(r["delta_rmse_m"] > 0 for r in subset)
            summary.append(line)
    for filename, records in (("CASES.csv", cases), ("SUMMARY.csv", summary)):
        with (OUT / filename).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    save(OUT / "SUMMARY.json", {"provenance": provenance, "summary": summary, "cases": cases})
    lines = [
        "# GEBCO 2014 retrospective update with matched regression",
        "",
        "Fixed seed1127 weights and all 36 archived conditions (three cruises, nine windows, four nested masks).",
        "RMSE uses withheld cells. Each row averages its window–mask conditions equally.",
        "Paired differences are matched regression minus the archived SoftParent-CFM K16 mean estimate.",
        "",
        "| Cruise | Mask | n | Regression RMSE (m) | CFM RMSE (m) | Paired delta (m) | Regression wins | CFM wins |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for x in summary:
        lines.append(
            f"| {x['group']} | {x['condition']} | {x['n']} | {x['reg_rmse_m']:.3f} | {x['cfm_rmse_m']:.3f} | "
            f"{x['delta_rmse_m']:+.3f} | {x['reg_rmse_wins']} | {x['cfm_rmse_wins']} |"
        )
    lines.extend([
        "", "The CSV includes first-realization high-frequency metrics, normal error, steep-area error, VS and ES.",
        "CFM steep-area estimates average the fractions of pixels above 5 degrees over K16 realizations.",
        "The deterministic prediction is scored as a point mass for VS and ES.",
        "Masks share windows and windows share cruises. The GEBCO 2014 source predates the reference survey acquisitions.",
        "This is a retrospective evaluation with the original observed-only datum offset.",
    ])
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    save(OUT / "COMPLETE.json", {"conditions": 36, "known_exact": True, **provenance})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("evaluate", "report"))
    parser.add_argument("--rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.action == "evaluate":
        if args.rank is None:
            parser.error("evaluate requires --rank")
        evaluate(args.rank)
    else:
        report()
