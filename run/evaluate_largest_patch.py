"""Slope area, cellwise Brier score and largest steep patch on the GEBCO eightfold fusion groups.

Zero-training evaluation on archived draws. It produces all columns of the slope-exceedance
table and checks itself against that table's steep-area column, which confirms slope and mask
conventions.

Run from the release root after the benchmark, matched-regression and SR3-DDPM evaluations:

    python run/evaluate_largest_patch.py --out outputs/tgrs_benchmark_p0_v1/patch_metric.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, label

logger = logging.getLogger(__name__)

FLOW_DIR = Path("outputs/tgrs_benchmark_p0_v1/old_test")
MATCHED_DIR = Path("outputs/tgrs_seed_repro_v1/matched_regression/old_test")
SR3_DIR = Path("outputs/tgrs_fair_sr3_ddpm_v1/old_test")
DEFAULT_OUT = Path("outputs/tgrs_benchmark_p0_v1/patch_metric.csv")
CASE_GLOB = "*_fusion8.npz"
GEBCO_SOURCE = "GEBCO2026"
N_GROUPS = 15
SLOPE_DEGREES = (5.0, 10.0, 15.0)
EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
# Steep-area MAE (pp) at 5 degrees reported in the table; the run stops if its value differs.
TABLE_AREA_MAE_5DEG = {
    "Matched reg.": 6.19,
    "Flow mean map": 6.14,
    "Correlated reg.": 6.67,
    "SR3-DDPM": 1.50,
    "Flow ensemble": 1.71,
}
AREA_TOLERANCE = 0.006


def steep(x: np.ndarray, dy: float, dx: float, degrees: float) -> np.ndarray:
    """Boolean steep mask from centered differences in metres."""
    gy, gx = np.gradient(x.astype(np.float64), dy, dx, axis=(-2, -1))
    return np.degrees(np.arctan(np.hypot(gy, gx))) > degrees


def steep_fraction(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Steep cells as a percentage of the valid cells, per surface."""
    return (x & valid).sum(axis=(-2, -1)) / valid.sum() * 100.0


def largest_patch(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Largest eight-connected steep region as a percentage of valid cells, per surface."""
    sizes = []
    for surface in x:
        components, n = label(surface & valid, structure=EIGHT_CONNECTED)
        counts = np.bincount(components.ravel())[1:]
        sizes.append(counts.max() / valid.sum() * 100.0 if n else 0.0)
    return np.asarray(sizes)


def gebco_cases(flow_dir: Path) -> list[Path]:
    """Eightfold fusion cases whose reference is a GEBCO window."""
    cases = [
        path
        for path in sorted(flow_dir.glob(CASE_GLOB))
        if json.loads(path.with_suffix(".json").read_text())["source"] == GEBCO_SOURCE
    ]
    if len(cases) != N_GROUPS:
        raise ValueError(
            f"expected {N_GROUPS} GEBCO eightfold cases in {flow_dir}, found {len(cases)}"
        )
    return cases


def load_estimators(case: Path, matched_dir: Path, sr3_dir: Path) -> dict[str, np.ndarray]:
    """Surfaces of every estimator: single maps and ensembles of draws."""
    data = np.load(case)
    flow = data["v231"]
    return {
        "Matched reg.": np.load(matched_dir / case.name)["predictions"],
        "Flow mean map": flow.mean(0, keepdims=True),
        "Correlated reg.": data["regsim"],
        "SR3-DDPM": np.load(sr3_dir / case.name)["sr3_ddpm"],
        "Flow ensemble": flow,
    }


def evaluate(case: Path, matched_dir: Path, sr3_dir: Path) -> list[dict]:
    """Signed errors of every estimator on one case, for every slope threshold."""
    data = np.load(case)
    estimators = load_estimators(case, matched_dir, sr3_dir)
    valid = binary_erosion(data["quality"] & ~data["mask"], structure=EIGHT_CONNECTED)
    if not valid.any():
        raise ValueError(f"{case}: empty eroded evaluation mask")
    dy, dx = float(data["dy"]), float(data["dx"])
    rows = []
    for degrees in SLOPE_DEGREES:
        reference = steep(data["reference"][None], dy, dx, degrees)
        ref_patch = largest_patch(reference, valid)[0]
        ref_area = steep_fraction(reference, valid)[0]
        for name, surfaces in estimators.items():
            steep_mask = steep(surfaces, dy, dx, degrees)
            rows.append(
                {
                    "case": case.stem,
                    "degrees": degrees,
                    "method": name,
                    "ref_patch": ref_patch,
                    "ref_area": ref_area,
                    "brier": np.square(steep_mask[:, valid].mean(0) - reference[0, valid]).mean(),
                    "patch_error": largest_patch(steep_mask, valid).mean() - ref_patch,
                    "area_error": steep_fraction(steep_mask, valid).mean() - ref_area,
                }
            )
    return rows


def mean_abs_error(rows: list[dict], key: str, degrees: float, method: str) -> float:
    """MAE of one statistic for one estimator at one slope threshold."""
    errors = [
        abs(row[key]) for row in rows if row["degrees"] == degrees and row["method"] == method
    ]
    if len(errors) != N_GROUPS:
        raise ValueError(
            f"expected {N_GROUPS} rows for {method} at {degrees} degrees, found {len(errors)}"
        )
    return float(np.mean(errors))


def main() -> None:
    """Evaluate all cases, self-check against the table and write a tidy CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flow-dir", type=Path, default=FLOW_DIR)
    parser.add_argument("--matched-dir", type=Path, default=MATCHED_DIR)
    parser.add_argument("--sr3-dir", type=Path, default=SR3_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = [
        row
        for case in gebco_cases(args.flow_dir)
        for row in evaluate(case, args.matched_dir, args.sr3_dir)
    ]
    for degrees in SLOPE_DEGREES:
        logger.info(
            "%2.0f deg  Brier: %s",
            degrees,
            ", ".join(
                f"{method}={mean_abs_error(rows, 'brier', degrees, method):.4f}"
                for method in TABLE_AREA_MAE_5DEG
            ),
        )
        for key, statistic in (("patch_error", "patch"), ("area_error", "area ")):
            values = ", ".join(
                f"{method}={mean_abs_error(rows, key, degrees, method):.2f}"
                for method in TABLE_AREA_MAE_5DEG
            )
            logger.info("%2.0f deg  %s MAE (pp): %s", degrees, statistic, values)
    for method, expected in TABLE_AREA_MAE_5DEG.items():
        found = mean_abs_error(rows, "area_error", 5.0, method)
        if abs(found - expected) > AREA_TOLERANCE:
            raise AssertionError(
                f"steep-area MAE of {method} is {found:.3f}; the table reports {expected}"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("wrote %s (%d rows); steep-area self-check passed", args.out, len(rows))


if __name__ == "__main__":
    main()
