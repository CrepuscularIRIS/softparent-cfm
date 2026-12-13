"""Source-first 15 arc-second GEBCO 2026 spatial pilot, not a survey-ID benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from data_module.manifest import sha256_file, write_json, write_jsonl

ELEVATION = "https://data.source.coop/ausantarctic/gebco/GEBCO_2026.tif"
TID_URL = (
    "https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2026/type_identifier_grid/"
    "geotiff/gebco_2026_tid_geotiff.zip?download=1"
)
DOI = "10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa"
CENTER = 256
OUTER = 512
# 4 degrees: 960 cells. Outer windows separated by at least 448 native pixels.
GROUP = 960
SPLITS = ("train", "dev", "calibration", "test")


def split_group(group_id):
    n = int(hashlib.sha256(("oceanic-20261127:" + group_id).encode()).hexdigest()[:8], 16) % 100
    return "train" if n < 60 else "dev" if n < 80 else "calibration" if n < 90 else "test"


def scan_tid(raw: Path, offsets=(0,), all_candidates=False):
    files = sorted(raw.glob("gebco_2026_tid_*_geotiff.tif"))
    if len(files) != 8:
        raise ValueError(f"expected 8 GEBCO 2026 TID tiles, got {len(files)}")
    rows = []
    considered = Counter()
    for path in files:
        with rasterio.open(path) as ds:
            # Read entire byte tile once and screen windows in memory.
            tid = ds.read(1)
            for r in range(GROUP // 2, ds.height - OUTER // 2 + 1, GROUP):
                for c in range(GROUP // 2, ds.width - OUTER // 2 + 1, GROUP):
                    lon, lat = ds.xy(r, c, offset="ul")
                    if abs(lat) > 60:
                        continue
                    group_id = f"{path.stem}:{r // GROUP}:{c // GROUP}"
                    tag = split_group(group_id)
                    considered[tag] += 1
                    best = None
                    eligible = []
                    for dr in offsets:
                        for dc in offsets:
                            rr, cc = r + dr, c + dc
                            if (
                                rr < OUTER // 2
                                or cc < OUTER // 2
                                or rr + OUTER // 2 > ds.height
                                or cc + OUTER // 2 > ds.width
                            ):
                                continue
                            q = tid[rr - 128 : rr + 128, cc - 128 : cc + 128]
                            frac = float(np.mean(q == 11))
                            if frac < 0.95:
                                continue
                            o = tid[
                                rr - OUTER // 2 : rr + OUTER // 2, cc - OUTER // 2 : cc + OUTER // 2
                            ]
                            outer_frac = float(np.mean(o == 11))
                            rank = (frac, outer_frac, -abs(dr) - abs(dc))
                            eligible.append((rank, rr, cc))
                            if best is None or rank > best[0]:
                                best = (rank, rr, cc)
                    if best is None:
                        continue
                    for (frac, outer_frac, _), rr, cc in (
                        sorted(eligible, reverse=True) if all_candidates else [best]
                    ):
                        lon, lat = ds.xy(rr, cc, offset="ul")
                        w = Window(cc - OUTER // 2, rr - OUTER // 2, OUTER, OUTER)
                        rows.append(
                            dict(
                                group_id=group_id,
                                split=tag,
                                lon=lon,
                                lat=lat,
                                tid_file=path.name,
                                row=int(w.row_off),
                                col=int(w.col_off),
                                center_tid11_fraction=frac,
                                outer_tid11_fraction=outer_frac,
                                bounds=list(ds.window_bounds(w)),
                            )
                        )
            print(path.name, len(rows), flush=True)
    return rows, considered


def choose(rows, limit):
    # Fixed seed order, stratified by split; no elevation-dependent selection.
    out = []
    for split in SPLITS:
        candidates = [r for r in rows if r["split"] == split]
        candidates.sort(key=lambda r: hashlib.sha256(r["group_id"].encode()).hexdigest())
        out.extend(candidates[:limit])
    return out


def terrain_stats(z, lat):
    center = z[128:384, 128:384].astype(np.float64)
    dy = 111195 / 240
    dx = dy * np.cos(np.deg2rad(lat))
    gy, gx = np.gradient(center, dy, dx)
    eig, vec = np.linalg.eigh(
        np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]])
    )
    return dict(
        relief_p95_minus_p5_m=float(np.percentile(center, 95) - np.percentile(center, 5)),
        slope_p90_deg=float(np.percentile(np.degrees(np.arctan(np.hypot(gx, gy))), 90)),
        anisotropy=float((eig[1] - eig[0]) / max(eig.sum(), 1e-15)),
        ridge_axis_deg=float((np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) + 90) % 180),
        dx_m=float(dx),
        dy_m=dy,
    )


def fetch(raw, out, selected):
    acquired = []
    out.mkdir(parents=True, exist_ok=True)
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="30",
        GDAL_HTTP_MAX_RETRY="2",
        VSI_CACHE="TRUE",
    ):
        with rasterio.open(ELEVATION) as ds:
            if not (ds.shape == (43200, 86400) and ds.crs.to_epsg() == 4326):
                raise ValueError("unexpected elevation grid")
            for i, row in enumerate(selected):
                key = hashlib.sha256(row["group_id"].encode()).hexdigest()[:16]
                with rasterio.open(raw / row["tid_file"]) as s:
                    w = Window(row["col"], row["row"], OUTER, OUTER)
                    tid = s.read(1, window=w)
                    tr = s.window_transform(w)
                ew = ds.window(*row["bounds"]).round_offsets(op="round").round_lengths()
                # Bounds correspond to original pixel edges (not geographic centres).
                if (
                    ew.width != OUTER
                    or ew.height != OUTER
                    or not ds.window_transform(ew).almost_equals(tr, precision=1e-8)
                ):
                    raise ValueError(f"elevation/TID pixel alignment failed: {row}")
                z = ds.read(1, window=ew).astype(np.float32)
                if not np.isfinite(z).all() or (z >= 0).any() or (z < -12000).any():
                    print("non-ocean/invalid rejection", key, flush=True)
                    continue
                files = {}
                for name, arr, dtype in [
                    ("elevation", z, "float32"),
                    ("tid", tid, "uint8"),
                    ("quality", (tid == 11).astype("uint8"), "uint8"),
                ]:
                    p = out / f"{key}_{name}.tif"
                    with rasterio.open(
                        p,
                        "w",
                        driver="GTiff",
                        height=OUTER,
                        width=OUTER,
                        count=1,
                        dtype=dtype,
                        crs="EPSG:4326",
                        transform=tr,
                        compress="deflate",
                    ) as dst:
                        dst.write(arr, 1)
                    with rasterio.open(p) as chk:
                        np.testing.assert_array_equal(chk.read(1), arr)
                    files[name] = {"path": p.name, "sha256": sha256_file(p)}
                result = (
                    row
                    | {
                        "id": key,
                        "files": files,
                        "product": "GEBCO_2026",
                        "doi": DOI,
                        "vertical_datum": "GEBCO assumes mean sea level; source heterogeneity",
                        "survey_id": None,
                    }
                    | terrain_stats(z, row["lat"])
                )
                acquired.append(result)
                print(f"{i + 1}/{len(selected)} {key} {row['split']}", flush=True)
                write_jsonl(acquired, out / "acquired.partial.jsonl")
    return acquired


def summarize(rows, thresholds=None):
    training = [r for r in rows if r["split"] == "train"]
    if not training:
        raise ValueError("no training candidate")
    # Absolute engineering caps and train-only quantiles.
    # Labels denote candidates, not certified geomorphology.
    relief_cap = min(
        100.0, float(np.quantile([r["relief_p95_minus_p5_m"] for r in training], 0.25))
    )
    slope_cap = min(0.5, float(np.quantile([r["slope_p90_deg"] for r in training], 0.25)))
    coherence = max(0.45, float(np.quantile([r["anisotropy"] for r in training], 0.65)))
    if thresholds is not None:
        relief_cap, slope_cap, coherence = (
            thresholds[k] for k in ("relief_m", "slope_deg", "anisotropy")
        )
    for r in rows:
        flat = r["relief_p95_minus_p5_m"] <= relief_cap and r["slope_p90_deg"] <= slope_cap
        direction = not flat and r["anisotropy"] >= coherence and r["relief_p95_minus_p5_m"] >= 100
        aligned = min(r["ridge_axis_deg"] % 90, 90 - r["ridge_axis_deg"] % 90) <= 15
        r.update(
            flat_candidate=bool(flat),
            directional_candidate=bool(direction),
            axis_aligned_candidate=bool(direction and aligned),
        )
    # Pairwise check all complete outer windows, with a 128-pixel (0.5333 degree) buffer.
    for i, a in enumerate(rows):
        for b in rows[:i]:
            # Compare integer native cells, avoiding floating edge roundoff.
            al, ab, ar, at = (round(x * 240) for x in a["bounds"])
            bl, bb, br, bt = (round(x * 240) for x in b["bounds"])
            d = 128
            if not (ar + d <= bl or br + d <= al or at + d <= bb or bt + d <= ab):
                raise ValueError(f"outer window overlap or too little buffer: {a['id']} {b['id']}")
    counts = {}
    for s in SPLITS:
        ss = [r for r in rows if r["split"] == s]
        counts[s] = {
            "groups": len(ss),
            "complete_outer_windows": len(ss),
            "center_100pct_tid11": sum(r["center_tid11_fraction"] == 1 for r in ss),
            "outer_100pct_tid11": sum(r["outer_tid11_fraction"] == 1 for r in ss),
            "flat_candidates": sum(r["flat_candidate"] for r in ss),
            "directional_candidates": sum(r["directional_candidate"] for r in ss),
            "axis_aligned_candidates": sum(r["axis_aligned_candidate"] for r in ss),
        }
    return {
        "counts": counts,
        "thresholds_train_only": {
            "relief_m": relief_cap,
            "slope_deg": slope_cap,
            "anisotropy": coherence,
        },
        "scope": "spatial only; survey IDs unknown; candidate labels only",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit-per-split", type=int, default=24)
    p.add_argument("--screen-only", action="store_true")
    p.add_argument(
        "--expand", action="store_true", help="screen 3x3 offsets inside each preassigned group"
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    offsets = (-160, 0, 160) if args.expand else (0,)
    rows, considered = scan_tid(args.raw, offsets)
    write_jsonl(rows, args.out / "tid_candidates.jsonl")
    info = {
        "screened_by_split": dict(considered),
        "eligible_by_split": dict(Counter(r["split"] for r in rows)),
        "perfect_center_by_split": dict(
            Counter(r["split"] for r in rows if r["center_tid11_fraction"] == 1)
        ),
        "perfect_outer_by_split": dict(
            Counter(r["split"] for r in rows if r["outer_tid11_fraction"] == 1)
        ),
        "tid_source": TID_URL,
        "elevation_source": ELEVATION,
        "doi": DOI,
        "min_center_tid11": 0.95,
        "latitude_limit": 60,
        "search_offsets_pixels": list(offsets),
        "native_window_sizes": [CENTER, OUTER],
        "group_width_pixels": GROUP,
    }
    write_json(info, args.out / "tid_screen.json")
    print(json.dumps(info, indent=2), flush=True)
    if args.screen_only:
        return
    selected = choose(rows, args.limit_per_split)
    write_jsonl(selected, args.out / "selected_before_elevation.jsonl")
    acquired = fetch(args.raw, args.out, selected)
    report = summarize(acquired)
    write_jsonl(acquired, args.out / "references.jsonl")
    write_json(report, args.out / "audit.json")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
