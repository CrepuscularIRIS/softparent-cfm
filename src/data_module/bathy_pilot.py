"""Small Ocean-first pilot; preserve GMRT source grids and explicitly synthetic fixtures.

This is not an independent bathymetry benchmark or survey-error calibration.
"""

from __future__ import annotations

import argparse
import json
import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.transform import Affine
from rasterio.windows import Window

from data_module.config import PROJECT_ROOT
from data_module.manifest import now_iso, read_jsonl, sha256_file, write_json, write_jsonl

logger = logging.getLogger(__name__)
BASE = "https://www.gmrt.org/services/GridServer"
SITES = (
    ("east_pacific_rise", (-104.5, 9.55, -104.0, 10.05), "pilot_train"),
    ("mid_atlantic_ridge", (-30.4, 25.0, -29.9, 25.5), "pilot_train"),
    ("galapagos_ridge", (-92.0, 1.8, -91.5, 2.3), "pilot_test"),
    ("juan_de_fuca_ridge", (-130.2, 44.8, -129.7, 45.3), "pilot_val"),
    ("open_ocean", (-145.15, 34.85, -144.85, 35.15), "pilot_test_coverage_only"),
)
PATCH = 256
STRIPE_STEP_M = 4.0  # illustrative, not measured
SEED = 20261127


def valid_ocean(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Restrict the pilot to underwater, finite cells of the masked high-resolution grid."""
    return np.isfinite(z) & mask.astype(bool) & (z < 0)


def complete_windows(mask: np.ndarray, size: int = PATCH) -> list[tuple[int, int]]:
    h, w = mask.shape
    return [
        (r, c)
        for r in range(0, h - size + 1, size)
        for c in range(0, w - size + 1, size)
        if mask[r : r + size, c : c + size].all()
    ]


def make_fixture(z: np.ndarray, seed: int, scale: int = 4) -> dict[str, np.ndarray]:
    """Four same-grid conditions plus synthetic VF+SR, all on a fully covered reference."""
    z = np.asarray(z, dtype=np.float32)
    if scale < 1 or z.ndim != 2 or not np.isfinite(z).all() or any(s % scale for s in z.shape):
        raise ValueError("expected finite 2-D reference divisible by scale")
    h, w = z.shape
    lh, lw = h // scale, w // scale
    rng = np.random.default_rng(seed)
    # One contiguous missing measurement band; same spatial support in both task tracks.
    width = max(1, lw // 4)
    if lw < 2:
        raise ValueError("low-resolution patch needs at least two columns")
    start = int(rng.integers(0, lw - width + 1))
    ml = np.ones((lh, lw), dtype=bool)
    ml[:, start : start + width] = False
    m = np.repeat(np.repeat(ml, scale, axis=0), scale, axis=1)
    # Demonstration only: across-line, piecewise constant depth offsets, not a sensor model.
    stripe_height = max(1, h // 8)
    offsets = rng.uniform(
        -STRIPE_STEP_M, STRIPE_STEP_M, size=(h + stripe_height - 1) // stripe_height
    ).astype(np.float32)
    s = np.broadcast_to(np.repeat(offsets, stripe_height)[:h, None], z.shape).copy()
    zl = z.reshape(lh, scale, lw, scale).mean((1, 3), dtype=np.float64).astype(np.float32)
    return {
        "Z": z,
        "S": s,
        "M": m,
        "Y_clean": z.copy(),
        "Y_voids": np.where(m, z, np.nan),
        "Y_stripes": z + s,
        "Y_both": np.where(m, z + s, np.nan),
        "Z_low": zl,
        "M_low": ml,
        "Y_low": np.where(ml, zl, np.nan),
    }


def download(session: requests.Session, dst: Path, url: str, params: dict) -> dict:
    """Validate response before atomic write; reuse verified local file for repeated builds."""
    expected_url = requests.Request("GET", url, params=params).prepare().url
    sidecar = dst.with_suffix(dst.suffix + ".json")
    if dst.exists() and sidecar.exists():
        row = json.loads(sidecar.read_text())
        if row["request_url"] == expected_url and sha256_file(dst) == row["sha256"]:
            return row
    resp = session.get(url, params=params, timeout=(15, 90))
    resp.raise_for_status()
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    try:
        part.write_bytes(resp.content)
        if dst.suffix == ".tif":
            with rasterio.open(part) as ds:
                if ds.crs is None or ds.count != 1 or ds.dtypes[0] != "float32":
                    raise ValueError(f"unexpected GMRT grid: {ds.profile}")
        elif dst.suffix == ".xml":
            ET.fromstring(resp.content)
        else:
            resp.json()  # validate response as JSON before committing
        part.replace(dst)
    finally:
        part.unlink(missing_ok=True)
    row = {
        "request_url": expected_url,
        "response_url": resp.url,
        "sha256": sha256_file(dst),
        "bytes": dst.stat().st_size,
        "downloaded_at": now_iso(),
    }
    write_json(row, sidecar)
    return row


def read_grid(path: Path) -> tuple[np.ndarray, np.ndarray, Affine, str]:
    with rasterio.open(path) as ds:
        z = ds.read(1)
        return z, valid_ocean(z, ds.read_masks(1) > 0), ds.transform, str(ds.crs)


def attribution_ids(path: Path) -> dict:
    """Region-level candidate provenance, not per-pixel source assignment."""
    root = ET.parse(path).getroot()
    ds = root.findall("./gmrt_data_sets/data_set")
    grids = root.findall("./gmrt_contributed_grids/gmrt_grid")
    return {
        "dataset_ids": sorted({v.get("uid") for v in ds if v.get("uid")}),
        "expedition_ids": sorted(
            {v.get("id") for d in ds for v in d.findall("ds_entry") if v.get("id")}
        ),
        "contributed_grid_entry_ids": sorted(
            {v.get("entry_id") for v in grids if v.get("entry_id")}
        ),
        "n_dataset_records": len(ds),
        "n_contributed_grids": len(grids),
    }


def figure(root: Path, rows: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(rows), 2, figsize=(9, 3.1 * len(rows)), squeeze=False, layout="constrained"
    )
    for ax, row in zip(axes, rows, strict=True):
        region = row["region"]
        z, _, _, _ = read_grid(root / region / "topo.tif")
        masked, valid, _, _ = read_grid(root / region / "topo-mask.tif")
        del masked
        lo, hi = np.nanpercentile(z, [2, 98])
        ax[0].imshow(z, cmap="terrain", vmin=lo, vmax=hi)
        ax[0].set_title(region + " | background-filled")
        ax[1].imshow(valid, cmap="gray", vmin=0, vmax=1)
        ax[1].set_title(f"high-resolution underwater coverage: {row['coverage_fraction']:.1%}")
        for a in ax:
            a.axis("off")
    fig.savefig(root / "coverage.png", dpi=130)
    plt.close(fig)


def build(root: Path) -> dict:
    records, fixtures, failures = [], [], []
    with requests.Session() as session:
        session.headers["User-Agent"] = "academic-bathymetry-pilot/0.1"
        for name, bbox, role in SITES:
            w, s, e, n = bbox
            params = dict(west=w, south=s, east=e, north=n, format="geotiff", mresolution=100)
            folder = root / name
            try:
                assets = {
                    layer: download(
                        session, folder / f"{layer}.tif", BASE, {**params, "layer": layer}
                    )
                    for layer in ("topo", "topo-mask")
                }
                z, cover_all, t, crs = read_grid(folder / "topo.tif")
                fine, cover, ft, fcrs = read_grid(folder / "topo-mask.tif")
                if (z.shape, t, crs) != (fine.shape, ft, fcrs):
                    raise ValueError("GMRT topo and topo-mask grids are different")
                if crs != "EPSG:4326":
                    raise ValueError(f"unexpected CRS {crs}")
                metadata_error = None
                try:
                    assets["metadata"] = download(
                        session,
                        folder / "metadata.json",
                        BASE + "/metadata",
                        {**params, "mformat": "json"},
                    )
                except (requests.RequestException, ValueError) as exc:
                    metadata_error = str(exc)
                    logger.warning("%s: metadata unavailable: %s", name, exc)
                attribution_error = None
                attribution = None
                try:
                    assets["attribution"] = download(
                        session, folder / "attribution.xml", BASE + "/attribution", params
                    )
                    attribution = attribution_ids(folder / "attribution.xml")
                except (requests.RequestException, ValueError, ET.ParseError) as exc:
                    attribution_error = str(exc)
                    logger.warning("%s: attribution unavailable: %s", name, exc)
                common = cover & cover_all
                difference = (
                    float(np.max(np.abs(z[common] - fine[common]))) if common.any() else None
                )
                sites = [] if role == "pilot_test_coverage_only" else complete_windows(cover)
                for r, c in sites:
                    window = Window(c, r, PATCH, PATCH)
                    pt = rasterio.windows.transform(window, t)
                    patch = fine[r : r + PATCH, c : c + PATCH]
                    # Seed assigned by source window, independent of subsequent download failures.
                    seed = SEED + SITES.index((name, bbox, role)) * 1_000_000 + r * 10_000 + c
                    arrays = make_fixture(patch, seed)
                    rel = Path(name) / "fixtures" / f"r{r}_c{c}.npz"
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(root / rel, **arrays)
                    fixtures.append(
                        {
                            "region": name,
                            "role": role,
                            "path": str(rel),
                            "sha256": sha256_file(root / rel),
                            "reference_source_sha256": assets["topo-mask"]["sha256"],
                            "window_rc": [r, c],
                            "shape": [PATCH, PATCH],
                            "transform": list(pt)[:6],
                            "crs": crs,
                            "seed": seed,
                            "scale": 4,
                            "low_transform": list(pt * Affine.scale(4, 4))[:6],
                            "void_fraction": float((~arrays["M"]).mean()),
                            "stripe_offsets_max_abs_assumed_m": STRIPE_STEP_M,
                            "identity": "synthetic fixture, reference candidate from GMRT",
                        }
                    )
                row = {
                    "region": name,
                    "role": role,
                    "bbox": list(bbox),
                    "shape": list(z.shape),
                    "crs": crs,
                    "transform": list(t)[:6],
                    "grid_spacing_deg": [t.a, abs(t.e)],
                    "approx_spacing_m": [
                        t.a * 111320 * np.cos(np.radians((s + n) / 2)),
                        abs(t.e) * 111320,
                    ],
                    "coverage_fraction": float(cover.mean()),
                    "background_filled_underwater_fraction": float(cover_all.mean()),
                    "common_coverage_max_abs_delta_m": difference,
                    "complete_256_patches": len(sites),
                    "assets": assets,
                    "metadata_error": metadata_error,
                    "attribution": attribution,
                    "attribution_error": attribution_error,
                }
                records.append(row)
                logger.info(
                    "%s coverage %.1f%%, %d complete patches",
                    name,
                    row["coverage_fraction"] * 100,
                    len(sites),
                )
            except (requests.RequestException, ValueError, rasterio.errors.RasterioError) as exc:
                failures.append({"region": name, "error": str(exc)})
                logger.warning("%s: %s", name, exc)
    overlap = []
    for i, a in enumerate(records):
        for b in records[i + 1 :]:
            if a["role"] == b["role"] or not a["attribution"] or not b["attribution"]:
                continue
            if not a["complete_256_patches"] or not b["complete_256_patches"]:
                continue
            ids_a = set(
                a["attribution"]["expedition_ids"] + a["attribution"]["contributed_grid_entry_ids"]
            )
            ids_b = set(
                b["attribution"]["expedition_ids"] + b["attribution"]["contributed_grid_entry_ids"]
            )
            overlap.append(
                {"regions": [a["region"], b["region"]], "shared_entry_ids": sorted(ids_a & ids_b)}
            )
    result = {
        "version": "bathymetry-pilot-v0",
        "created": now_iso(),
        "sites": records,
        "failures": failures,
        "n_fixtures": len(fixtures),
        "reference_identity": "GMRT high-resolution coverage, not independent GT",
        "coverage_identity": "real coverage gap, not survey swath geometry",
        "stripe_identity": "illustrative assumed offsets; not calibrated",
        "split_identity": "pilot geographic separation only, per-pixel cruise identity unverified",
        "region_attribution_cross_role_overlap": overlap,
    }
    write_json(result, root / "summary.json")
    write_jsonl(fixtures, root / "fixtures.jsonl")
    if records:
        figure(root, records)
    return result


def verify(root: Path) -> dict:
    """Recheck persisted source hashes and regenerate every fixture from its exact source window."""
    summary = json.loads((root / "summary.json").read_text())
    rows = read_jsonl(root / "fixtures.jsonl")
    sites = {r["region"]: r for r in summary["sites"]}
    files_checked = 0
    cached = {}
    suffixes = {
        "topo": "topo.tif",
        "topo-mask": "topo-mask.tif",
        "metadata": "metadata.json",
        "attribution": "attribution.xml",
    }
    for name, site in sites.items():
        for key, asset in site["assets"].items():
            if sha256_file(root / name / suffixes[key]) != asset["sha256"]:
                raise ValueError(f"{name}/{key}: source hash changed")
            files_checked += 1
        z, cover, transform, crs = read_grid(root / name / "topo-mask.tif")
        cached[name] = z, cover, transform, crs
    counts = {}
    for row in rows:
        name = row["region"]
        z, valid, transform, crs = cached[name]
        r, c = row["window_rc"]
        h, w = row["shape"]
        patch = z[r : r + h, c : c + w]
        assert valid[r : r + h, c : c + w].all()
        assert row["reference_source_sha256"] == sites[name]["assets"]["topo-mask"]["sha256"]
        assert row["role"] == sites[name]["role"]
        assert row["crs"] == crs
        pt = rasterio.windows.transform(Window(c, r, w, h), transform)
        assert row["transform"] == list(pt)[:6]
        assert row["low_transform"] == list(pt * Affine.scale(row["scale"], row["scale"]))[:6]
        path = root / row["path"]
        assert sha256_file(path) == row["sha256"]
        rebuilt = make_fixture(patch, row["seed"], row["scale"])
        with np.load(path, allow_pickle=False) as data:
            assert set(data.files) == set(rebuilt)
            for k in rebuilt:
                np.testing.assert_array_equal(data[k], rebuilt[k], err_msg=f"{path}: {k}")
        files_checked += 1
        counts[row["role"]] = counts.get(row["role"], 0) + 1
    assert len(rows) == summary["n_fixtures"]
    assert len({r["path"] for r in rows}) == len(rows)
    result = {
        "passed": True,
        "source_and_fixture_files_checked": files_checked,
        "fixtures_rebuilt_exactly": len(rows),
        "fixtures_by_role": counts,
        "scope": "array/hash/geometry reproducibility, not survey-level scientific validation",
    }
    write_json(result, root / "verify.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-root", type=Path, default=PROJECT_ROOT / "data" / "bathymetry_pilot_v0"
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.verify_only:
        logger.info("%s", verify(args.out_root))
        return
    d = build(args.out_root)
    logger.info(
        "%d successful sites; %d fixtures; %d failures",
        len(d["sites"]),
        d["n_fixtures"],
        len(d["failures"]),
    )
    if d["failures"] or not d["n_fixtures"]:
        raise SystemExit(1)
    logger.info("%s", verify(args.out_root))


if __name__ == "__main__":
    main()
