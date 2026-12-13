"""Frozen configuration: paths, block registry and dataset constants.

Block roles follow the verified table in GOAL.md §3 (5 train / 1 val / 2 test). GOAL.md T7 says
"四个训练区块" but the §3 table and data/terrain_tiles/regions.json both list five training
blocks (Washington_Cascades included); the table wins and the discrepancy goes to QC_REPORT.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TGRS_ROOT = PROJECT_ROOT.parent

ROLES: dict[str, str] = {
    "Colorado_Rockies_S": "train",
    "Colorado_Rockies_N": "train",
    "Great_Basin_S": "train",
    "Great_Basin_N": "train",
    "Washington_Cascades": "train",
    "Wyoming_WindRiver": "val",
    "Sierra_Nevada": "test",
    "Sierra_Nevada_N": "test",
}
RIDGE_NEGATIVE_BLOCKS: tuple[str, ...] = ("Great_Basin_S", "Great_Basin_N", "Washington_Cascades")
REAL_STRIPE_EVAL_BLOCKS: tuple[str, ...] = ("Great_Basin_S", "Great_Basin_N")
REAL_ZERO_SHOT_TEST_BLOCKS: tuple[str, ...] = ("Sierra_Nevada", "Sierra_Nevada_N")
CONDITIONS: tuple[str, ...] = ("clean", "voids_only", "stripes_only", "both")
# raw SRTMGL1 cells of each block, by the region names of data/raw/srtm_gl1/regions.json
SRTM_REGION_OF_BLOCK: dict[str, str] = {
    "Colorado_Rockies_S": "Colorado",
    "Colorado_Rockies_N": "Colorado",
    "Great_Basin_S": "Great_Basin",
    "Great_Basin_N": "Great_Basin",
    "Washington_Cascades": "Washington_Cascades",
    "Wyoming_WindRiver": "Wyoming_WindRiver",
    "Sierra_Nevada": "Sierra_Nevada",
    "Sierra_Nevada_N": "Sierra_Nevada",
}
UNSEEN_STRIPE_SETS: tuple[dict[str, tuple[float, float] | str], ...] = (
    {"name": "short", "wavelength_m": (8_000.0, 12_000.0), "amplitude_m": (2.0, 4.0)},
    {"name": "long", "wavelength_m": (50_000.0, 70_000.0), "amplitude_m": (2.0, 4.0)},
)


@dataclass(frozen=True)
class BlockSpec:
    name: str
    role: str
    center_lonlat: tuple[float, float]
    zoom: int
    k: int


def load_blocks(tile_root: Path) -> tuple[BlockSpec, ...]:
    regions = json.loads((tile_root / "regions.json").read_text(encoding="utf-8"))
    blocks = []
    for name, role in ROLES.items():
        reg = regions[name]
        blocks.append(
            BlockSpec(
                name=name,
                role=role,
                center_lonlat=(float(reg["center_lonlat"][0]), float(reg["center_lonlat"][1])),
                zoom=int(reg["zoom"]),
                k=int(reg["block"]),
            )
        )
    return tuple(blocks)


@dataclass(frozen=True)
class DatasetConfig:
    project_root: Path = PROJECT_ROOT
    tile_root: Path = TGRS_ROOT / "data" / "terrain_tiles"
    srtm_root: Path = PROJECT_ROOT / "data" / "raw" / "srtm_gl1"
    arcticdem_root: Path = PROJECT_ROOT / "data" / "raw" / "arcticdem_strips"
    mosaic_root: Path = PROJECT_ROOT / "data" / "raw" / "arcticdem_mosaics"
    out_root: Path = PROJECT_ROOT / "data" / "vf_stripes_v0"
    dataset_version: str = "v0"
    splits_version: int = 1
    master_seed: int = 20261127

    def with_overrides(self, **kwargs: object) -> DatasetConfig:
        return replace(self, **kwargs)

    @property
    def blocks(self) -> tuple[BlockSpec, ...]:
        return load_blocks(self.tile_root)

    @property
    def reference_dir(self) -> Path:
        return self.out_root / "reference"

    @property
    def samples_dir(self) -> Path:
        return self.out_root / "samples"

    @property
    def samples_unseen_dir(self) -> Path:
        return self.out_root / "samples_unseen"

    @property
    def real_pairs_dir(self) -> Path:
        return self.out_root / "real_pairs"

    @property
    def calibration_dir(self) -> Path:
        return self.out_root / "calibration"

    @property
    def manifest_path(self) -> Path:
        return self.out_root / "manifest.jsonl"

    @property
    def splits_path(self) -> Path:
        return self.out_root / "splits.json"
