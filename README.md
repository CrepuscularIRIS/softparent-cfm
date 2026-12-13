# SoftParent-CFM: code and trained weights

Code and trained weights for *Probabilistic Bathymetric Fusion Under Nonuniform Survey Coverage and
Coarse-Product Mismatch*. The manuscript is in preparation; its citation and author list will be added on
publication.

## What the method is

SoftParent-CFM (Soft-Parent Conditional Flow Matching) updates a digital bathymetric model from new multibeam
surveys where soundings cover only part of the seafloor. One shared-weight conditional flow-matching network serves
three observation regimes (fusion, super-resolution, void filling): it keeps measured soundings exact, treats every
coarser estimate as a revisable *soft parent* instead of a fixed constraint, and scales residuals in physical units
with a spacing-dependent reliability floor. Sixteen sampled trajectories provide an ensemble mean for the depth map,
per-realization statistics for terrain attributes such as steep-slope area, and group-calibrated depth intervals.

The model is `src/learning/reliable_correctable_flow.py` (`CorrectableScaleUNet`, `condition`, `training_pair`,
`soft_step`, `correctable_sample`), built on `scale_progressive_flow.py`, `gebco_unet_flow.py` and `product_flow.py`.

## Repository layout

```
pyproject.toml     tool configuration only (ruff, pytest); declares no dependencies
src/learning/      model code (6 files)
src/data_module/   GEBCO/ETOPO5 and survey-grid helpers used by the pipeline (8 files)
run/               training, control, evaluation, report and data-acquisition scripts (87 Python)
                   and launchers (16 shell)
tests/             6 test modules
scripts/            place_weights.sh: puts downloaded checkpoints where the scripts expect them
MANIFEST.md        one row per file: purpose, line count, absolute paths, env vars, vendor needs
WEIGHTS.md          trained checkpoints: model, endpoint, expected path, SHA-256
```

`run/` in more detail (see `MANIFEST.md` for every file):

| Group | Entry points |
|---|---|
| Final model | `launch_v231.sh` → `train_v231_global_scale.py`, `finalize_v231.py`, `monitor_v231.py`; training lock: `prepare_v231_training_lock.py` |
| Matched controls | `launch_v231_matched_regression*.sh` → `train_v231_matched_regression*.py`, `matched_regression_modes.py`; `launch_sr3_ddpm_*.sh` → `train_sr3_ddpm_matched.py`, `sr3_ddpm_modes.py`, `sr3_ddpm_final_eval.py`; CFM seed replicates: `launch_v231_seeds.sh`, `launch_v231_seed_eval.sh` → `train_v231_seed.py` |
| Mechanism ablation arms | `launch_p0_queue.sh` → `train_paper_p0.py`, `p0_modes.py` (`direct`, `hard`, `no_floor`); `launch_paper_a2.sh` → `train_paper_a2_no_spacing.py`; seed re-runs through `launch_v231_paired_seeds*.sh` → `train_v231_paired_seed.py` |
| Data acquisition and locks | NOAA catalogue and grids (`audit_v23_noaa_catalog.py`, `catalog_v23_noaa_grids.py`, `prepare_v23_noaa_surveys.py`, `audit_v23_noaa_bank.py`, `finalize_v23_data_gate.py`), GEBCO banks (`scan_tgrs_v2_fresh_tid.py`, `freeze_tgrs_v2_data_roles.py`, `prepare_v21_outer_context.py`, `prepare_v23_fresh_gebco.py`, `prepare_v23_exact_fresh_gebco.py`), five-cruise benchmark (`benchmark_source_scan.py`, `benchmark_acquire.py`, `benchmark_masks.py`), external surveys (`download_external_survey_v1.py`, `prepare_external_survey_v1.py`, `check_external_survey_v1.py`, `fetch_external_gebco_coarse.py`, `final_v231_prepare.py`, `final_v231_external_addendum.py`), earlier training surveys (`prepare_tgrs_v2_training_surveys.py`) |
| Evaluation | `final_v231_eval.py`, `final_v231_sr.py`, `benchmark_eval.py`, `benchmark_calibrate.py`, `temporal_update_eval.py`, `temporal_matched_regression_eval.py`, `v231_*_eval.py`, `paper_ablation_gpu.py`, `draft2_supplementary_eval.py` (kriging source: `derive.py`), `evaluate_largest_patch.py` |
| Reports and tables | `v231_*_report.py`, `benchmark_report.py`, `sr3_ddpm_report.py`, `paper_ablation_report.py`, `paper_ablation_gpu_report.py`, `final_v231_figures.py`, `final_v231_tables.py` |
| Shared helpers | earlier-version scripts that the files above import for functions or constants; they are needed at import time and are not entry points of the paper. This includes six Mapzen/JiT-era files that cannot be removed without editing imports (see `MANIFEST.md`) |

Many `run/` files are named after internal version numbers. The paper's "SoftParent-CFM" is the `v231` / `v2.3.1`
model; `v1`, `v2` (Hard v2) and `v21b` (v2.1b) are earlier versions and appear only as comparison rows.

## Installation

- **Python 3.13** (`pyproject.toml` sets `target-version = "py313"`; developed on Python 3.13.5). The code needs at
  least 3.11 (`hashlib.file_digest`). `TODO:` confirm the oldest version that actually works.
- `pyproject.toml` is not an installable package: install the packages below by hand. Versions are the ones in the
  environment the results were produced with.

| Package | Version used | Needed by |
|---|---|---|
| torch | 2.9.1+cu128 (CUDA 12.8, cuDNN 9.10.2) | all model, training and evaluation code; tests |
| numpy | 2.2.6 | everything |
| scipy | 1.15.3 | evaluation, scoring, reports, acquisition |
| rasterio | 1.5.2 | data preparation, acquisition, evaluation, tests (bundles GDAL) |
| affine | 3.0.1 | `final_v231_eval.py`, `benchmark_eval.py`, `temporal_update_eval.py` |
| matplotlib | 3.10.9 | `final_v231_figures.py`, `final_v231_prepare.py`, the report scripts, several acquisition scripts |
| requests | 2.34.2 | data download (`final_v231_prepare.py`, `temporal_update_eval.py`, the acquisition scripts) |
| pyproj | 3.7.2 | `prepare_external_survey_v1.py`, `fetch_external_gebco_coarse.py` |
| beautifulsoup4 (`bs4`) | 4.15.0 | `catalog_v23_noaa_grids.py` |
| pytest | 9.0.3 | tests |

- Non-Python tools used by the launchers: `torchrun` (ships with PyTorch), `nvidia-smi`, `flock`, `sha256sum`.
- **Hardware:** training uses two GPUs (DDP with `--nproc_per_node=2`, world size 2 is asserted, batch 56 per GPU);
  the paper used two RTX 4090 D (48 GB). Evaluation runs one process per GPU. Most evaluators hard-code
  `device='cuda'`. The model modules themselves, the acquisition scripts, all reports and the unit tests run on CPU.

```bash
mkdir -p data outputs outputs/tgrs_benchmark_p0_v1/benchmark   # see "Path configuration", item 3
export PYTHONPATH=src:run
python -m pytest tests -q -k "not integration and not network"   # 19 unit tests in 6 modules
```

All 19 selected tests pass in a clean checkout (checked in an isolated copy with the GPUs hidden); none of them
reads real data.

Typical runs (all from the release root):

```bash
bash run/launch_v231.sh                    # final model, then finalize_v231.py
bash run/launch_v231_matched_regression.sh # matched regression, seed 1127
bash run/launch_sr3_ddpm_train.sh && bash run/launch_sr3_ddpm_eval.sh
bash run/launch_p0_queue.sh && bash run/launch_paper_a2.sh && bash run/launch_v231_paired_seeds.sh
python run/final_v231_eval.py --role calibration --rank 0 && python run/final_v231_eval.py --role calibrate
python run/final_v231_eval.py --role test --rank 0 & python run/final_v231_eval.py --role test --rank 1
python run/final_v231_eval.py --role test --rank 0 --extra   # strict external cases (after the addendum lock)
python run/final_v231_sr.py --rank 0 & python run/final_v231_sr.py --rank 1
bash run/launch_benchmark_eval.sh          # five-cruise benchmark, calibration, timing
bash run/launch_benchmark_report.sh        # benchmark_report.py
python run/temporal_update_eval.py prepare && bash run/launch_temporal_update_eval.sh && python run/temporal_update_eval.py report
python run/temporal_matched_regression_eval.py evaluate --rank 0 & python run/temporal_matched_regression_eval.py evaluate --rank 1
python run/temporal_matched_regression_eval.py report
python run/draft2_supplementary_eval.py kriging
python run/draft2_supplementary_eval.py euler --rank 0 & python run/draft2_supplementary_eval.py euler --rank 1
python run/draft2_supplementary_eval.py report
python run/evaluate_largest_patch.py             # largest connected steep patch (Patch column of the slope table)
bash run/launch_paper_ablation_reports.sh  # paper_ablation_report.py, paper_ablation_gpu_report.py
python run/sr3_ddpm_report.py
python run/final_v231_figures.py && python run/final_v231_tables.py
```

Data acquisition (order inferred from the files each script reads and writes; `TODO:` confirm):

```bash
python run/scan_tgrs_v2_fresh_tid.py && python run/freeze_tgrs_v2_data_roles.py && python run/prepare_tgrs_v2_training_surveys.py
python run/prepare_v21_outer_context.py
python run/audit_v23_noaa_catalog.py && python run/catalog_v23_noaa_grids.py && python run/prepare_v23_noaa_surveys.py && python run/audit_v23_noaa_bank.py
python run/prepare_v23_fresh_gebco.py && python run/prepare_v23_exact_fresh_gebco.py && python run/finalize_v23_data_gate.py && python run/prepare_v231_training_lock.py
python run/benchmark_source_scan.py && python run/benchmark_acquire.py && python run/benchmark_masks.py
python run/download_external_survey_v1.py && python run/prepare_external_survey_v1.py && python run/check_external_survey_v1.py && python run/fetch_external_gebco_coarse.py
python run/final_v231_prepare.py && python run/final_v231_external_addendum.py
```

## Data

The release contains no data. Every dataset below is public; the scripts download some of them automatically and read
the others from fixed local paths (see "Path configuration").

| Dataset | Role in the paper | Public location (as used in the code or cited in the manuscript) | License |
|---|---|---|---|
| GEBCO 2026 Grid and its Type Identifier (TID) grid | reference windows for training, development, calibration and test; screening for multibeam coverage | DOI `10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa` (code: `src/data_module/gebco2026_pilot.py`, manuscript ref. `gebco`). The code reads the elevation grid from a cloud-optimized copy at `https://data.source.coop/ausantarctic/gebco/GEBCO_2026.tif` and the TID GeoTIFFs from `https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2026/type_identifier_grid/` | Public domain, free of charge; the source must be acknowledged; not for navigation ([terms of use](https://www.gebco.net/data-products/gridded-bathymetry/terms-of-use)) |
| GEBCO_2014 Grid, version 20150318 (30 arc-second) | historical background that predates the evaluation surveys | `https://www.gebco.net/data-products/gridded-bathymetry-data` and `https://www.gebco.net/data-products/historical-data-sets` (manuscript ref. `gebco2014`); the code reads it through CEDA THREDDS/OPeNDAP: `https://dap.ceda.ac.uk/thredds/dodsC/bodc/gebco/global/gebco_2014/30_second_grid/GEBCO_2014_2D.nc` (`run/temporal_update_eval.py`) | Public domain, free of charge; the source must be acknowledged; not for navigation ([terms of use](https://www.gebco.net/data-products/gridded-bathymetry/terms-of-use)) |
| ETOPO5, 5-minute gridded elevation | coarse background for the GEBCO references | Manuscript ref. `etopo`: NOAA National Geophysical Data Center, *ETOPO5 5-minute gridded elevation data*, `https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.dem%3A3141`. The code reads a local file `data/raw/etopo5_global/ETOPO5.DAT` (big-endian int16, 2160 x 4320). The former `ngdc.noaa.gov/mgg/global/relief/ETOPO5/` directory now redirects to the product page `https://www.ncei.noaa.gov/products/etopo-global-relief-model`; no download script is in the release | see the NOAA NCEI row |
| NOAA NCEI Multibeam Bathymetry Database (per-cruise gridded products) | native survey references (three-cruise set, five-cruise benchmark) and training surveys | Manuscript ref. `noaa`: `https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc%3AG01034`; the code queries the NCEI ArcGIS catalogue (`run/audit_v23_noaa_catalog.py`, `run/benchmark_source_scan.py`) and downloads cruise products from `https://data.ngdc.noaa.gov/platforms/ocean/ships/<ship>/<cruise>/multibeam/data/version<N>/...`. Cruise IDs are listed in the manuscript's `tab:cruises` | No general statement on the provider's pages; check the use constraints in the metadata record linked in the previous column |
| MGDS (Marine Geosciences Data System) survey products | surveys of an earlier evaluation round and two training surveys | DOIs recorded in the code: `10.60521/333032`, `10.60521/333048`, `10.60521/333116` (`run/download_external_survey_v1.py`) and `10.60521/332728`, `10.60521/332385` (`run/prepare_tgrs_v2_training_surveys.py`); downloaded through `https://api.marine-geo.org/services/download/download_accept.php` | `CC BY 4.0` as recorded by `run/download_external_survey_v1.py` (line 38); not independently checked |

Cruises named in the staged code: EX2309, PD19TT02, PD20JT01, PD19ST02, PD20YT01, PD18PR03, PD18PR01
(`final_v231_prepare.py` and the strict addendum), PD19MH02, PD19T201, AG_MCMI_22_02 for the retrospective update
(`temporal_update_eval.py`), and NA179, NA180, AT50-38 from MGDS. The manuscript's 15-window retrospective
update adds PD19TT02, PD20JT01 and PD18PR03 to the historical cases; those runs were done in the manuscript
workspace and are not in the release.

One retained legacy helper (`run/prepare_mapzen_transfer.py`, imported only for two path constants) references Mapzen
terrain tiles. It is not used by the paper's pipeline.

## Mapping to the paper's tables and figures

Labels refer to `main.tex`. "Verified" means that headline numbers of the item were found in a summary file written by
the staged script; "likely" means the script computes the quantity but the final aggregation step is not in the
release; "TODO" means the mapping could not be established from the staged code.

| Paper item | Content | Staged scripts | Status |
|---|---|---|---|
| Table `tab:channels` | condition channels | `src/learning/reliable_correctable_flow.py::condition` (10 condition channels; with the evolving residual the network stem has 11 inputs) | verified in code |
| Fig. `fig:teaser`, `fig:method`, `fig:map` | teaser, schematic, study map | no drawing script in the release; teaser prediction arrays come from `benchmark_eval.py` (`miss40_real` case) | TODO |
| Table `tab:cruises` | external reference grids | three-cruise windows: `final_v231_prepare.py`, `final_v231_external_addendum.py`; five-cruise benchmark: `benchmark_source_scan.py`, `benchmark_acquire.py` | scripts included; `BENCHMARK_LOCK.json` and `EXTERNAL_STRICT_CASES.json` are assembled after visual quality control and have no generating script |
| Table `tab:external` | fusion RMSE with registered grids | `final_v231_eval.py` (GEBCO/ETOPO5, three-cruise set); `benchmark_eval.py` and `benchmark_report.py` (five-cruise rows); `temporal_update_eval.py` (GEBCO 2014 rows); kriging column: `draft2_supplementary_eval.py kriging`; SR3-DDPM column: `sr3_ddpm_final_eval.py` and `sr3_ddpm_report.py`; matched-regression column: `v231_seed_final_eval.py`, `v231_matched_regression_n3_eval.py`, `temporal_matched_regression_eval.py` with their reports | verified for the Diff. fusion, SoftParent-CFM and SR3-DDPM columns (`tgrs_v231_final/SUMMARY.json`, `BENCH_TEST_SUMMARY.json`, `FAIRNESS_SUMMARY.json`) and for the GEBCO 2014 kriging rows (`KRIGING_SUMMARY.csv`); matched-regression column likely; the 15-window historical rows of the current manuscript: not in the release |
| Table `tab:paired` | GEBCO 2026 versus GEBCO 2014, depth and area | `temporal_update_eval.py`, `temporal_matched_regression_eval.py` (GEBCO 2014 columns); `benchmark_eval.py`, `benchmark_report.py` and the matched-regression replays (GEBCO 2026 columns) | verified (pooled GEBCO 2014 values in `matched_regression_seed1127/SUMMARY.json`); the six added windows and the after-omission columns: manuscript workspace, not in the release |
| Table `tab:controlled` | single-source SR and VF RMSE | `final_v231_sr.py` (SR), `final_v231_eval.py` (VF), `benchmark_eval.py` (five-cruise junction VF); aggregation in `benchmark_report.py` (`OLD_TEST_SUMMARY.json`), `v231_matched_regression_report.py`, `sr3_ddpm_report.py` | verified for the SoftParent-CFM, matched-regression and SR3-DDPM rows; SwinIR and Diff-DEM rows likely |
| Fig. `fig:external`, `fig:failures` | Mona Channel; Japan Trench and FK008-T | predictions from `final_v231_eval.py --extra` and `benchmark_eval.py`; `benchmark_report.py` draws the benchmark case galleries; final drawing scripts not included | TODO |
| Fig. `fig:scaleablation` | dyadic error bands for matched Direct, Hard-Parent and SoftParent-CFM | band decomposition: `paper_ablation_report.py::band_energy`; the paper's matched-arm values come from `rewrite_audit/matched_scale.py` in the manuscript workspace, which is not in the release | TODO |
| Table `tab:ablation` | development RMSE over three seeds | `v231_paired_seed_report.py`, `v231_paired_seed_report_n3.py` (training by the mechanism-arm scripts) | verified (`PAIRED_SUMMARY.json`) |
| Mechanism section, sentence on the fixed-weight intervention | hard-parent constraint imposed on one unchanged set of weights | `paper_ablation_gpu.py`, `paper_ablation_gpu_report.py` | verified (`A1_A2_interventions.json`) |
| Table `tab:division` | matched predictors on 234 pairs | `v231_matched_regression_report.py`, `v231_matched_regression_n3_report.py` (regression, CFM); SR3-DDPM column from the `sr3_ddpm_final_eval.py` replays | regression and CFM columns verified (`N3_SUMMARY.json`); SR3-DDPM column not traced to a final aggregation |
| Table `tab:replication` | three paired seeds | `v231_matched_regression_n3_report.py` | verified (`N3_SUMMARY.json`) |
| Table `tab:terrain` | depth and terrain attributes, 15 GEBCO groups | `final_v231_eval.py`, `benchmark_report.py`, `v231_seed_report.py`, `v231_matched_regression_report.py::functional`, `sr3_ddpm_report.py` | likely |
| Fig. `fig:evidence` | A: steep-area errors; B: calibrated intervals; C: error and width versus distance to soundings | C: `paper_ablation_report.py::f` (distance bins, per-window Spearman correlation); B: calibrated coverage and width from `benchmark_report.py` and `sr3_ddpm_report.py`; A: `v231_matched_regression_report.py::functional`, `v231_matched_regression_n3_report.py` | C verified (`F2_F3_distance_transfer.json`); A and B likely; drawing scripts not included |
| Table `tab:slopes` | slope exceedance at 5, 10, 15 degrees; largest connected steep patch | Patch column: `run/evaluate_largest_patch.py` (reads the archived draws of `benchmark_eval.py`, the matched-regression and the SR3-DDPM evaluations); steep fraction and Brier score: computed in the manuscript workspace, not in the release | Patch column: script included; others TODO |
| Table `tab:intervalcheck` | interval sensitivity on the historical windows | not in the release | TODO |
| Fig. `fig:rates` | retrospective update by missing rate | drawing script not in the release | TODO |
| Table `tab:coverage` | interval coverage and width | `final_v231_eval.py` with `CALIBRATION.json`; `benchmark_calibrate.py` and `benchmark_report.py` (five-cruise rows); `temporal_update_eval.py` (GEBCO 2014 rows) | likely; the 15-window historical rows come from the manuscript workspace and are not in the release |
| Methodology, sentence on auxiliary penalties | normal, gradient, distance-decayed and spectral penalties | `paper_ablation_report.py::historical` (`A3_A4_C4_historical.json`), which summarises earlier experiments whose training scripts are not included | partial (three of the quoted values found in the receipt) |

## Path configuration

Nothing is configurable through one settings file. To run the code, do the following.

1. **Run everything from the release root.** All `data/` and `outputs/` paths are relative to the working directory.
   All launchers `cd` to the release root themselves.
2. **Edit `KRIGING_SOURCE` in `run/draft2_supplementary_eval.py` to `Path("run/derive.py")`.** The residual-kriging
   function is shipped in `run/derive.py`; that file must not be run or imported, because it executes a report at
   import time.
3. **Create the directories before importing anything:** `data/`, `outputs/` and
   `outputs/tgrs_benchmark_p0_v1/benchmark`. `run/audit_v23_global_tid.py` creates a directory under `data/` when
   imported, and `benchmark_acquire.py`, `benchmark_masks.py` and `benchmark_report.py` create their subdirectories
   under `outputs/tgrs_benchmark_p0_v1/benchmark`.
4. **Place data and the released checkpoints where the scripts expect them.** The main fixed locations are listed below;
   `MANIFEST.md` gives the complete per-file list.

| Location | Used for |
|---|---|
| `data/raw/etopo5_global/ETOPO5.DAT` | ETOPO5 grid |
| `data/raw/gebco2026/gebco_2026_tid_*_geotiff.tif` | TID tiles for screening |
| `data/gebco2026_reference_12k_v1/`, `data/gebco2026_spatial_v2/` | GEBCO training bank and development groups |
| `data/tgrs_v21_outer_context/`, `data/tgrs_v2_training_surveys/`, `data/tgrs_v23_global_scale/` | training arrays, NOAA training surveys, fresh GEBCO bank, `TRAIN_LOCK.json` |
| `data/etopo5_gebco_pairs_v1/train.npz`, `data/tgrs_v2_protocol/CANDIDATE_LOCK.json` | coarse-node pairs and candidate lock |
| `data/external_survey_v1/` | windows, masks and coarse sources of the earlier external round |
| `data/bathymetry_pilot_v0/` | GMRT pilot grids read by `benchmark_masks.py`, `benchmark_source_scan.py`, `freeze_tgrs_v2_data_roles.py`, `final_v231_external_addendum.py` and two legacy helpers; `src/data_module/bathy_pilot.py` can rebuild it |
| `outputs/tgrs_v21b_reliable_scale/ema_100.pt` | shared initialization checkpoint (`INIT`) of all v2.3.1 trainers |
| `outputs/tgrs_v231_global_scale/node075/ema.pt` | final SoftParent-CFM weights (about 157 MB) |
| eight checkpoints listed in `run/final_v231_prepare.py` (`CK`) | models compared in the final evaluation, including SwinIR and Diff-DEM |
| `outputs/tgrs_v231_final/{FINAL_LOCK.json,data/FINAL_CASES.json,data/EXTERNAL_STRICT_CASES.json}` | final evaluation lock and case lists |
| `outputs/tgrs_benchmark_p0_v1/benchmark/{BENCHMARK_LOCK.json,MASK_PROTOCOL.json,masks/*.npy}` | five-cruise benchmark windows and donor masks |
| `outputs/tgrs_temporal_update_v1/TEMPORAL_LOCK.json` and `inputs/` | retrospective-update cases |
| `outputs/tgrs_paper_ablation_v1/gpu/*_fusion8_soft32.npz` | archived inputs of the Euler sweep |

5. **Files with no generating script.** `BENCHMARK_LOCK.json`, `MASK_PROTOCOL.json`, `FINAL_CASES.json` and
   `EXTERNAL_STRICT_CASES.json` are only read by the staged scripts; they were assembled after visual quality control
   and are not released.
6. **Hash lists.** `launch_v231_matched_regression_n3.sh` and `launch_temporal_update_eval.sh` refuse to start unless
   `sha256sum -c` succeeds on `SOURCE_HASHES.txt` files that list source files by path. These lists live in `outputs/`
   and are not released; regenerate them (`sha256sum run/<files> > ...`) or remove the check.
7. **Environment variables.** Launchers export `PYTHONPATH=src:run` and `CUDA_VISIBLE_DEVICES` themselves.
   `train_paper_p0.py` requires `P0_ARM` (`direct`, `hard`, `no_floor`). `train_gebco_unet_flow.py` reads the optional
   `GEBCO_FLOW_NOISE` and `GEBCO_FLOW_SIZE`, `train_gebco_r1.py` the optional `R1_LOCAL_BATCH`.
8. **Vendor code** (not included): `run/delivery_sota.py` loads `vendor/sota/SwinIR/models/network_swinir.py` and
   `vendor/sota/Diff-DEM` for the SwinIR and Diff-DEM baselines. These baselines are needed by the `test` role of
   `final_v231_eval.py`, by `final_v231_sr.py`, `benchmark_eval.py` and the `timing` role of `sr3_ddpm_final_eval.py`.
   `src/learning/mapzen_jit.py` needs `vendor/jit_pinned` only if a legacy JiT model is instantiated.

## Trained weights

The evaluated checkpoints are release assets of this repository (tag `v0.1.0`): SoftParent-CFM seeds 1127 (the final
model), 2127, 3127 and 4127; the shared initialization checkpoint; matched regression and SR3-DDPM for three seeds;
the mechanism controls (Direct CFM, Hard-Parent CFM, without reliability floor, without spacing embedding) for three
seeds; and the SwinIR and reference-regression baselines trained by the authors. Every file holds the weights under
the key `model` and is an endpoint at 67,020 updates. `WEIGHTS.md` lists sizes, SHA-256 digests and the paths the
scripts expect; `bash scripts/place_weights.sh weights` copies a download into place.

```bash
gh release download v0.1.0 --repo CrepuscularIRIS/softparent-cfm --dir weights
bash scripts/place_weights.sh weights
```

## Not included

- Optimizer states, intermediate checkpoints and the Diff-DEM baseline weights; the derived training banks.
- Raw and derived data, downloaded rasters, lock files and receipts under `outputs/`.
- Third-party code: SwinIR, Diff-DEM, JiT (`vendor/jit_pinned`), LPIPS, DTFL.
- `paper_ablation_followup.py` (its archives are used by `paper_ablation_gpu_report.py`, and two launchers wait for
  its completion markers), `manuscript_polish_figures.py`, `final_v231_{audit,actual_figures,compact_figure}.py`, the
  `delivery_*` scripts, and `rewrite_audit/matched_scale.py` (numbers of Fig. `fig:scaleablation`).
- The land-prototype data module (SRTM, ArcticDEM and Mapzen tile pipeline) with its tests.
- The analysis scripts of the 15-window retrospective-update extension and of the interval-sensitivity table,
  and all figure-drawing scripts (see the mapping table).

## Citation

The manuscript is in preparation; the bibliographic entry will be added on publication.

## License

The code and the trained weights released with it are published under the [MIT License](LICENSE); Copyright (c) 2026
CrepuscularIRIS. Third-party methods compared in the paper (SwinIR, Diff-DEM, JiT, LPIPS) keep their own licenses;
their source code is not redistributed here. The SwinIR baseline weights in the release were trained by the authors
on GEBCO data with the Apache-2.0 SwinIR implementation.
