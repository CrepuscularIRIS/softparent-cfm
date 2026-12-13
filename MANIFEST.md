# MANIFEST — SoftParent-CFM code release

The research workflow is based on the authors’ development repository. Version 0.2.0 adds a Python package, verified downloads, inference, historical analysis and tests. Core model files were formatted for readability. The legacy U-Net now enables CUDA autocast only for CUDA inputs. The original training endpoints are unchanged.

## Installed tools and research extensions

| Path | Purpose |
|---|---|
| `src/softparent_cfm/cli.py`, `inference.py` | CPU and CUDA demo, input validation and inference |
| `src/softparent_cfm/weights.py`, `checkpoints.json` | Verified download, cache and artifact catalog |
| `scripts/place_weights.sh`, `scripts/export_weights.py` | Research placement and lossless conversion |
| `scripts/plot_demo.py` | Render the README overview from synthetic predictions |
| [run/history](run/history/README.md) | Six more historical windows, paired inference, omission tests, interval and rate reports |
| `run/matched_scale.py` | Matched-arm scale decomposition on GPU |
| `tests/test_release.py`, `.github/workflows/tests.yml` | Offline package tests and CPU CI |

## How to read this table

- **Lines** = `wc -l` (newline count).
- **Requirements** lists only what is special about a file: hard-coded absolute paths (`ABSOLUTE PATH`), environment variables (`ENV`), third-party code that is not included (`VENDOR`), network access (`NETWORK`), GPU assumptions, and the third-party Python packages imported by the file (`pkgs`).
- Not repeated per row: **all paths under `data/` and `outputs/` are relative to the current working directory**, so every `run/*.py` and `run/*.sh` must be started from the release root. The launchers do this themselves with `cd "$(dirname "$0")/.."` and export `PYTHONPATH=src:run` (`launch_v231.sh` resolves its location and exports only `src`).
- The `run/*.py` scripts import each other as flat top-level modules; `run/` must therefore be on `sys.path` (it is `sys.path[0]` when a script is launched with `python run/x.py` or `torchrun ... run/x.py`).

## Import-time side effects (relevant for a clean checkout)

- Create `data/` and `outputs/` first: `run/audit_v23_global_tid.py:9` creates `data/tgrs_v23_global_scale` when imported with a non-recursive `mkdir`, and every v2.3.1 trainer and evaluator imports it.
- One more directory must exist before anything is imported: `outputs/tgrs_benchmark_p0_v1/benchmark`. `benchmark_acquire.py`, `benchmark_masks.py` and `benchmark_report.py` create their subdirectories in it with a non-recursive `mkdir` at import time and raise `FileNotFoundError` otherwise.
- Other directories are created recursively at import time: `outputs/tgrs_v231_final/data` (`final_v231_prepare.py`), `outputs/tgrs_v231_final/manuscript/figures` (`final_v231_figures.py`), `outputs/tgrs_benchmark_p0_v1/benchmark` (`benchmark_source_scan.py`), `outputs/tgrs_paper_ablation_v1/figures` (`paper_ablation_report.py`), `data/tgrs_v2_training_surveys/raw` (`prepare_tgrs_v2_training_surveys.py`).
- Scripts that run code at import time: `run/benchmark_calibrate.py`, `run/prepare_v21_outer_context.py` and `run/derive.py` have no `__main__` guard; `run/prepare_v23_noaa_surveys.py` reads `data/tgrs_v2_protocol/CANDIDATE_LOCK.json` on line 12; `run/train_paper_p0.py` requires `P0_ARM`.

## GPU assumptions

- Training: 2-GPU DDP (`torchrun --standalone --nproc_per_node=2`, `assert dist.get_world_size()==2`), batch 56 per GPU. The paper used two RTX 4090 D (48 GB).
- Evaluation: one process per GPU (`--rank 0/1`, cases split `cases[rank::2]`); `temporal_matched_regression_eval.py` and `draft2_supplementary_eval.py euler` assert exactly one visible GPU. Most evaluators hard-code `device='cuda'`. The data-acquisition scripts import no model code that runs.
- CPU-only: the six `src/learning` modules (apart from vendor code), all report and table scripts, `final_v231_figures.py`, `finalize_v231.py`, `draft2_supplementary_eval.py kriging`, and the unit tests.

## Files that could not be pruned

Six earlier Mapzen/JiT-era files were scheduled for removal but are statically imported by retained helpers and by five of the acquisition and report scripts, and the code may not be edited: `src/learning/mapzen_jit.py` (imported by `run/evaluate_gebco_unet_flow.py:13`), `run/restore_mapzen_tiff.py` (`run/restore_gebco_unet_flow.py:13`), `run/evaluate_mapzen_jit.py` (`run/eval_gebco_method_ablation.py:12`, `run/evaluate_gebco_unet_flow.py:11`), `run/train_mapzen_earlystop.py` (`run/evaluate_gebco_unet_flow.py:16`), and transitively `run/train_mapzen_jit.py` and `run/prepare_mapzen_transfer.py`. Removing them makes every trainer and evaluator fail at import. They are never executed by the paper pipeline; the JiT vendor code is needed only if a JiT model is instantiated.

## Top level (1 file)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `pyproject.toml` | 47 | Package metadata, inference and research dependencies, console script, Ruff and pytest. | Python 3.11+ |

## src/learning — model (6 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `src/learning/__init__.py` | 1 | Package marker for the model code. | — |
| `src/learning/reliable_correctable_flow.py` | 206 | SoftParent-CFM core: observation-only anchor and source-aware scale with spacing-dependent floor (`soft_anchor`, `reliable_scale`, `condition`), 11-channel `CorrectableScaleUNet`, `training_pair`, Euler `soft_step`, cascade sampler `correctable_sample`. | Device-agnostic (bf16 autocast only when on CUDA).; pkgs: torch |
| `src/learning/scale_progressive_flow.py` | 305 | Base network `ScaleTerrainUNet` (residual U-Net with time + log-spacing embedding), dyadic level helpers (`masked_level`, `dyadic_levels`), hard-parent projection operators (`project_parent`, `tangent`, `project_area`) and the earlier hard-parent cascade sampler `progressive_sample`. | pkgs: torch |
| `src/learning/gebco_unet_flow.py` | 105 | Residual U-Net `TerrainUNet` with bottleneck attention, input preparation, deterministic regression (`regress`) and flow sampling (`generate`, `flow_noise`) of the V1 model; base class of the final network. | pkgs: torch |
| `src/learning/product_flow.py` | 133 | Earlier cross-product flow `ProductFlow` with conditioning and `prior_noise`; imported for helpers by the base U-Net and legacy scripts. | pkgs: torch |
| `src/learning/mapzen_jit.py` | 77 | Earlier JiT-B/16 transfer endpoint (`ConditionalJiT`, `TransitionCritic`). Import-time dependency of the release only: the paper pipeline never instantiates it. | VENDOR: `vendor/jit_pinned` (imported lazily inside `ConditionalJiT.__init__`) plus checkpoint `data/raw/jit_b16/checkpoint-last.pth`.; pkgs: model_jit, torch |

## src/data_module — used by the pipeline and its tests (8 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `src/data_module/__init__.py` | 7 | Package marker of the data module (executed on any `data_module.*` import). | — |
| `src/data_module/manifest.py` | 53 | SHA-256 hashing and deterministic JSON/JSONL helpers (`sha256_file`, `read_jsonl`, `write_json`, …). | — |
| `src/data_module/product_pairs.py` | 71 | ETOPO5-GEBCO pair constants (`BANK`, `SPATIAL`, `SOURCE`, `PAIRS`), bilinear ETOPO5 node interpolation `coarse_field`, and the pair builder `prepare()`. | Reads `data/raw/etopo5_global/ETOPO5.DAT` (big-endian int16, 2160x4320).; pkgs: numpy, rasterio, torch |
| `src/data_module/gebco2026_pilot.py` | 303 | GEBCO 2026 source-first window scan (TID screening, spatial groups, hash split); exports `ELEVATION` (cloud GeoTIFF URL), `TID_URL`, `DOI`, `terrain_stats`. | NETWORK: reads the GEBCO 2026 elevation COG over HTTP and downloads the TID grid; sets `GDAL_DISABLE_READDIR_ON_OPEN`, `GDAL_HTTP_TIMEOUT`, `GDAL_HTTP_MAX_RETRY`, `VSI_CACHE` via `rasterio.Env`.; pkgs: numpy, rasterio |
| `src/data_module/oceanic_dual_grid.py` | 68 | Controlled coarse/fine dual-grid observations and remove-interpolate-restore proxy (`make_observations`, `block_mean`, `fuse`). | pkgs: numpy, scipy |
| `src/data_module/coarse_restoration.py` | 93 | Numerical baselines for coarse height fields (`harmonic_fill`, `upscale`). | pkgs: numpy, scipy |
| `src/data_module/config.py` | 119 | Project paths and dataset-role constants (`PROJECT_ROOT`, `ROLES`, `DatasetConfig`); imported by `bathy_pilot.py` for `PROJECT_ROOT` only. | ABSOLUTE PATH: `PROJECT_ROOT` is resolved from this file's location. |
| `src/data_module/bathy_pilot.py` | 396 | Builds the GMRT pilot bank `data/bathymetry_pilot_v0` that five acquisition scripts and two legacy helpers read. | ABSOLUTE PATH: default output under the project root; network access when run; pkgs: numpy, rasterio, requests |

## run — training of the final model (7 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/launch_v231.sh` | 37 | Launcher of the final model run: `torchrun` 2-GPU training, background monitor, then `finalize_v231.py`. | Line 3 was changed in this release to `cd "$(dirname "$(readlink -f "$0")")/.."`, so the launcher is relocatable (the only edited line). ENV: exports `PYTHONPATH=src` only (`run/` is `sys.path[0]` of the launched script), `PYTHONUNBUFFERED`. Needs `torchrun`, `flock`, `nvidia-smi`. 2 GPUs. |
| `run/train_v231_global_scale.py` | 141 | Trains the final SoftParent-CFM (v2.3.1): 2-GPU DDP continuation from the v2.1b EMA checkpoint used as shared initialization, exact 60:40 GEBCO/high-resolution exposure, D4 augmentation, fixed 67,020-update budget; writes `outputs/tgrs_v231_global_scale/` including `node075/ema.pt`. | 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK` (set by torchrun). Requires the training lock `TRAIN_LOCK.json` and the locked data banks.; pkgs: numpy, torch |
| `run/finalize_v231.py` | 15 | Writes the development-only milestone report (`README.md`, `final_numerical_gate.json`) of the final run. Report strings are in Chinese. | No GPU needed. |
| `run/monitor_v231.py` | 31 | Polls `nvidia-smi` and the training status every N seconds and appends `monitor.jsonl`. | Needs the `nvidia-smi` executable. |
| `run/prepare_v231_training_lock.py` | 45 | Verifies hashes of the frozen training assets and writes `data/tgrs_v23_global_scale/v231_training/TRAIN_LOCK.json`; exports the path constants (`ROOT`, `BANK`, `CTX`, `OLD`, `NOAA`, `PAIR`, `INIT`) used by every v2.3.1 trainer. | Creates a directory under `data/` at import time.; pkgs: numpy |
| `run/prepare_v23_fresh_gebco.py` | 107 | Train-only partial bank expansion with a TID-only candidate lock; provides `exclusions()` used by the lock script. | Reads GEBCO 2026 rasters over HTTP (GDAL).; pkgs: numpy, rasterio |
| `run/audit_v23_global_tid.py` | 69 | Metadata-only TID capacity audit; shared helpers `overlap`, `sha`, `rows`. | IMPORT SIDE EFFECT: line 9 runs `Path('data/tgrs_v23_global_scale').mkdir(exist_ok=True)` at import, so a `data/` directory must exist in the working directory.; pkgs: numpy, rasterio |

## run — matched controls (CFM seeds, matched regression, SR3-DDPM) (15 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/launch_v231_seeds.sh` | 36 | Trains the final-model CFM with seeds 2127/3127/4127, then chains `launch_v231_seed_eval.sh`. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`. 2 GPUs. |
| `run/train_v231_seed.py` | 148 | Final-model trainer with a `--seed` argument: only the continuation RNG seed differs from the original run. | 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/launch_v231_seed_eval.sh` | 28 | Replays calibration and test roles for the seed arms with `v231_seed_final_eval.py`, then writes `v231_seed_report.py`. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. One GPU per rank. |
| `run/launch_v231_matched_regression.sh` | 53 | Trains the matched regression (seed 1127) on 2 GPUs, replays the fixed-endpoint evaluation on both roles, and writes the paired report. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`. 2 GPUs for training, one per evaluation rank. |
| `run/train_v231_matched_regression.py` | 150 | Matched deterministic regression arm: same U-Net, training pool and budget as the final model, L2 endpoint in one pass per level (seed 1127). Its docstring is an unedited copy of the CFM trainer's. | 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/matched_regression_modes.py` | 23 | Process-local substitution of the CFM training pair and sampler by deterministic regression (`install`, `regression_pair`, `regression_step`). | pkgs: torch |
| `run/eval_v231_matched_regression.py` | 57 | In-training development-node evaluation (`run`) of the matched regression arm. | Hard-codes `device='cuda'`.; pkgs: numpy, torch |
| `run/launch_v231_matched_regression_n3.sh` | 81 | Trains matched-regression seeds 2127 and 3127, replays their evaluations and writes the three-seed report. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`, `nvidia-smi`. 2 GPUs. |
| `run/train_v231_matched_regression_n3.py` | 150 | Matched regression trainer with a `--seed` argument (seeds 2127, 3127). | 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/launch_sr3_ddpm_train.sh` | 12 | Trains the SR3-style DDPM control on 2 GPUs. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`. 2 GPUs. |
| `run/train_sr3_ddpm_matched.py` | 149 | SR3-style conditional epsilon-DDPM matched training (1000-step cosine schedule, DDIM sampling) with the same U-Net, data, budget and shared initialization checkpoint as the final model. | 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/sr3_ddpm_modes.py` | 63 | DDPM training pair and deterministic DDIM sampler (`install` swaps `soft_step` for `ddim_step`). | pkgs: torch |
| `run/eval_sr3_ddpm.py` | 70 | In-training development-node evaluation (`run`) of the SR3-DDPM arm. | Hard-codes `device='cuda'`.; pkgs: numpy, torch |
| `run/launch_sr3_ddpm_eval.sh` | 28 | Replays calibration, test and timing roles for the fixed DDPM endpoint. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `flock`. One GPU per rank. |
| `run/sr3_ddpm_final_eval.py` | 120 | Fixed-endpoint SR3-DDPM evaluation replayed on the archived benchmark inputs (roles `old_cal`, `bench_cal`, `old_test`, `bench_test`, `calibrate`, `timing`). | Hard-codes `cuda`. VENDOR `vendor/sota` is needed only by the `timing` role (through `final_v231_eval.load_all`).; pkgs: numpy, torch |

## run — mechanism ablation arms (9 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/launch_v231_paired_seeds.sh` | 67 | Re-runs the arms `direct`, `hard`, `no_floor`, `sr3_ddpm`, `no_spacing` with seeds 2127/3127/4127 through the dispatcher, replays the SR3 benchmark and writes the paired report. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`. 2 GPUs. |
| `run/launch_v231_paired_seeds_n3.sh` | 68 | Same as `launch_v231_paired_seeds.sh` restricted to seeds 2127 and 3127 (n = 3 with the original seed). | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`. 2 GPUs. |
| `run/train_v231_paired_seed.py` | 44 | Dispatcher: dynamically imports the arm trainer (`train_paper_p0`, `train_sr3_ddpm_matched`, `train_paper_a2_no_spacing`), changes only the seed and asserts protocol invariance. | ENV: sets `P0_ARM` for the P0 arms. |
| `run/launch_p0_queue.sh` | 16 | Trains the original `direct`, `hard`, `no_floor` arms (seed 1127) sequentially. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `P0_ARM` and `CUDA_VISIBLE_DEVICES`. Needs `torchrun`, `flock`. 2 GPUs. |
| `run/train_paper_p0.py` | 151 | Matched continuation arms selected by `P0_ARM`: `direct` (direct native-resolution CFM), `hard` (Hard-Parent CFM), `no_floor` (no scale floor). | ENV `P0_ARM` is REQUIRED already at import time (line 16). 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/p0_modes.py` | 62 | Process-local substitutions implementing the P0 arms (`hard_pair`, `hard_velocity`, `direct_sample`, `install(mode)`). | pkgs: torch |
| `run/launch_paper_a2.sh` | 17 | Trains the A2 `no_spacing` arm (seed 1127) after waiting for the completion markers of the earlier ablation follow-up. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`. Needs `torchrun`, `flock`. 2 GPUs. Waits for files written by the non-staged `paper_ablation_followup.py`. |
| `run/train_paper_a2_no_spacing.py` | 149 | A2 arm: the FiLM log-spacing input is fixed to zero (`NoSpacingUNet`), everything else identical to the final model. | 2-GPU DDP (asserts world size 2); ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/eval_v231_paired_sr3_seed.py` | 10 | Thin wrapper that points `sr3_ddpm_final_eval` at the paired-seed SR3-DDPM checkpoint and runs one role. | Hard-codes `cuda`; see `run/sr3_ddpm_final_eval.py`.; pkgs: torch |

## run — data acquisition and locks (18 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/audit_v23_noaa_catalog.py` | 27 | Metadata-only NOAA multibeam product catalog with spatial eligibility screening; writes `noaa_products_metadata.json`, `noaa_product_candidates.jsonl` and `noaa_catalog_audit.json` under `data/tgrs_v23_global_scale`. | NETWORK: NOAA NCEI ArcGIS FeatureServer query.; pkgs: requests |
| `run/catalog_v23_noaa_grids.py` | 27 | Reads the public NOAA catalogue pages of the eligible surveys and lists their grid products; writes `noaa_grid_file_candidates.jsonl` and `noaa_grid_file_audit.json` under `data/tgrs_v23_global_scale`. | NETWORK: NOAA catalogue pages. Needs the `bs4` (beautifulsoup4) package.; pkgs: bs4, requests |
| `run/benchmark_source_scan.py` | 46 | Metadata-only shortlist of geographically isolated NOAA surveys for the five-cruise benchmark; writes `GEOGRAPHY_EXCLUSIONS.json`, `CANDIDATES.json` and `GRID_CATALOG.json`. | NETWORK: NOAA NCEI ArcGIS FeatureServer query. Creates `outputs/tgrs_benchmark_p0_v1/benchmark` (with parents) at import time.; pkgs: requests |
| `run/benchmark_acquire.py` | 83 | Downloads the shortlisted survey grids, extracts complete native reference windows under the geographic exclusions and records per-survey candidates (`ACQUISITION_LOCK.json`, `ACQUISITION_RETRY_PROTOCOL.json`, `ACQUISITION_RESULTS.json`). The final `BENCHMARK_LOCK.json` is assembled after visual quality control and has no generating script. | NETWORK: NOAA NCEI grid files. Creates `outputs/tgrs_benchmark_p0_v1/benchmark/{references,sources}` at import time (the `benchmark` directory must already exist).; pkgs: matplotlib, numpy, rasterio, requests, scipy |
| `run/benchmark_masks.py` | 39 | Extracts reference-independent coverage shapes from donor survey grids and ranks them by coverage and boundary complexity (`MASK_CANDIDATES.json`, `masks/*.npy`). The final `MASK_PROTOCOL.json` has no generating script. | Reads `data/bathymetry_pilot_v0` and `data/external_survey_v1/raw`. Creates `.../benchmark/masks` at import time (the `benchmark` directory must already exist).; pkgs: matplotlib, numpy, rasterio, scipy |
| `run/prepare_v23_noaa_surveys.py` | 149 | Acquires one locked numeric grid per NOAA training survey and builds the train-only high-resolution bank (`noaa_surveys/`: `TRAIN_ONLY_SURVEY_LOCK_ADDENDUM.jsonl`, `z*.npy`, `spacing*.npy`, `references*.jsonl`, `audit.json`). | NETWORK: NOAA NCEI grid files. Line 12 reads `data/tgrs_v2_protocol/CANDIDATE_LOCK.json` at import time; the module also creates `data/tgrs_v23_global_scale/noaa_surveys/{,native}` at import time.; pkgs: numpy, rasterio, requests |
| `run/audit_v23_noaa_bank.py` | 44 | Independent verification of the NOAA training bank (array hashes, provenance, hold-out overlap); writes `noaa_surveys/independent_audit.json`. | pkgs: numpy, rasterio |
| `run/finalize_v23_data_gate.py` | 75 | Verifies the train-only partial bank expansion against the TID rasters and issues the admission record (`partial_references.jsonl`, `audit.json`). Imported by `audit_v23_noaa_bank.py`. | Reads local GEBCO 2026 elevation and TID rasters.; pkgs: matplotlib, numpy, rasterio |
| `run/prepare_tgrs_v2_training_surveys.py` | 94 | Acquires the role-locked NOAA training-survey candidates listed in `CANDIDATE_LOCK.json` through the MGDS download service and builds `data/tgrs_v2_training_surveys`. | NETWORK: MGDS download form (`api.marine-geo.org`, POST with purpose and dataset IDs only, no credentials). Creates `data/tgrs_v2_training_surveys/raw` (with parents) at import time.; pkgs: numpy, rasterio, requests |
| `run/freeze_tgrs_v2_data_roles.py` | 50 | Freezes the metadata study roles (`data/tgrs_v2_protocol/CANDIDATE_LOCK.json`) before any new elevation download or evaluation. | Creates `data/tgrs_v2_protocol` at import time (the `data/` directory must already exist). |
| `run/prepare_v21_outer_context.py` | 19 | Builds the train-only 512-pixel outer context at half spacing (`data/tgrs_v21_outer_context/{z2,q2}.npy`, `audit.json`). | Executes at import (no `__main__` guard): needs the training bank `data/gebco2026_reference_12k_v1`. Creates `data/tgrs_v21_outer_context` at import time.; pkgs: numpy |
| `run/prepare_v23_exact_fresh_gebco.py` | 57 | Expands the partial GEBCO bank with exact footprint buffering (`fresh_gebco_exact/`: `TRAIN_ONLY_CANDIDATES.jsonl`, arrays, `candidate_audit.json`). | Creates `data/tgrs_v23_global_scale/fresh_gebco_exact/{,native}` at import time (the parent directory is created by `audit_v23_global_tid.py`, which is imported first). Reads GEBCO 2026 rasters.; pkgs: numpy, rasterio |
| `run/scan_tgrs_v2_fresh_tid.py` | 80 | Metadata/TID-only screen for new GEBCO geographic candidates; writes `data/tgrs_v2_source_audit/fresh_geographic_audit*.json`. Provides `overlap` used by the other acquisition scripts. | Reads local TID rasters (`data/raw/gebco2026`).; pkgs: numpy, rasterio |
| `run/download_external_survey_v1.py` | 45 | Downloads three public MGDS survey products (cruises NA179, NA180, AT50-38) with attribution; writes `data/external_survey_v1/raw/sources.json`. | NETWORK: MGDS download form (`api.marine-geo.org`, POST with purpose and dataset IDs only, no credentials). Line 38 holds the names of the dataset creators as CC BY 4.0 attribution.; pkgs: requests |
| `run/prepare_external_survey_v1.py` | 109 | Freezes external 128-pixel reference windows by coverage and geography before any model scoring (`data/external_survey_v1/manifest.json`, `cases/`, `real_mask.*`). | Needs the `pyproj` package.; pkgs: numpy, pyproj, rasterio |
| `run/check_external_survey_v1.py` | 38 | Receipt for the post-lock cross-survey supplement; verifies saved files only (`RECEIPT.json`). | pkgs: numpy, rasterio |
| `run/final_v231_external_addendum.py` | 26 | Additional geographic isolation check for two further cruises; writes `EXTERNAL_GEOGRAPHIC_ADDENDUM_LOCK.json` and `external_addendum_candidates.json`. The final `EXTERNAL_STRICT_CASES.json` is assembled after quality control and has no generating script. | NETWORK: downloads NOAA NCEI grids (through `final_v231_prepare.ext_source`).; pkgs: matplotlib, numpy, scipy |
| `run/fetch_external_gebco_coarse.py` | 55 | Fetches the registered GEBCO 2026 coarse source for the strict external cases (`data/external_survey_v1/gebco_coarse/manifest.json`). | NETWORK: reads the GEBCO 2026 COG over HTTP. Needs the `pyproj` package.; pkgs: numpy, pyproj, rasterio |

## run — evaluation (16 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/final_v231_prepare.py` | 86 | One-time role lock and quality-only acquisition of the final evaluation sources: freezes `FINAL_LOCK.json` (checkpoint paths and SHA-256), builds GEBCO calibration/test windows and external survey candidate windows. | NETWORK: downloads NOAA NCEI multibeam grids (`data.ngdc.noaa.gov`) and reads the GEBCO 2026 COG. Creates `outputs/tgrs_v231_final/data` at import time.; pkgs: matplotlib, numpy, rasterio, requests |
| `run/final_v231_eval.py` | 105 | Frozen final evaluation (roles `calibration`, `test`, `calibrate`, optional `--extra` strict external) of all locked models; defines the shared `score`, `draw`, `load_all` and the group calibration that writes `CALIBRATION.json`. | Hard-codes `device='cuda'`. VENDOR `vendor/sota` (SwinIR, Diff-DEM) is loaded by `load_all()` for the `test` role only (not for `calibration` or `calibrate`). NETWORK: reads the GEBCO 2026 COG for the registered-product condition.; pkgs: affine, numpy, rasterio, scipy, torch |
| `run/final_v231_sr.py` | 19 | Supplementary native pure-super-resolution comparator on the final cases; writes `SR_test/`. | Runs on `cuda` through `final_v231_eval.tensor`; needs the vendor baselines.; pkgs: numpy, torch |
| `run/launch_benchmark_eval.sh` | 30 | Drives the `benchmark_eval.py` roles on two GPUs and the calibration step. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `flock`. 2 GPUs. |
| `run/benchmark_eval.py` | 167 | Five-cruise benchmark with survey-derived masks, plus matched correlated regression and Diff-DEM comparisons (roles `prior`, `old_cal`, `bench_cal`, `old_test`, `bench_test`, `timing`). | Hard-codes `device='cuda'`. VENDOR `vendor/sota` (Diff-DEM). Reads the non-generated `BENCHMARK_LOCK.json` and donor masks.; pkgs: affine, numpy, scipy, torch |
| `run/benchmark_calibrate.py` | 12 | Group calibration of the benchmark and original conditions; writes `OLD_CALIBRATION.json` and `BENCH_CALIBRATION.json`. | Executes at import time (no `__main__` guard). |
| `run/launch_temporal_update_eval.sh` | 20 | Runs `temporal_update_eval.py evaluate` on one GPU after the other experiment queues release. | ENV: exports `PYTHONPATH=src:run`, `PYTHONUNBUFFERED`; sets `CUDA_VISIBLE_DEVICES`. Needs `flock`, `sha256sum`, and a hand-made `SOURCE_HASHES.txt`. |
| `run/temporal_update_eval.py` | 147 | Retrospective GEBCO_2014 update on nine benchmark windows (actions `prepare`, `evaluate`, `report`). | NETWORK: CEDA THREDDS OPeNDAP (`dap.ceda.ac.uk`) in `prepare`. `evaluate` hard-codes `cuda`.; pkgs: affine, numpy, rasterio, requests, torch |
| `run/temporal_matched_regression_eval.py` | 222 | Re-evaluates the fixed seed-1127 matched regression on the archived GEBCO 2014 cases (actions `evaluate`, `report`). | Asserts exactly one visible GPU; hard-codes `cuda`.; pkgs: numpy, torch |
| `run/v231_seed_final_eval.py` | 78 | Fixed-endpoint replay for the CFM seed arms and the matched regression (K = 1) with separate-seed calibration. | Hard-codes `cuda`.; pkgs: numpy, torch |
| `run/v231_matched_regression_n3_eval.py` | 78 | Same replay for the matched-regression seeds 2127 and 3127. | Hard-codes `cuda`.; pkgs: numpy, torch |
| `run/evaluate_largest_patch.py` | 181 | Cellwise Brier score, largest eight-connected steep patch and steep fraction of the archived GEBCO eightfold draws for five estimators at 5, 10 and 15 degrees; writes a tidy CSV and self-checks the steep-area MAE at 5 degrees. | CPU. Reads `outputs/tgrs_benchmark_p0_v1/old_test`, `outputs/tgrs_seed_repro_v1/matched_regression/old_test` and `outputs/tgrs_fair_sr3_ddpm_v1/old_test`; pkgs: numpy, scipy |
| `run/launch_paper_ablation.sh` | 19 | Runs `paper_ablation_gpu.py` on two GPUs. | ENV: exports `PYTHONPATH=src:run`; sets `CUDA_VISIBLE_DEVICES`. Needs `flock`. 2 GPUs. |
| `run/paper_ablation_gpu.py` | 77 | Frozen-weight interventions on the development groups (hard parent, neutral spacing, …); writes `outputs/tgrs_paper_ablation_v1/gpu/`, the archived inputs of the Euler sweep. | Hard-codes `cuda`.; pkgs: numpy, torch |
| `run/draft2_supplementary_eval.py` | 192 | Residual-kriging baseline on the historical cases and the Euler-step/draw sweep on 22 development groups (actions `kriging`, `euler`, `report`). | `KRIGING_SOURCE` uses the bundled `run/derive.py`. `euler` asserts exactly one visible GPU. |
| `run/derive.py` | 92 | Post-hoc evaluation script of an earlier manuscript round. In this release it is only the source of the residual-kriging function `krige` (lines 17-39), which `draft2_supplementary_eval.py` loads by AST. | Do not run or import it from the release: it executes at import (no `__main__` guard), its top-level paths assume its original location two directories up plus a sibling `VF-Destriping/outputs/` tree, and it would write `rewrite_audit/derived_results.json` and `manuscript/figures/rewrite_evidence.*`. Line 88 holds hard-coded plot values copied from receipts. |

## run — reports and tables (13 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/v231_seed_report.py` | 76 | Seed-variability report of the CFM seed arms (`collect`, `cohorts`, `aggregate`). | pkgs: numpy |
| `run/v231_matched_regression_report.py` | 83 | Paired seed-1127 regression-versus-CFM comparison over 234 window-setting pairs; defines the terrain-attribute scorer `functional` and the macro-average `macro`. | pkgs: numpy, scipy |
| `run/v231_matched_regression_n3_report.py` | 144 | Three-seed paired regression-versus-CFM summary. | pkgs: numpy |
| `run/v231_paired_seed_report.py` | 93 | Paired arm-versus-full-model development and test summary over the seeds. | pkgs: numpy |
| `run/v231_paired_seed_report_n3.py` | 93 | Paired arm-versus-full-model summary for seeds 1127/2127/3127. | pkgs: numpy |
| `run/launch_benchmark_report.sh` | 7 | Runs `benchmark_report.py` once `EVAL_COMPLETE.txt` exists. | ENV: exports `PYTHONPATH=src:run`. |
| `run/benchmark_report.py` | 99 | Aggregates the `benchmark_eval.py` replays into equal-group/survey summaries with calibrated coverage and width (`OLD_TEST_SUMMARY.json`, `BENCH_TEST_SUMMARY.json`), the paired development deltas of the mechanism arms against the final model (`MATCHED_ARMS.json`), and benchmark figures. | Creates `outputs/tgrs_benchmark_p0_v1/figures` at import time (the parent directory must already exist). Reads `BENCHMARK_LOCK.json`.; pkgs: matplotlib, numpy, scipy |
| `run/sr3_ddpm_report.py` | 132 | Joins the fixed-endpoint SR3-DDPM replays with the summaries written by `benchmark_report.py`; writes `FAIRNESS_SUMMARY.json` and `FAIRNESS_RECEIPT.json` and composes the earlier manuscript version (`task_tables.tex`, `fair_external_table.tex`, `sr3_supp_tables.tex`) with the SR3-DDPM rows. | Contains hard-coded historical table values (lines 70-74) and text substitutions for the old manuscript; copies `outputs/tgrs_benchmark_p0_v1/manuscript_polished`. Needs `OLD_TEST_SUMMARY.json` and `BENCH_TEST_SUMMARY.json`.; pkgs: numpy |
| `run/launch_paper_ablation_reports.sh` | 9 | Runs the two ablation report scripts once the follow-up completion markers exist. | ENV: exports `PYTHONPATH=src:run`. Waits for files written by the non-staged `paper_ablation_followup.py`. |
| `run/paper_ablation_report.py` | 130 | Offline diagnostics from frozen predictions: dyadic band error energy (`band_energy`, `B2_B3_frequency.json`), training-node trajectory, data audit, the distance-to-soundings analysis of error and interval width (`F2_F3_distance_transfer.json`) and the historical auxiliary-loss comparison (`A3_A4_C4_historical.json`). | Creates `outputs/tgrs_paper_ablation_v1/figures` at import time.; pkgs: matplotlib, numpy, scipy |
| `run/paper_ablation_gpu_report.py` | 85 | Aggregates the frozen-weight interventions of `paper_ablation_gpu.py`: hard-parent and no-spacing paired deltas with bootstrap intervals (`A1_A2_interventions.json`) and the Euler-step sweep (`E1_steps.json`). Its ensemble-size part (`E2_nested_K.json`) needs archives of the non-staged `paper_ablation_followup.py`. | pkgs: matplotlib, numpy, scipy |
| `run/final_v231_figures.py` | 84 | Publication figures and `SUMMARY.json` from frozen receipts; defines the macro-average `avg`. | Creates `outputs/tgrs_v231_final/manuscript/figures` at import time.; pkgs: matplotlib, numpy, scipy |
| `run/final_v231_tables.py` | 44 | LaTeX tables (`results_tables.tex`, `results_macros.tex`) from `SUMMARY.json` and `SR_test/`. | pkgs: numpy |

## run — shared helpers inherited from earlier model versions (needed at import time; not entry points of the paper) (25 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `run/eval_v231.py` | 70 | In-training development-node evaluation (`run`) of the final model and the P0/A2 arms. | Hard-codes `device='cuda'`.; pkgs: numpy, torch |
| `run/train_gebco_unet_flow.py` | 173 | V1 GEBCO U-Net flow trainer; provides `dev_cases`, `save`, `measure`, `setup_case` used by all later scripts. | ENV (optional): `GEBCO_FLOW_NOISE`, `GEBCO_FLOW_SIZE`, `LOCAL_RANK`. 2-GPU DDP when run as a script.; pkgs: numpy, rasterio, torch |
| `run/train_reliable_v21b.py` | 151 | v2.1b trainer; its EMA is the shared initialization checkpoint; provides `approx_coarse`, `propose`, `mask_native`, `WIDTHS`, `SEED` used by every v2.3.1 trainer. | 2-GPU DDP when run as a script; ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/train_scale_progressive_v2_pilot.py` | 130 | v2 pilot trainer; provides `mask_native`. | 2-GPU DDP when run as a script; ENV `LOCAL_RANK`.; pkgs: numpy, torch |
| `run/train_gebco_r1.py` | 166 | R1 fixed-budget CFM convergence audit; provides `stats`. | ENV (optional): `R1_LOCAL_BATCH`, `LOCAL_RANK`. Calls the non-staged `report_gebco_r1.py` from its own `main()` only.; pkgs: numpy, torch |
| `run/train_product_flow.py` | 100 | ETOPO5-GEBCO product-flow trainer; provides `observe`. | Hard-codes `cuda` when run.; pkgs: numpy, torch |
| `run/train_gebco_method_ablation.py` | 147 | Matched single-card replicas of the V1 experiment; provides `BASELINE`, `OUT`, `regress`. | pkgs: numpy, torch |
| `run/verify_product_flow.py` | 96 | Scoring of saved generated heights; provides `metrics`. | pkgs: numpy, scipy |
| `run/oceanic_dual_grid_diagnostic.py` | 226 | Development-only dual-grid diagnostic; provides `profiles`, `write_tif`. | pkgs: matplotlib, numpy, rasterio, scipy |
| `run/eval_gebco_sim_rf.py` | 454 | Earlier development-only SIM-RF falsification; provides `models`, `probability_scores`, `score_pairs`, `average_rows`. | pkgs: numpy, scipy, torch |
| `run/eval_gebco_method_ablation.py` | 105 | Earlier matched-information evaluation on development groups; provides `inputs`, `score`, `CONDITIONS`. | pkgs: numpy, scipy, torch |
| `run/eval_external_survey_v1.py` | 157 | First cross-survey benchmark; provides the variogram/energy score `probability` and `record`. | pkgs: numpy, rasterio, scipy, torch |
| `run/eval_scale_progressive_v2_stress.py` | 78 | v2 development stress test; provides `OLD`, `EXT`, `ETO`, `load_npz`. | pkgs: numpy, torch |
| `run/report_scale_progressive_v2.py` | 73 | v2 development report; provides `grid`. | pkgs: matplotlib, numpy, scipy |
| `run/delivery_sota.py` | 233 | Training/evaluation bridge to the public SwinIR and Diff-DEM baselines; provides `load_model`, `diff_prediction`, `sr_prediction`, `norm`. | VENDOR `vendor/sota` (`SwinIR/models/network_swinir.py`, `Diff-DEM`), required by `final_v231_eval`, `benchmark_eval`, `sr3_ddpm_final_eval`. Hard-codes `cuda`.; pkgs: models, numpy, torch |
| `run/delivery_cases.py` | 41 | Shared split reader; provides `ROOT`, `get_cases`. | pkgs: affine, numpy, rasterio |
| `run/delivery_core_eval.py` | 79 | Frozen original CFM versus deterministic comparator; provides `cfm_draws`. | pkgs: numpy, torch |
| `run/restore_gebco_unet_flow.py` | 73 | Georeferenced V1 inference/export; provides `write_map`. | pkgs: affine, numpy, rasterio, torch |
| `run/restore_mapzen_tiff.py` | 114 | JiT GeoTIFF export/prediction; provides `read_inputs`, `field`. | VENDOR `vendor/jit_pinned` when run.; pkgs: numpy, rasterio, torch |
| `run/evaluate_gebco_unet_flow.py` | 99 | V1 EMA assessment; provides the example IDs `RIDGE`, `FLAT`. | VENDOR `vendor/jit_pinned` when run (`ConditionalJiT()`).; pkgs: affine, numpy, scipy, torch |
| `run/evaluate_mapzen_jit.py` | 171 | JiT evaluation; provides `interval_values`, `write_map`. | VENDOR `vendor/jit_pinned` when run (`ConditionalJiT()`).; pkgs: affine, numpy, rasterio, scipy, torch |
| `run/train_mapzen_jit.py` | 113 | Mapzen-source JiT/CFM trainer; provides `OUT`, `coordinates`, `background`, `etopo5`. | Reads `data/raw/etopo5_global/ETOPO5.DAT`. VENDOR `vendor/jit_pinned` when run (`ConditionalJiT()`).; pkgs: numpy, torch |
| `run/train_mapzen_earlystop.py` | 147 | JiT arms with early stopping; provides `DEST`. | VENDOR `vendor/jit_pinned` when run.; pkgs: numpy, torch |
| `run/prepare_mapzen_transfer.py` | 112 | Builds Heightmapper-source ocean crops; provides `ROOT`, `CACHE`. | NETWORK: Amazon terrain tiles (`s3.amazonaws.com/elevation-tiles-prod`).; pkgs: numpy, rasterio, requests |
| `run/generate_product_gallery.py` | 113 | Georeferenced output gallery; provides `geo_masks`. | pkgs: matplotlib, numpy, rasterio, torch |

## Original research tests (6 files)

| Path | Lines | Purpose | Requirements |
|---|---:|---|---|
| `tests/test_gebco_method_ablation.py` | 31 | Unit tests of the matched-ablation regression helpers. | tests only.; pkgs: torch |
| `tests/test_gebco_sim_rf.py` | 45 | Unit tests of the SIM-RF probability scoring. | tests only.; pkgs: numpy, pytest |
| `tests/test_gebco_unet_flow.py` | 46 | Unit tests of the V1 U-Net flow. | tests only.; pkgs: torch |
| `tests/test_oceanic_dual_grid.py` | 42 | Unit tests of the dual-grid observations; one test loads `run/oceanic_dual_grid_diagnostic.py` with `runpy`. | tests only.; pkgs: numpy |
| `tests/test_product_flow_contract.py` | 58 | Regression checks of observation visibility, native registration and terrain diagnostics. | tests only.; pkgs: numpy, torch |
| `tests/test_scale_progressive_flow.py` | 32 | Unit tests of the scale-progressive flow (exact coarse averages on complete hierarchies). | tests only.; pkgs: torch |

**Totals:** 122 code files (105 Python, 16 shell, 1 `pyproject.toml`), 10,726 lines, plus this `MANIFEST.md` and `README.md`.
