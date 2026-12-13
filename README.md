# SoftParent-CFM

[![CPU tests](https://github.com/CrepuscularIRIS/softparent-cfm/actions/workflows/tests.yml/badge.svg)](https://github.com/CrepuscularIRIS/softparent-cfm/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/CrepuscularIRIS/softparent-cfm)](https://github.com/CrepuscularIRIS/softparent-cfm/releases)
[![License](https://img.shields.io/badge/license-MIT-168177)](LICENSE)

**Probabilistic Bathymetric Fusion Under Nonuniform Survey Coverage and Coarse-Product Mismatch**

Code and trained weights · Manuscript in preparation

SoftParent-CFM updates a seafloor elevation grid from sparse soundings, a coarse background, or both.
At each finer scale, the flow can revise the previous estimate while keeping measured soundings fixed.
Multiple realizations let you estimate terrain statistics, such as the fraction of steep slopes, before averaging.

![Synthetic example showing the coarse background, observed soundings, ensemble mean and spread inside a survey gap](docs/demo.png)

*Synthetic example in metres. The first three panels share an elevation scale. The last panel shows the difference between the 95th and 5th percentiles of 16 draws with 32 steps per scale. The span is uncalibrated.*

[Model weights](WEIGHTS.md) · [Paper and experiment guide](docs/research.md) · [Historical evaluation](run/history/README.md) · [Source inventory](MANIFEST.md)

## Run the example

Use Python 3.11 or newer. The CPU example needs no survey data, GitHub login or GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install https://github.com/CrepuscularIRIS/softparent-cfm/releases/download/v0.2.0/softparent_cfm-0.2.0-py3-none-any.whl
softparent demo --output demo.npz
```

The first run downloads **one 149.6 MiB checkpoint** and checks its SHA-256.
The demo uses two draws and two steps for a quick installation check. Inspect the result or
reuse its synthetic inputs to exercise the full inference command.

```bash
python -c "import numpy as np; d=np.load('demo.npz'); print(d['draws'].shape, d['mean'].shape)"
# (2, 64, 64) (64, 64)
softparent predict demo.npz --output result.npz --draws 16 --steps 32
```

The default device is CPU. For a BF16-capable GPU, install a CUDA build of PyTorch and add
`--device cuda`. Reduce `--batch-size` to lower peak memory. Choose a fresh output filename for each run.

## Prepare a window

Use a NumPy `.npz` file. Align all fields to one square target grid first, with 16, 32, 64, 128 or 256 cells per side.
Use signed elevations in metres, negative below sea level, on a common vertical datum.

| Input | Meaning |
|---|---|
| `dx`, `dy` | Positive scalar target cell spacing in metres along columns and rows |
| `coarse`, `ratio` | Finite background resampled onto the target grid and the original coarse-to-target spacing ratio |
| `fine`, `mask` | Sounding grid and Boolean array. True marks observed cells. Unobserved elevations are ignored and may be NaN. |

For **fusion**, supply all fields. For **super-resolution**, omit `fine` and `mask`.
For **void filling**, omit `coarse` and `ratio`. By default, fusion estimates a constant background offset using observed cells.
Use `--exact` for a trusted coarse input to disable offset fitting and select the clean-background scale.

Outputs include `draws` (K × H × W), `mean`, `raw_p05`, `raw_p95`, the observation mask, spacing,
checkpoint filename, sampling seed and step count. Observed elevations are preserved at float32 precision.
The paper's calibrated intervals require separate calibration groups. These reconstructions are for research only and must not be used for navigation.

## Choose a checkpoint

| Goal | Download |
|---|---|
| Run the paper model | [Seed 1127 · PyTorch](https://github.com/CrepuscularIRIS/softparent-cfm/releases/download/v0.1.0/softparent-cfm_seed1127.pt) · automatic with the demo |
| Load the same FP32 tensors without pickle | [Seed 1127 · Safetensors](https://github.com/CrepuscularIRIS/softparent-cfm/releases/download/v0.2.0/softparent-cfm_seed1127.safetensors) |
| Compare seeds, controls and baselines | [All 26 original checkpoints](https://github.com/CrepuscularIRIS/softparent-cfm/releases/tag/v0.1.0) · 3.51 GiB |

```bash
softparent weights --name softparent-cfm_seed1127.safetensors --directory weights
softparent demo --weights weights/softparent-cfm_seed1127.safetensors --output offline.npz
```

## Work with the research code

```bash
git clone https://github.com/CrepuscularIRIS/softparent-cfm.git
cd softparent-cfm
python -m pip install -e '.[research,test]'
OMP_NUM_THREADS=2 python -m pytest -q
# Regenerate the synthetic overview
softparent demo --draws 16 --steps 32 --output overview.npz
python scripts/plot_demo.py overview.npz overview.png
```

| Experiment | Start here |
|---|---|
| Model, sampling and observation constraints | [Core method](src/learning/reliable_correctable_flow.py) · [Inference](src/softparent_cfm/inference.py) |
| Paired historical updates, cruise omissions and missing-rate curves | [15-window workflow](run/history/README.md) |
| Interval sensitivity and calibration | [Calibration](run/history/calibration.py) · [Matched evaluation](run/history/measure.py) |
| Steep area, Brier score and largest connected patch | [Slope evaluation](run/evaluate_largest_patch.py) |
| Matched direct and hard-parent controls | [Scale decomposition](run/matched_scale.py) |

The release contains code and trained weights. The research runs also require external grids,
screened case lists, locks and intermediate predictions. See the [data guide](docs/research.md#data)
for providers and use conditions. Some historical inputs were selected manually.

## License and citation

[MIT](LICENSE) covers this code and the released weights. Third-party implementations and data retain their own terms.
The manuscript is in preparation. A bibliographic entry will follow publication.
