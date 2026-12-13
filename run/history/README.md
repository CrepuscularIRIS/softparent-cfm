# Historical bathymetric updates

The analysis pairs 2014 and 2026 backgrounds on the same masks at 20%, 40%, 60% and 80% missing coverage.
Nine initial windows and six additional ones span six cruises. Each of three seed pairs contributes 120 observations.

## Prerequisites

Run from the checkout root after following the [research guide](../../docs/research.md).
The archive must include the original nine-window temporal update, its matched regression and kriging results,
the benchmark and transfer cases, calibration groups and multipliers for flow and SR3-DDPM,
the three seed model locks and their evaluation files. These inputs are external to the release.
Keep Python assertions enabled for receipt and mask checks.

## Build the additional predictions

Skip this section if you already have the full prediction archive. The GPU commands expect one visible CUDA device.
The two ranks cover disjoint halves of the added windows and can run sequentially on one GPU.

```bash
export PYTHONPATH=src:run
export CUDA_VISIBLE_DEVICES=0
python run/history/prepare.py
python run/history/krige.py
for seed in 2127 3127; do python run/history/predict.py "$seed"; done
for rank in 0 1; do python run/history/infer.py "$rank"; done
```

## Compute reports on CPU

```bash
export PYTHONPATH=src:run
for seed in 1127 2127 3127; do python run/history/measure.py "$seed"; done
python run/history/aggregate.py
python run/history/calibration.py
python run/history/rates.py
```

Reports go to `outputs/tgrs_temporal_extension_v2/reports`. Override with `SOFTPARENT_REPORTS`.
`SOFTPARENT_PAIRED` sets the directory holding the initial-window seed 2127 and 3127 folders
(default `outputs/tgrs_temporal_update_v1/paired`). The plot uses CairoSVG and requires system Cairo.

| Output | Interpretation |
|---|---|
| `paired.csv` | 360 rows. Depth and area deltas are flow minus matched regression. Negative favors flow. |
| `sensitivity.csv`, `by_rate.csv` | Pooled and rate-specific results, with equal window or equal cruise weights and each cruise omitted in turn |
| `historical_controls.csv` | 60 seed 1127 comparisons on the 2014 background, including method-specific calibrated intervals |
| `interval_windows.csv`, `interval_table.csv` | Full, omit-largest and spacing-scaled calibration on held-out gaps |
| `points.csv`, `historical_rates.svg`, `historical_rates.pdf` | 20 points across five curves. Envelopes show the range of three seed means. |

The historical slope metric uses cross-shaped erosion. The separate GEBCO eightfold slope table uses a full 3 × 3 erosion.
The two evaluations use different windows and should be interpreted separately.
