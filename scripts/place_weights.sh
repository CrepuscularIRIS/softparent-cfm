#!/usr/bin/env bash
# Copy the downloaded release assets (tag v0.1.0) to the output paths the staged scripts expect.
# Usage: bash scripts/place_weights.sh [download_dir]   (default: ./weights); run from the release root.
set -euo pipefail
SRC="${1:-weights}"
place() {
  local name="$1" path="$2"
  if [ ! -f "$SRC/$name" ]; then echo "missing $SRC/$name" >&2; exit 1; fi
  mkdir -p "$(dirname "$path")"
  cp "$SRC/$name" "$path"
  echo "$path"
}
place softparent-cfm_seed1127.pt outputs/tgrs_v231_global_scale/node075/ema.pt
place softparent-cfm_seed2127.pt outputs/tgrs_seed_repro_v1/seed2127/train/node075/ema.pt
place softparent-cfm_seed3127.pt outputs/tgrs_seed_repro_v1/seed3127/train/node075/ema.pt
place softparent-cfm_seed4127.pt outputs/tgrs_seed_repro_v1/seed4127/train/node075/ema.pt
place initialization_ema100.pt outputs/tgrs_v21b_reliable_scale/ema_100.pt
place matched-regression_seed1127.pt outputs/tgrs_seed_repro_v1/matched_regression/train/node075/ema.pt
place matched-regression_seed2127.pt outputs/tgrs_seed_repro_v1/matched_regression/seed2127/train/node075/ema.pt
place matched-regression_seed3127.pt outputs/tgrs_seed_repro_v1/matched_regression/seed3127/train/node075/ema.pt
place sr3-ddpm_seed1127.pt outputs/tgrs_fair_sr3_ddpm_v1/train/node075/ema.pt
place sr3-ddpm_seed2127.pt outputs/tgrs_paired_seed_repro_v1/sr3_ddpm/seed2127/train/node075/ema.pt
place sr3-ddpm_seed3127.pt outputs/tgrs_paired_seed_repro_v1/sr3_ddpm/seed3127/train/node075/ema.pt
place direct-cfm_seed1127.pt outputs/tgrs_benchmark_p0_v1/direct/node075/ema.pt
place direct-cfm_seed2127.pt outputs/tgrs_paired_seed_repro_v1/direct/seed2127/train/node075/ema.pt
place direct-cfm_seed3127.pt outputs/tgrs_paired_seed_repro_v1/direct/seed3127/train/node075/ema.pt
place hard-parent-cfm_seed1127.pt outputs/tgrs_benchmark_p0_v1/hard/node075/ema.pt
place hard-parent-cfm_seed2127.pt outputs/tgrs_paired_seed_repro_v1/hard/seed2127/train/node075/ema.pt
place hard-parent-cfm_seed3127.pt outputs/tgrs_paired_seed_repro_v1/hard/seed3127/train/node075/ema.pt
place no-floor_seed1127.pt outputs/tgrs_benchmark_p0_v1/no_floor/node075/ema.pt
place no-floor_seed2127.pt outputs/tgrs_paired_seed_repro_v1/no_floor/seed2127/train/node075/ema.pt
place no-floor_seed3127.pt outputs/tgrs_paired_seed_repro_v1/no_floor/seed3127/train/node075/ema.pt
place no-spacing_seed1127.pt outputs/tgrs_paper_ablation_v1/A2_no_spacing_train/node075/ema.pt
place no-spacing_seed2127.pt outputs/tgrs_paired_seed_repro_v1/no_spacing/seed2127/train/node075/ema.pt
place no-spacing_seed3127.pt outputs/tgrs_paired_seed_repro_v1/no_spacing/seed3127/train/node075/ema.pt
place baseline-swinir-x4.pt outputs/tgrs_delivery_v1/step1/swinir_x4/best_ema.pt
place baseline-swinir-x8.pt outputs/tgrs_delivery_v1/step1/swinir_x8/best_ema.pt
place baseline-reference-regression.pt outputs/gebco_method_ablation_v1/regression/best_ema.pt
