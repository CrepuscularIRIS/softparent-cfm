# Trained weights

The weights are distributed as release assets of this repository (tag `v0.1.0`), not as git content.
Download them from the Releases page of this repository (no login needed):

```bash
gh release download v0.1.0 --repo CrepuscularIRIS/softparent-cfm --dir weights
```

## Format

Every file is a PyTorch checkpoint: `torch.load(path, map_location="cpu", weights_only=True)`.
The network weights are the state dictionary under the key `model` (the exponential-moving-average weights
for the flow models and their controls); `step` gives the number of training updates, `widths` the U-Net channel
widths. Load them into the model classes of `src/learning/reliable_correctable_flow.py`
(`CorrectableScaleUNet`, see `sr3_ddpm_modes.py` and `matched_regression_modes.py` for the controls).
The SwinIR and reference-regression files carry their own small configuration dictionaries (`config`,
`model_args`) besides `model`.

## Files

Each file is a byte-identical copy of the checkpoint the paper's evaluation read; the last column gives the path the
staged scripts expect under the release root, so a downloaded file can simply be copied there.

| File | Model | Size | Parameters | Endpoint | Expected path | SHA-256 |
|---|---|---:|---:|---|---|---|
| `softparent-cfm_seed1127.pt` | SoftParent-CFM, final model (paper endpoint, 67,020 updates) | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_v231_global_scale/node075/ema.pt` | `91ae1aa9a570b7a189eda56b5cdb75bd7140151e408affb5e30d0d44c579ed74` |
| `softparent-cfm_seed2127.pt` | SoftParent-CFM, continuation seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_seed_repro_v1/seed2127/train/node075/ema.pt` | `594ff8138b29673fd7b7c1ac3e19b26aabfb09369c8f2f901093145d8a2207fc` |
| `softparent-cfm_seed3127.pt` | SoftParent-CFM, continuation seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_seed_repro_v1/seed3127/train/node075/ema.pt` | `6ee57055940bb361e6ae8cea1ebb1a5bdc0434b7d8c337cfc7bcec41760e33f3` |
| `softparent-cfm_seed4127.pt` | SoftParent-CFM, continuation seed 4127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_seed_repro_v1/seed4127/train/node075/ema.pt` | `002d69acdf808038f1bc257b717db7c14bf08825936b24e874415f75f60d7b40` |
| `initialization_ema100.pt` | Shared initialization checkpoint used by all v2.3.1 training scripts | 149.6 MB | 39.20 M | epoch key | `outputs/tgrs_v21b_reliable_scale/ema_100.pt` | `7d94c79fe3eca638ff6d02e475d6759a84df474b4514a1e1388faccf70b5c8a9` |
| `matched-regression_seed1127.pt` | Matched deterministic L2 regression, seed 1127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_seed_repro_v1/matched_regression/train/node075/ema.pt` | `35dca98cbd914bda0a9621599472c003918be91f111e9f24ff7330cda3a4892f` |
| `matched-regression_seed2127.pt` | Matched deterministic L2 regression, seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_seed_repro_v1/matched_regression/seed2127/train/node075/ema.pt` | `ba13131179eea2f418cf6cdcc0b63c04f14563b296d942375ccc482339f2d669` |
| `matched-regression_seed3127.pt` | Matched deterministic L2 regression, seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_seed_repro_v1/matched_regression/seed3127/train/node075/ema.pt` | `38e7838b8da603a30aa43ff28afec13e30931c77164ae9fd337fa7e4deb5df64` |
| `sr3-ddpm_seed1127.pt` | Matched SR3-DDPM, seed 1127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_fair_sr3_ddpm_v1/train/node075/ema.pt` | `d779413262d0a7f0031331ef8985294bb206e9251e9c494bd6b27da9b4078b12` |
| `sr3-ddpm_seed2127.pt` | Matched SR3-DDPM, seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/sr3_ddpm/seed2127/train/node075/ema.pt` | `4f3d3fba9138c7d5df4ead4d161b4f6b26ecb6f9d3b946678990886992e14935` |
| `sr3-ddpm_seed3127.pt` | Matched SR3-DDPM, seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/sr3_ddpm/seed3127/train/node075/ema.pt` | `84ab05ea775b798be271ce50d179443bf9c18cf8f5343b2fadeec2246e80f497` |
| `direct-cfm_seed1127.pt` | Mechanism control: Direct CFM (no hierarchy), seed 1127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_benchmark_p0_v1/direct/node075/ema.pt` | `e1f439ebc770e265d9fe52be133531c5c7252b1ae01806ffd9cb5b7908809f46` |
| `direct-cfm_seed2127.pt` | Direct CFM, seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/direct/seed2127/train/node075/ema.pt` | `80f3862b22abf77fc267d836a4f48718b8aca5935826731fcaee3023a20ee9eb` |
| `direct-cfm_seed3127.pt` | Direct CFM, seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/direct/seed3127/train/node075/ema.pt` | `79a0074dd3cbbacfa5701065568137a7129f712eef91d76559532b108a825d84` |
| `hard-parent-cfm_seed1127.pt` | Mechanism control: Hard-Parent CFM (fixed coarse-average constraint), seed 1127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_benchmark_p0_v1/hard/node075/ema.pt` | `421e6018c3deb53a61c780fca97c1b33ac326ffbe86067a2589985815c7a35be` |
| `hard-parent-cfm_seed2127.pt` | Hard-Parent CFM, seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/hard/seed2127/train/node075/ema.pt` | `1a2114640365994974035c95d82004bf78c8ef52a86ea58826caff71aa1e3d8a` |
| `hard-parent-cfm_seed3127.pt` | Hard-Parent CFM, seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/hard/seed3127/train/node075/ema.pt` | `ad0fd602adca90e0dfb1b2a1bfada036c74ac81e891e885fc66e3914801c7a3a` |
| `no-floor_seed1127.pt` | Mechanism control: SoftParent-CFM without the reliability floor, seed 1127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_benchmark_p0_v1/no_floor/node075/ema.pt` | `da91522a7c5b05126aba59075718b7d8d3258e4c5cbfa4800317798f1838355a` |
| `no-floor_seed2127.pt` | Without reliability floor, seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/no_floor/seed2127/train/node075/ema.pt` | `3f882617b18cb110d9899d5ca93d31e753dde5acd0930b34f78fcc0c27360677` |
| `no-floor_seed3127.pt` | Without reliability floor, seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/no_floor/seed3127/train/node075/ema.pt` | `9e91ed72dc7ad8ed90d632ed6db5cca5b8dba009c12dee2e0663831dff1a627d` |
| `no-spacing_seed1127.pt` | Mechanism control: SoftParent-CFM without the spacing embedding, seed 1127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paper_ablation_v1/A2_no_spacing_train/node075/ema.pt` | `6101cb743296585bb06263f3a28740214c30ad9ef40752bf20f9d951081130aa` |
| `no-spacing_seed2127.pt` | Without spacing embedding, seed 2127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/no_spacing/seed2127/train/node075/ema.pt` | `ded95afba3b18c1c56b587bc8368001b865e3a85206c9d47a1ab60ee39934df5` |
| `no-spacing_seed3127.pt` | Without spacing embedding, seed 3127 | 149.6 MB | 39.20 M | 67,020 updates | `outputs/tgrs_paired_seed_repro_v1/no_spacing/seed3127/train/node075/ema.pt` | `a6e20c4bfbdaebb5d6159b19de3b50503734d79531fd91733be4b02aa01883eb` |
| `baseline-swinir-x4.pt` | SwinIR baseline for 4x super-resolution, trained on GEBCO | 64.7 MB | 16.76 M | epoch key | `outputs/tgrs_delivery_v1/step1/swinir_x4/best_ema.pt` | `0c10b3e2cc68d879115c586ad9cc7609bb51ad856ceac0e5318ebe5ef8e5a249` |
| `baseline-swinir-x8.pt` | SwinIR baseline for 8x super-resolution, trained on GEBCO | 51.8 MB | 13.37 M | epoch key | `outputs/tgrs_delivery_v1/step1/swinir_x8/best_ema.pt` | `c1e413c07027c8ace077c70354885e6899ab0bf4edbdbcdca87a79155cc9d4ba` |
| `baseline-reference-regression.pt` | Reference regression (smaller network, GEBCO only) | 37.8 MB | 9.90 M | epoch key | `outputs/gebco_method_ablation_v1/regression/best_ema.pt` | `f38183ab24b88244662adcae98dad5810583379046de184f5f4e90d714de4293` |

To place all files where the scripts look for them, run from the release root after downloading into `weights/`:

```bash
bash scripts/place_weights.sh weights
```

## Notes

- `softparent-cfm_seed1127.pt` is the model evaluated in the paper; the other seeds are the continuation runs
  behind the seed statistics.
- `initialization_ema100.pt` is the checkpoint that every v2.3.1 training script starts from (`INIT`).
- Optimizer states, intermediate checkpoints (`latest.pt`, `node025`, `node050`, `node100`) and the Diff-DEM
  baseline weights are not part of the release.
- The weights are released under the MIT License (see `LICENSE`), except that the SwinIR architecture follows the
  Apache-2.0 license of its reference implementation.
