# HeatNet — committed benchmark evidence

This directory holds the **measured** benchmark evidence referenced by the
README, the website (`heatnet.hanshalbari.dev`), and the Hugging Face dataset
card. `artifacts/` (checkpoints, datasets, raw reports) is git-ignored by
design; the small, reviewable summaries below are committed here instead.

## Status: pending the OpenFOAM ground-truth run

All quantitative HeatNet figures published so far are **targets**
(`< 5%` relative L₂, `< 2 K` peak-T MAE, `≥ 100×` CFD speed-up — see
`configs/default.yaml` → `evaluation`), not measurements. Gate verification
in CI/dev runs uses the built-in `synthetic` FVM backend
(`cfd.backend: synthetic`); the ground-truth OpenFOAM path
(`cfd.backend: docker`, `chtMultiRegionSimpleFoam` on the pinned
`opencfd/openfoam-default:2312` image) is implemented end-to-end but its
dataset batch has not been run yet. Nothing in this directory is fabricated:
files appear here only after being produced by the commands below, and every
row is labelled with the backend that generated its ground truth.

## Files (populated by `scripts/evaluate.py`)

| File | Contents |
|:--|:--|
| `benchmark_summary.csv` | One row per model (HeatNet full, HeatNet data-only ablation, POD-Galerkin, U-Net, FNO) on the identical held-out test split: `rel_l2_mean/max`, `mae_k_mean`, `peak_mae_k_mean`, `physics_residual_mean`, `boundary_residual_mean`, `interface_residual_mean`, `inference_ms_mean`, `cfd_s_mean`, `speedup`, target pass flags, and `cfd_backend` (`synthetic` \| `docker`) |
| `per_case_results.csv` | Per-case metrics incl. the physics/boundary/interface residuals of each individual prediction (the full-vs-ablation physics evidence) |
| `*.png` (to add with the OpenFOAM run) | (1) OpenFOAM-vs-HeatNet temperature-field/difference maps for a held-out case, (2) baseline comparison bars (rel. L₂ + peak MAE vs targets), (3) CFD-vs-inference runtime chart (log scale) |

The physics-residual columns are the quantitative check that
physics-informed training reduces physical violation: compare
`physics_residual_mean` / `interface_residual_mean` for `heatnet` against
`heatnet_data_only` — `heatnet_evals.py` Phase 6 asserts the ordering
(`physics_residual_gain` check).

## Regenerating (OpenFOAM ground truth)

```bash
# 1. Smoke-test the Docker/OpenFOAM path on pilot cases
bash scripts/openfoam_pilot.sh 5

# 2. Ground-truth dataset via the docker backend config the pilot leaves behind
python scripts/sample_parameters.py --config artifacts/openfoam-docker.yaml --n-cases 120   # Milestone A (fallback)
python scripts/generate_meshes.py   --config artifacts/openfoam-docker.yaml --manifest artifacts/dataset/manifest.csv --all --workers 8
python scripts/run_cfd_batch.py     --config artifacts/openfoam-docker.yaml --manifest artifacts/dataset/manifest.csv --workers 8
#    …scale --n-cases to 250 for Milestone B, then:
python scripts/build_dataset.py     --config artifacts/openfoam-docker.yaml

# 3. Train + benchmark on the identical test split, then commit the evidence
python scripts/train.py             --config artifacts/openfoam-docker.yaml --experiment heatnet_full
python scripts/train.py             --config artifacts/openfoam-docker.yaml --experiment heatnet_data_only
python scripts/train_baselines.py   --config artifacts/openfoam-docker.yaml --models pod unet fno
python scripts/evaluate.py          --config artifacts/openfoam-docker.yaml
cp artifacts/reports/benchmark_summary.csv artifacts/reports/per_case_results.csv reports/
python heatnet_evals.py --phase 6 --repo .
```

Deadline shortcut (multi-fidelity, still honest if labelled): pretrain on
`synthetic`-backend cases, fine-tune/evaluate on 30–50 real OpenFOAM cases,
and record the mix in `cfd_backend` (e.g. `docker` for the evaluation split)
— the discharge criterion is that every measured number traces to the
backend named in its row.
