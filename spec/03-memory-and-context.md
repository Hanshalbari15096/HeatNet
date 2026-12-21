# 03 · Experiment State, Artifacts & Reproducibility Context

## Persistent State & Artifact Registry
To keep training, evaluation, and AI-agent iterations deterministic and auditable, every run writes structured artifacts under `artifacts/`:

```text
artifacts/
├── dataset/
│   ├── raw_openfoam/             # Converged OpenFOAM cases + logs
│   ├── graphs/                   # Processed PyG/HDF5 graph files
│   ├── manifest.csv              # Case ID, parameters, QA status, runtime, T_max
│   ├── splits.json               # Deterministic train/val/test case ID lists
│   └── scaler.json               # Feature mean/std fitted strictly on train split
├── checkpoints/
│   ├── heatnet_full_best.pt
│   ├── heatnet_data_only_best.pt
│   └── baselines/                # POD, U-Net, FNO checkpoints
└── reports/
    ├── mesh_independence.json
    ├── benchmark_summary.csv
    └── top_designs_verified.csv
```

## Context Rules for the AI Coding Agent
1. **Single Source of Truth:** Always read `configs/default.yaml` and `artifacts/dataset/splits.json` before training or evaluating any model.
2. **Scaler Isolation:** Never refit `scaler.json` on validation or test data; load the saved training scaler at inference time.
3. **Seed Determinism:** Log `seed`, `git_commit`, `config_hash`, and OpenFOAM solver version inside every checkpoint and benchmark report.
4. **Failure Quarantine:** Non-converged or energy-imbalanced CFD runs remain logged in `manifest.csv` with `status=failed` and `failure_reason`, and are excluded from `splits.json`.
