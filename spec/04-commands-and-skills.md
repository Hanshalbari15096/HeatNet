# 04 · CLI Commands, HPC Scripts & Agent Verification Gates

## Standard CLI Entrypoints

```bash
# Phase 1: Environment & config verification
python scripts/check_env.py
pytest tests/test_config.py

# Phase 2: LHS sampling & pilot mesh generation
python scripts/sample_parameters.py --config configs/default.yaml --n-cases 250
python scripts/generate_meshes.py --manifest artifacts/dataset/manifest.csv --pilot 5
python scripts/mesh_independence.py --config configs/default.yaml

# Phase 3: Parallel OpenFOAM CHT execution & QA
python scripts/run_cfd_batch.py --manifest artifacts/dataset/manifest.csv --workers 8
python scripts/validate_cfd_qa.py --manifest artifacts/dataset/manifest.csv

# Phase 4: Mesh-to-graph conversion & leakage-free splits
python scripts/build_graphs.py --manifest artifacts/dataset/manifest.csv
python scripts/create_splits.py --config configs/default.yaml
pytest tests/test_dataset.py

# Phase 5 & 6: Model tests, training, ablations & benchmarking
pytest tests/test_model_and_loss.py
python scripts/train.py --config configs/default.yaml --experiment heatnet_full
python scripts/train.py --config configs/default.yaml --experiment heatnet_data_only
python scripts/train_baselines.py --config configs/default.yaml --models pod unet fno
python scripts/evaluate.py --config configs/default.yaml --output artifacts/reports/benchmark_summary.csv

# Phase 7 & 8: Design screening, top-K CFD validation & dashboard
python scripts/screen_designs.py --n-candidates 500 --top-k 5 --verify-cfd
streamlit run src/app/dashboard.py
```

## Mandatory Agent Gate Rules
- **Gate 1 (Env):** Zero missing libraries; OpenFOAM CLI responds cleanly.
- **Gate 2 (Mesh):** `checkMesh` reports zero fatal errors on all pilot geometries.
- **Gate 3 (Data):** ≥ 120 valid cases (target 250) passing residual and energy-balance checks.
- **Gate 4 (Splits):** Unit test asserts `set(train) & set(val) & set(test) == set()` and zero geometry-family leakage.
- **Gate 5 (Model):** Single-batch overfit achieves `< 1%` relative $L_2$ error with finite gradients across all 5 loss terms.
- **Gate 6 (Benchmarks):** All models evaluated on identical held-out test cases; speed-up measured wall-clock.
