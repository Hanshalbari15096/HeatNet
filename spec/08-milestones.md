# 08 · Phased Build Milestones

| Phase | Milestone | Primary Output | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Scaffolding, Environment & Config | Repo tree, `configs/default.yaml`, `check_env.py` | Env smoke test & config unit tests pass |
| **Phase 2** | Parametric Geometry & Meshing | LHS sampler, Gmsh/blockMesh generator, mesh-independence script | 5 pilot meshes pass `checkMesh` with zero fatal errors |
| **Phase 3** | Parallel OpenFOAM CHT & QA | Automated CHT runner, QA validator, `manifest.csv` | ≥ 120 (target 250) converged, energy-balanced cases |
| **Phase 4** | Mesh-to-Graph & Splits | PyG/HDF5 dataset, `splits.json`, `scaler.json` | Zero case/family leakage; finite tensors verified |
| **Phase 5** | HeatNet GNO & Physics Loss | `heatnet_gno.py`, 5-term `losses.py` | Single-batch overfit `< 1%` L2; all 5 loss grads finite |
| **Phase 6** | Training, Baselines & Ablations | Trained HeatNet + POD, U-Net, FNO, data-only ablation | `benchmark_summary.csv` evaluated on identical test set |
| **Phase 7** | Design Exploration & CFD Loop | 500-design screener, ranker & top-5 OpenFOAM verifier | Ranked CSV + top-5 CFD verification error report |
| **Phase 8** | Dashboard & Reproducibility | Streamlit/Plotly app, `README.md`, `reproduce_demo.sh` | Clean end-to-end smoke run & live UI verified |
