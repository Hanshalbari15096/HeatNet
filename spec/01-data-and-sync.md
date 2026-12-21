# 01 · Data Generation, Pipeline & Sync

## Dataset Specifications
- **Type:** Custom synthetic, physics-based numerical simulation dataset (no proprietary external dependencies)
- **Solver:** OpenFOAM multi-region steady-state Conjugate Heat Transfer (`chtMultiRegionSimpleFoam` or equivalent)
- **Dimension:** 2D parametric heat-sink fin arrays
- **Materials:** Aluminium solid heat sink, Air cooling medium
- **Target Volume:** `250` converged cases (`120` minimum fallback scope)
- **Storage Formats:** OpenFOAM native, VTK, HDF5, and PyTorch Geometric `.pt` / NumPy

## Parameter Space (Proof of Concept)

| Parameter | Proposed Range | Notes |
| :--- | :--- | :--- |
| Fin height | `5 – 30 mm` | Conduction length & surface area |
| Fin thickness | `1 – 4 mm` | Solid thermal resistance |
| Fin spacing | `2 – 10 mm` | Airflow channel width |
| Number of fins | `3 – 10` | Discrete integer count |
| Inlet velocity | `0.5 – 5.0 m/s` | Forced convection regime |
| Applied heat flux | `1,000 – 20,000 W/m²` | Base thermal load |
| Inlet temperature | `298 – 313 K` | Ambient cooling air |

*Note: All ranges are subject to pilot simulation and physical feasibility checks before full batch execution.*

## Automated 5-Stage Data Pipeline
1. **Parametric Sampling:** Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`) with geometric footprint and flow-regime feasibility filters.
2. **Automated Meshing:** `blockMesh` or `Gmsh` Python API with local refinement near solid-fluid interfaces and high-gradient heated base regions.
3. **Parallel CFD Execution:** Independent cases dispatched across CPU/HPC workers with wall-clock timeouts and solver residual monitoring.
4. **Quality Assurance & Sync:** Automated checks for residual convergence, mesh-independence on representative cases, global energy conservation, boundary-condition verification, and removal of non-physical or failed runs. Every case is synced to `artifacts/dataset/manifest.csv`.
5. **Mesh-to-Graph Conversion:** Validated VTK outputs are converted into undirected solid+fluid mesh graphs with node features, edge attributes (`Δx, Δy, distance, is_interface`), and ground-truth labels (`T`, auxiliary `u`, `T_max`, hot-spot coordinates).

## Leakage-Free Partitioning

| Split | Share | Target Cases | Rule |
| :--- | :--- | :--- | :--- |
| Training | `70%` | `175` | Space-filling LHS configurations |
| Validation | `10%` | `25` | Hyperparameter tuning & early stopping |
| Testing | `20%` | `50` | Reserved unseen geometry families & high-heat-flux range |

**Strict Anti-Leakage Rule:** Splitting occurs strictly at the simulation-configuration / geometry-family level—never by randomly splitting mesh nodes within a case.
