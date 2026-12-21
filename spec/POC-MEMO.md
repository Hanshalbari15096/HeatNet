# POC-MEMO · HeatNet Proof-of-Concept Decision Memo

## Objective
Validate that a geometry-aware, physics-informed Graph Neural Operator trained on ~250 (minimum 120) open-source 2D OpenFOAM conjugate heat transfer simulations can predict spatial temperature fields and peak hot spots on unseen heat-sink geometries with `< 5%` relative $L_2$ error, `< 2 K` peak MAE, and `>= 100×` speed-up over CFD.

## Scope Guardrails
- **In Scope:** 2D steady-state CHT (Aluminium heat sink, Air cooling), 7-parameter design space, automated OpenFOAM pipeline, 5-term physics-informed GNO, baseline comparisons (OpenFOAM, POD-Galerkin, U-Net, optional FNO, data-only ablation), interactive dashboard, and top-K CFD validation loop.
- **Out of Scope (Future Extension):** Full 3D transient multiphase CHT, temperature-dependent variable material properties beyond pilot verification, and proprietary industrial CAD datasets.

## Key Technical Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| Compute bottleneck generating 250 CFD cases | Delayed training | Enforce `120`-case fallback milestone first; run independent cases in parallel across CPU/HPC cores. |
| Mesh-node data leakage inflating test accuracy | Invalid scientific claims | Partition strictly by simulation configuration and reserve unseen geometry families + high heat flux for test. |
| Unstable PDE residual gradients early in training | Slow or divergent convergence | Warm up on `L_data` before ramping `λ2–λ4` physics/interface weights; apply gradient clipping. |
| Solver divergence at extreme parameter corners | Corrupted dataset | Run 10-case pilot across min/max corners first; quarantine failed cases via automated energy-balance QA. |

## Go / No-Go Criteria for Full Submission
1. Automated OpenFOAM pipeline produces ≥ 120 (target 250) QA-validated cases.
2. Physics-informed HeatNet outperforms the data-only ablation and U-Net baseline on unseen geometry families.
3. End-to-end screening + top-5 OpenFOAM verification demonstrates practical engineering acceleration.
