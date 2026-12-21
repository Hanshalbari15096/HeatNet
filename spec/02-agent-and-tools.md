# 02 · Model Engine, Physics Losses & Baseline Tools

## HeatNet Graph Neural Operator Architecture
Unlike fixed-grid CNNs that require interpolation onto uniform grids, HeatNet operates directly on unstructured computational mesh graphs.

### 1. Input Representation
- Fin height, thickness, spacing, and fin count
- Mesh cell centroid coordinates `(x, y)`
- Fluid and solid region identifiers (`is_solid`, `is_fluid`)
- Material thermal conductivity $k$ and relevant physical properties
- Inlet fluid velocity, inlet temperature, applied heat flux, and boundary-condition flags
- Spatial cell-to-cell connectivity and interface edge markers

### 2. Three-Block Architecture
- **Encoder:** Node and edge MLPs transforming geometric, material, and boundary features into latent embeddings ($d = 128$).
- **Graph Neural Operator Processor:** Multi-layer message-passing / kernel-integration blocks with neighbourhood aggregation, multiscale spatial propagation, LayerNorm, GELU, and residual connections.
- **Decoder:** Reconstructs spatial temperature distribution $\hat{T}$ (and optional auxiliary fluid velocity $\hat{\mathbf{u}}$), from which peak temperature, thermal gradients, and hot-spot coordinates are derived.

## Physics-Informed Composite Loss
Governing steady-state equations:
- **Solid heat conduction:** $\nabla \cdot (k_s \nabla T_s) + Q = 0$
- **Fluid energy transport (constant-property):** $\rho c_p (\mathbf{u} \cdot \nabla T_f) = \nabla \cdot (k_f \nabla T_f)$

Training objective:
$$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{data}} + \lambda_2 \mathcal{L}_{\text{physics}} + \lambda_3 \mathcal{L}_{\text{boundary}} + \lambda_4 \mathcal{L}_{\text{interface}} + \lambda_5 \mathcal{L}_{\text{peak}}$$

- **Data Loss:** Minimises error against OpenFOAM CFD temperature fields.
- **Physics Loss:** Penalises discrete graph PDE residuals (using training-time CFD velocity or auxiliary predicted velocity; **no CFD solve at inference**).
- **Boundary Loss:** Enforces inlet temperature, wall conditions, and base heat flux.
- **Interface Loss:** Enforces temperature and heat-flux continuity across solid-fluid interfaces.
- **Peak Loss:** Improves accuracy on critical maximum temperatures and hot-spot regions.

## Reference Baselines & Ablations

| Method | Role |
| :--- | :--- |
| OpenFOAM CFD | Numerical ground-truth reference |
| POD-Galerkin | Traditional reduced-order modelling baseline |
| U-Net | Conventional uniform-grid deep learning baseline |
| Fourier Neural Operator (FNO) | Optional neural operator baseline |
| HeatNet (No Physics Loss) | Data-driven ablation baseline |
| Proposed HeatNet | Physics-informed, geometry-aware surrogate |
