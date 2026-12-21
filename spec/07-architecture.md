# 07 · End-to-End System Architecture

## High-Level Data & Execution Flow

```text
Parametric Fin-Array Config (configs/default.yaml)
        │
        ▼
[1. Sampling & Meshing]  LHS Sampler ──► Feasibility Filter ──► Gmsh / blockMesh (2D Solid+Fluid)
        │
        ▼
[2. Parallel CFD & QA]   OpenFOAM Multi-Region CHT (HPC/CPU) ──► Residual & Energy Balance QA
        │
        ▼
[3. Graph Dataset]       VTK Parser ──► Mesh-to-Graph (Nodes, Edges, Interface Masks) ──► Split (70/10/20)
        │
        ▼
[4. HeatNet Training]    Encoder ──► Graph Neural Operator ──► Decoder ──► 5-Term Physics Loss
        │
        ▼
[5. Screening & Demo]    Fast Batch Inference (≥100×) ──► Hot-Spot Ranking ──► Top-K OpenFOAM Validation
```

## Tensor & Data Contracts

| Object | Shape / Schema | Description |
| :--- | :--- | :--- |
| `data.x` | `[N_nodes, F_node]` | `(x, y)`, `is_solid`, `is_fluid`, `k`, boundary flags, operating params |
| `data.edge_index` | `[2, N_edges]` | Undirected cell-face adjacency across solid, fluid, and interface |
| `data.edge_attr` | `[N_edges, 4]` | `(Δx, Δy, euclidean_dist, is_interface_edge)` |
| `data.y` | `[N_nodes, 1]` | Ground-truth OpenFOAM cell temperature `T` (Kelvin) |
| `data.u_aux` | `[N_nodes, 2]` | Fluid velocity `(u_x, u_y)` (zero in solid; training-time supervision) |
| `data.t_max` | `[1]` | Scalar peak temperature for `L_peak` and evaluation |
