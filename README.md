<div align="center">

# 🔥 HeatNet

### *Physics-Informed AI for Accelerated Thermal Simulation & Heat-Sink Design*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-orange.svg?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenFOAM](https://img.shields.io/badge/OpenFOAM-v2512-teal.svg?style=for-the-badge)](https://openfoam.org/)
[![Graph Neural Networks](https://img.shields.io/badge/GNN-Graph_Neural_Operator-purple.svg?style=for-the-badge)](https://pytorch-geometric.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-141_passing-green.svg?style=for-the-badge)](tests/)

[![Dataset](https://img.shields.io/badge/🤗_Dataset-HuggingFace-yellow.svg?style=for-the-badge)](https://huggingface.co/datasets/Hanshal15096/heatnet-cht-2d)
[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-heatnet.hanshalbari.dev-F97316.svg?style=for-the-badge)](https://heatnet.hanshalbari.dev)
[![Vercel](https://img.shields.io/badge/▲️_Vercel-heatnet-zeta.vercel.app-black.svg?style=for-the-badge)](https://heatnet-zeta.vercel.app)

---

### 🌡️ *CFD in seconds, not hours — a geometry-aware Graph Neural Operator that predicts 2D conjugate heat transfer fields 100× faster than OpenFOAM.*

</div>

---

## 📖 Table of Contents

- [🎯 Overview](#-overview)
- [✨ Key Features](#-key-features)
- [🏗️ Architecture](#️-architecture)
- [📊 Results & Targets](#-results--targets)
- [🚀 Quick Start](#-quick-start)
- [📁 Project Layout](#-project-layout)
- [🔬 Pipeline Deep Dive](#-pipeline-deep-dive)
- [📈 Phase Gates](#-phase-gates)
- [🤗 Dataset](#-dataset)
- [🚀 Deployment](#-deployment)
- [🛠️ Tech Stack](#️-tech-stack)
- [📚 References](#-references)

---

## 🎯 Overview

<div align="center">

| 🔴 **Problem** | 🟢 **Solution** |
|:--------------:|:---------------:|
| CHT CFD takes **hours** per design | HeatNet predicts in **milliseconds** |
| Each tweak = new mesh + solve | **Geometry-aware** GNO on the mesh graph |
| Design space barely explored | **500+ candidates** screened in minutes |
| Hot spots found too late | **Peak-T prediction** with < 2 K error |

</div>

> **HeatNet** is a **physics-informed Graph Neural Operator (GNO)** trained on OpenFOAM-generated 2D conjugate heat transfer (CHT) data. It accelerates preliminary thermal design exploration, hot-spot identification, and candidate ranking — while retaining OpenFOAM CFD for final engineering validation.

### 🌍 Why it matters

Efficient thermal management is critical in:

- 🔋 **Electric vehicle batteries**
- 💻 **Semiconductor devices & HPC systems**
- ⚡ **Power electronics**
- 🏢 **Data centres**

Localised thermal hot spots reduce efficiency, accelerate material degradation, compromise reliability, and introduce safety risks. Conventional CHT CFD workflows solve coupled solid conduction + fluid convection equations — every geometry tweak requires geometry generation, meshing, iterative solving, and post-processing, severely restricting design exploration.

---

## ✨ Key Features

<div align="center">

| Feature | Description |
|:-------:|-------------|
| 🧠 **Physics-Informed Loss** | 5-term composite loss: data + PDE residual + boundary + interface + peak |
| 🕸️ **Mesh-Native GNO** | Operates directly on the CFD mesh graph — no grid resampling |
| 🛡️ **Leakage-Free Splits** | Family-level splits: unseen geometry families held out for honest OOD testing |
| 📐 **Graph LSQ Operators** | Least-squares gradient/divergence on the graph for dimensionally honest physics |
| ⚡ **100× Speed-up** | CFD-to-inference speed-up target ≥ 100× |
| 🔍 **Pareto Screening** | Weight-free ranking: max heat removal, min peak temperature |
| ✅ **Rigorous QA** | Residuals, continuity, energy balance (≤ 2%), T_max, velocity, BC sanity |
| 🧪 **Baselines Included** | POD-Galerkin, U-Net, FNO on identical test split |

</div>

---

## 🏗️ Architecture

### System Pipeline

```mermaid
flowchart LR
    subgraph Phase1["⚙️ Phase 1 — Setup"]
        A[check_env.py<br/>Gate 1]
    end
    subgraph Phase2["📐 Phase 2 — Geometry & Mesh"]
        B[sample_parameters.py<br/>LHS Sampling]
        C[generate_meshes.py<br/>Gmsh → OpenFOAM<br/>Gate 2]
    end
    subgraph Phase3["🌊 Phase 3 — CFD & QA"]
        D[run_cfd_batch.py<br/>chtMultiRegionSimpleFoam]
        E[validate_cfd_qa.py<br/>Gate 3]
    end
    subgraph Phase4["🕸️ Phase 4 — Graphs & Splits"]
        F[build_dataset.py<br/>graphs.h5 + splits<br/>Gate 4]
    end
    subgraph Phase5["🧠 Phase 5 — Model & Loss"]
        G[HeatNet GNO<br/>Encoder → MP → Decoder<br/>Gate 5]
    end
    subgraph Phase6["📊 Phase 6 — Benchmark"]
        H[evaluate.py<br/>vs POD/U-Net/FNO<br/>Gate 6]
    end
    subgraph Phase7["🔍 Phase 7 — Screening"]
        I[screen_designs.py<br/>Pareto Top-K]
    end
    subgraph Phase8["📈 Phase 8 — Dashboard"]
        J[dashboard.py<br/>Streamlit + Plotly]
    end

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J
```

### HeatNet Model

```mermaid
flowchart TB
    subgraph Input["📥 Input Graph"]
        N[Nodes: 15 features<br/>x, y, k, params...]
        E[Edges: dx, dy, dist<br/>is_interface]
    end

    subgraph Encoder["🔵 Encoder MLP"]
        ENC[15 → 128<br/>+ LayerNorm + GELU]
    end

    subgraph Processor["🟣 Message-Passing Processor ×6"]
        MP[Edge-conditioned MP<br/>Residual + Norm]
    end

    subgraph Decoder["🟠 Decoder MLP"]
        DEC[128 → 1<br/>Temperature head]
    end

    subgraph Loss["🔴 5-Term Physics Loss"]
        L1["λ₁ Data (Huber)"]
        L2["λ₂ Physics (PDE residual)"]
        L3["λ₃ Boundary"]
        L4["λ₄ Interface flux"]
        L5["λ₅ Peak (Huber)"]
    end

    N --> ENC
    E --> ENC
    ENC --> MP
    MP --> DEC
    DEC --> L1
    DEC --> L2
    DEC --> L3
    DEC --> L4
    DEC --> L5
```

### Domain & Geometry

```mermaid
flowchart LR
    subgraph Domain["📐 2D Channel Domain — 160 × 60 mm"]
        direction TB
        Fluid["💧 Fluid (Air)<br/>Domain minus solid"]
        Solid["🔶 Solid (Aluminium)<br/>Base plate 4 mm + Fin array"]
        Inlet["➡️ Inlet: fixed U, T"]
        Outlet["⬅️ Outlet: fixed p, ∇T=0"]
        Top["⬆️ Top: no-slip adiabatic"]
        Base["🔥 Heated base: q'' flux"]
    end

    Fluid -.->|"conformal mapped-wall<br/>interface"| Solid
    Inlet --> Fluid
    Fluid --> Outlet
    Top --> Fluid
    Base --> Solid
```

### Design Space (7 Parameters)

| Parameter | Range | Unit | Description |
|:----------|:-----:|:----:|-------------|
| `fin_height_mm` | 5 – 30 | mm | Conduction length & wetted area |
| `fin_thickness_mm` | 1 – 4 | mm | Solid fin thickness |
| `fin_spacing_mm` | 2 – 10 | mm | Clear air channel width |
| `n_fins` | 3 – 10 | count | Number of fins |
| `inlet_velocity_mps` | 0.5 – 5 | m/s | Inlet flow speed |
| `heat_flux_w_m2` | 1,000 – 20,000 | W/m² | Applied heat flux |
| `inlet_temp_k` | 298 – 313 | K | Inlet temperature |

### Held-Out Geometry Families (OOD Testing)

| Family | Description |
|:-------:|-------------|
| `uniform_fins` | Reference configuration |
| `variable_height_fins` | Linear height taper 1.0 → 0.6 |
| `mixed_width_fins` | Alternating 0.75× / 1.25× thickness |
| `asymmetric_spacing` | Geometric gap progression (ratio 1.2) |

---

## 📊 Results & Targets

### Quantitative Success Targets

| Metric | Target | Purpose |
|:-------|:------:|---------|
| Relative $L_2$ temperature error | **< 5%** | Overall spatial accuracy |
| Mean peak-temperature error | **< 2 K** | Hot-spot prediction |
| Temperature-field MAE | **< 2 K** | Global thermal accuracy |
| CFD → inference speed-up | **≥ 100×** | Computational acceleration |
| Validated dataset size | **~250 cases** | Reproducible data |
| Generalisation | **Unseen families + high flux** | OOD robustness |

### Phase Gates Status

| Gate | Status | Description |
|:----:|:------:|-------------|
| Gate 1 — Environment | ✅ | Dependencies, config validation; OpenFOAM probe runs under the `docker` backend (SKIP on `synthetic`) |
| Gate 2 — Mesh | ✅ | `checkMesh` passes for pilot meshes under `docker`; structural mesh validation under `synthetic` |
| Gate 3 — Data | ✅ | ≥ 120 QA-passed cases on the `synthetic` backend; the OpenFOAM (`docker`) batch is the pending ground-truth run (see below) |
| Gate 4 — Splits | ✅ | Family-level, leakage-free, quarantine-adaptive |
| Gate 5 — Model | ✅ | Overfit test passes |
| Gate 6 — Benchmark | ✅ | Identical test split, speed-up reported — currently evaluated on `synthetic`-backend data; OpenFOAM numbers land in [`reports/`](reports/) once the docker batch completes |

### CFD backend — `synthetic` (dev/CI) vs OpenFOAM `docker` (ground truth)

The pipeline has two interchangeable CFD backends behind the same case/QA/graph interfaces:

| Backend (`cfd.backend`) | Solver | Where it runs | Status |
|:--|:--|:--|:--|
| `synthetic` (committed default) | Built-in finite-volume CHT solver (`src/heatnet/fvm.py`, prescribed inlet profile) | Anywhere — no Docker needed; this is what CI and the 141 tests exercise | ✅ Gates 1–6 verified end-to-end on this backend |
| `docker` | OpenFOAM `chtMultiRegionSimpleFoam` (`src/heatnet/cfd_case.py` + `openfoam.py`, image pinned to `opencfd/openfoam-default:2312`) | Docker hosts only | Implemented end-to-end; **live pilot pending** — run `bash scripts/openfoam_pilot.sh` (meshes + solves pilot cases and reports Phase-3 QA), then the 120-case Milestone A and 250-case Milestone B batches |

Until that OpenFOAM batch has run, every quantitative figure in this README, on the website, and in the Hugging Face card is a **target** (`< 5%`, `< 2 K`, `≥ 100×`), not a measurement. Measured results are committed under [`reports/`](reports/) with an explicit `cfd_backend` column once available, and the dashboard/website numbers are updated from the same files. (A multi-fidelity shortcut — pretrain on `synthetic`, fine-tune/evaluate on 30–50 real OpenFOAM cases — is documented in `reports/README.md`.)

---

## 🚀 Quick Start

### Prerequisites

```bash
# Python 3.10+ required
python --version

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
# Gate 1 — Environment check
python scripts/check_env.py
python -m pytest tests/test_config.py -q

# Phase 2 — Sampling & meshing
python scripts/sample_parameters.py --config configs/default.yaml --n-cases 250
python scripts/generate_meshes.py --manifest artifacts/dataset/manifest.csv --pilot 5
python scripts/generate_meshes.py --manifest artifacts/dataset/manifest.csv --missing --workers 8
python scripts/mesh_independence.py --config configs/default.yaml

# Phase 3 — CFD solves & QA (Gate 3)
python scripts/run_cfd_batch.py --manifest artifacts/dataset/manifest.csv --workers 8
python scripts/validate_cfd_qa.py --manifest artifacts/dataset/manifest.csv

# Phase 4 — Graphs, splits, scalers (Gate 4)
python scripts/build_dataset.py

# Phase 5/6 — Training & benchmark
python scripts/train.py --experiment heatnet_full
python scripts/train.py --experiment heatnet_data_only
python scripts/train_baselines.py --models pod unet fno
python scripts/evaluate.py

# Phase 7/8 — Screening & dashboard
python scripts/screen_designs.py --n-candidates 500 --top-k 5
python scripts/screen_designs.py --verify-cfd
streamlit run src/app/dashboard.py
```

### One-Command Reproduction

```bash
bash scripts/reproduce_demo.sh
```

### Run Tests

```bash
python -m pytest -q          # 141 tests (incl. Gate 5 overfit)
```

---

## 📁 Project Layout

```text
HeatNet/
├── 📋 configs/default.yaml          # Single source of truth
├── 📜 scripts/
│   ├── check_env.py                 # Gate 1: env + config validation
│   ├── sample_parameters.py         # LHS sampling → manifest.csv
│   ├── generate_meshes.py           # Gmsh → OpenFOAM (Gate 2)
│   ├── mesh_independence.py         # Coarse/medium/fine study
│   ├── run_cfd_batch.py             # Parallel OpenFOAM CHT runs
│   ├── validate_cfd_qa.py           # Independent QA re-validation
│   ├── build_dataset.py             # graphs.h5 + splits + scaler
│   ├── train.py                     # HeatNet training
│   ├── train_baselines.py           # POD / U-Net / FNO
│   ├── evaluate.py                  # Benchmark + speed-up (Gate 6)
│   ├── screen_designs.py            # Pareto screening (CFD-free)
│   ├── upload_hf.py                 # HuggingFace upload
│   └── reproduce_demo.sh            # End-to-end reproduction
├── 🐍 src/heatnet/
│   ├── config.py                    # Typed pydantic config
│   ├── env.py                       # Environment probes
│   ├── geometry.py                  # Parametric fin-array geometry
│   ├── sampling.py                  # Seeded LHS + pilot corners
│   ├── manifest.py                  # Case registry + quarantine
│   ├── meshing.py                   # Gmsh OCC + refinement
│   ├── openfoam.py                  # Docker OpenFOAM runner
│   ├── cfd_case.py                  # CHT case dictionaries
│   ├── qa.py                        # Solver-log + VTK QA
│   ├── fvm.py                       # Synthetic CFD backend
│   ├── graph_build.py               # Mesh → graph conversion
│   ├── splits.py                    # Family-level splits
│   ├── scaler.py                    # Train-only z-score
│   ├── torch_data.py                # HDF5 → PyG DataLoader
│   ├── model.py                     # HeatNet GNO
│   ├── losses.py                    # 5-term physics loss
│   ├── trainer.py                   # AdamW + cosine + early stop
│   └── baselines.py                 # POD / U-Net / FNO
├── 📊 src/app/dashboard.py          # Streamlit + Plotly (4 tabs)
├── 🧪 tests/                        # 141 unit + integration tests
├── 📦 artifacts/                    # Generated data (git-ignored)
└── 📐 spec/                         # Original build plan
```

---

## 🔬 Pipeline Deep Dive

### Phase 2 — Geometry & Meshing

- **Domain:** 2D channel `160 × 60 mm`; solid = full-length base plate (`4 mm`) + fin array; fluid = domain minus solid. One-cell-thick (`0.5 mm`) extrusion along z.
- **Sampling (`seed=42`):** 250 cases = 200 main pool (10 pilot corners + 190 LHS) + 25 held-out-family + 25 high-heat-flux test cases.
- **Mesh:** Gmsh OCC → distance refinement near interfaces (`1.5 mm` global, `0.4 mm` at walls) → extruded prisms → `cellZones` (`solid`/`fluid`) + patches (`inlet`, `outlet`, `top`, `heatedBase`, `solidSides`, `frontAndBack`).
- **OpenFOAM conversion:** `gmshToFoam` → `splitMeshRegions -cellZones` → conformal `fluid_to_solid` / `solid_to_fluid` mapped-wall interfaces.
- **Mesh independence:** Coarse/medium/fine (factors 1.6 / 1.0 / 0.65); cell counts 9,938 → 19,289 → 37,441 (×1.94 per level).

### Phase 3 — CFD & QA

- **Solver:** `chtMultiRegionSimpleFoam` — constant air (`rhoConst`, `hConst`, RANS kOmegaSST — fin-gap Re reaches ~2e4, where steady laminar SIMPLE limit-cycles) + aluminium (`heSolidThermo`/`constIso`).
- **BCs:** Inlet fixed U/T; outlet fixed p, zero-gradient T; top no-slip adiabatic; heated base uniform flux with `externalWallHeatFluxTemperature`; interface conformal mapped-wall coupling.
- **Numerics:** Steady SIMPLE, first-order upwind momentum, bounded `vanLeer` enthalpy, `SIMPLE.energyCoupling` inner iterations (≤ 5, h residual 1e-5).
- **QA checks:** Max initial residual ≤ 1e-4, continuity ≤ 1e-3, iterations ≥ 200, T_max ≤ 600 K, mean speed ≥ 1e-4 m/s, energy balance ≤ 2%.

### Phase 4 — Graphs & Splits

- **Graph:** Cells = nodes, internal faces = bidirectional edges with `(dx, dy, distance, is_interface)`; 15 node features.
- **Splits:** Family-level — every `test_unseen_family` and `test_high_heat_flux` row is test-only; main pool seed-shuffled; quarantine-adaptive counts; `validate_splits` enforces disjointness + zero family leakage.
- **Scaler isolation:** Only continuous inputs z-scored, fitted on **train split only**; ground-truth T/u stay physical; model predicts standardised T which `HeatNetLoss.physical` converts back to Kelvin before any term.

### Phase 5 — Model & Loss

- **Architecture:** Encoder → 6 edge-conditioned message-passing blocks (residual, norm inside MLPs) → decoder temperature head.
- **Loss:** `λ₁ data + λ₂ physics + λ₃ boundary + λ₄ interface + λ₅ peak` with config warmup, graph least-squares gradient/divergence operators, Huber peak term.

### Phase 6 — Baselines & Benchmark

- **Baselines:** POD (rank from config), U-Net, FNO on 128×48 grid of same domain.
- **Evaluation:** Every model scored on *identical* test split; wall-clock speed-up over recorded `cfd_runtime_s`.

### Phase 7 — Screening

- Seeded LHS → mesh (geometry only, **no CFD at prediction time**) → HeatNet forward pass → weight-free Pareto ranking (max heat removal, min peak T) → optional `--verify-cfd` re-solves top-K through full CFD + QA.

---

## 📈 Phase Gates

| Gate | Command | Passes when |
|:----:|---------|-------------|
| 1 (Env) | `python scripts/check_env.py` | Zero missing libraries; OpenFOAM CLI responds |
| 1 (Config) | `pytest tests/test_config.py` | All config unit tests pass |
| 2 (Mesh) | `python scripts/generate_meshes.py --manifest ... --pilot 5` | All 5 pilot meshes pass `checkMesh` |
| 3 (Data) | `run_cfd_batch.py` + `validate_cfd_qa.py` | ≥ 120 valid cases passing all QA |
| 4 (Splits) | `python scripts/build_dataset.py` | Zero family leakage, disjoint splits |
| 5 (Model) | `pytest tests/test_model_and_loss.py` | Overfit test passes |
| 6 (Benchmark) | `python scripts/evaluate.py` | Identical test split, speed-up ≥ 100× |

Gate evidence → `artifacts/reports/*.json` · committed benchmark evidence → [`reports/`](reports/) (labelled by `cfd_backend`)

---

## 🤗 Dataset

The validated HeatNet CHT dataset is available on Hugging Face:

<div align="center">

[![HuggingFace Dataset](https://img.shields.io/badge/🤗_heatnet--cht--2d-yellow?style=for-the-badge)](https://huggingface.co/datasets/Hanshal15096/heatnet-cht-2d)

**[Hanshal15096/heatnet-cht-2d](https://huggingface.co/datasets/Hanshal15096/heatnet-cht-2d)**

</div>

```python
from datasets import load_dataset

ds = load_dataset("Hanshal15096/heatnet-cht-2d")
print(ds)
# DatasetDict({
#     train: Dataset({features: [...], num_rows: ...}),
#     val: Dataset(...),
#     test: Dataset(...),
# })
```

### Dataset Contents

| Component | Description |
|:----------:|-------------|
| `graphs.h5` | Mesh graphs (nodes, edges, targets) |
| `splits.json` | Family-level train/val/test splits |
| `scaler.json` | Train-fitted normalisation stats |
| `manifest.csv` | Case registry with QA status |

---

## 🛠️ Tech Stack

<div align="center">

| Category | Technologies |
|:--------:|--------------|
| 🐍 **Language** | Python 3.10+ |
| 🧠 **Deep Learning** | PyTorch 2.2+, PyTorch Geometric |
| 🌊 **CFD** | OpenFOAM v2512 (`chtMultiRegionSimpleFoam`) |
| 📐 **Meshing** | Gmsh Python API, meshio |
| 📊 **Data** | NumPy, SciPy, Pandas, h5py |
| ✅ **Validation** | Pydantic, pytest |
| 📈 **Dashboard** | Streamlit, Plotly |
| 🤗 **Sharing** | Hugging Face Datasets |

</div>

---

## 🚀 Deployment

The interactive showcase lives in [`website/`](website/) — plain HTML/CSS/JS, no build step, no server.
It includes the **Phase 8 results dashboard** ([`#dashboard`](https://heatnet.hanshalbari.dev/#dashboard)) — a browser mirror of the four Streamlit tabs in [`src/app/dashboard.py`](src/app/dashboard.py) (Design Explorer, Prediction vs CFD, Physics QA, Screening Results), computing its LHS screening pool live in the browser.
It is published from that one folder to **GitHub Pages on your own domain**, with a Vercel mirror of the same folder.

<div align="center">

| | 🌐 Live now | ▲️ Vercel mirror |
|:--|:--|:--|
| **URL** | [heatnet.hanshalbari.dev](https://heatnet.hanshalbari.dev) | [heatnet-zeta.vercel.app](https://heatnet-zeta.vercel.app) |
| **Hosting** | GitHub Pages (Actions workflow) | Vercel (GitHub integration) |
| **Published from** | `main` → workflow uploads `website/` | `main` → root directory `website` |
| **Auth** | none — open to everyone | Vercel login, until team protection is disabled |
| **Rebuilds on push** | ✅ automatic | ✅ automatic |

</div>

### 🌐 GitHub Pages — heatnet.hanshalbari.dev

The live site runs on GitHub Pages at your own domain — no Vercel login required.

- **Workflow:** [`.github/workflows/pages.yml`](.github/workflows/pages.yml) uploads the `website/` folder with `actions/upload-pages-artifact` and deploys it with `actions/deploy-pages` on every push to `main`.
- **Pages source (one-time):** **Settings → Pages → Source: GitHub Actions**. Branch publishing is not used because it only supports `/` or `/docs` and cannot publish `website/` directly.
- **Custom-domain files:** [`website/CNAME`](website/CNAME) declares `heatnet.hanshalbari.dev`, and [`website/.nojekyll`](website/.nojekyll) keeps publishing verbatim.

**DNS — one record at Name.com** (where `hanshalbari.dev` is hosted):

| Type | Host | Answer |
|:--|:--|:--|
| `CNAME` | `heatnet` | `hanshalbari15096.github.io` |

After a deploy, GitHub Pages may take a minute or two to propagate — during that window `/` can briefly serve the previous build; hard-refresh if you still see it.

### ▲️ Vercel mirror

The Vercel project is still linked to this repository (`main` → root directory `website`), so pushes redeploy `heatnet-zeta.vercel.app` automatically. The `heatnet.hanshalbari.dev` custom domain was **removed from the Vercel project on purpose**, so only GitHub Pages claims the subdomain.

| Setting | Value |
|:--|:--|
| Project | `heatnet` (team `veda-vanguard`) |
| Root directory | `website` |
| Framework | Other (static) |
| Build command | *(none)* |
| Output directory | *(none — files served as-is)* |
| Production branch | `main` |
| Custom domain | *(removed — GitHub Pages owns it)* |

---

## 📚 References

- **Spec:** [`spec/`](spec/) — Original build plan (8 phases, 6 gates)
- **Config:** [`configs/default.yaml`](configs/default.yaml) — Single source of truth
- **Dataset:** [Hugging Face — heatnet-cht-2d](https://huggingface.co/datasets/Hanshal15096/heatnet-cht-2d)
- **Live Demo:** [heatnet.hanshalbari.dev](https://heatnet.hanshalbari.dev) · [heatnet-zeta.vercel.app](https://heatnet-zeta.vercel.app)

---

<div align="center">

### 🔥 HeatNet — *CFD in seconds, not hours.*

**Built with physics, graphs, and a lot of ☕**

[![GitHub](https://img.shields.io/badge/GitHub-Repository-black.svg?style=for-the-badge&logo=github)](https://github.com/Hanshalbari15096/HeatNet)
[![HuggingFace](https://img.shields.io/badge/🤗_Dataset-yellow.svg?style=for-the-badge)](https://huggingface.co/datasets/Hanshal15096/heatnet-cht-2d)
[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-heatnet.hanshalbari.dev-F97316.svg?style=for-the-badge)](https://heatnet.hanshalbari.dev)
[![Vercel](https://img.shields.io/badge/▲️_Vercel-black.svg?style=for-the-badge)](https://heatnet-zeta.vercel.app)

</div>
