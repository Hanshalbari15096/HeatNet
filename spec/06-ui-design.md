# 06 · Interactive Thermal Dashboard UI Specification

## Design Direction
- **Aesthetic:** Clean scientific engineering workbench using the HeatNet thermal palette (deep midnight navy `#0D1B2A`, computational slate blue `#1B4965`, thermal orange `#F97316`, soft off-white canvas `#F8FAFC`).
- **Framework:** `Streamlit` + `Plotly` (rapid scientific deployment) with clean modular callbacks.

## Core Views & Components

### View 1: Live Thermal Design Explorer
- **Left Control Rail:** Interactive sliders for all 7 parameters within validated bounds:
  - Fin height (`5–30 mm`), Fin thickness (`1–4 mm`), Fin spacing (`2–10 mm`), Number of fins (`3–10`)
  - Inlet velocity (`0.5–5 m/s`), Applied heat flux (`1,000–20,000 W/m²`), Inlet temperature (`298–313 K`)
- **Primary Canvas:** Interactive 2D Plotly contour/mesh heatmap of predicted spatial temperature $T(x, y)$ with overlaid fin outlines and a pulsing hot-spot crosshair at $(x_{\text{max}}, y_{\text{max}})$.
- **Top KPI Strip:** Predicted Peak Temperature ($T_{\text{max}}$), Mean Temperature, Thermal Gradient, and Inference Latency (ms).

### View 2: Ground-Truth Verification Inspector
- Dropdown selector for held-out test cases (including unseen geometry families and high-heat-flux regimes).
- Three synchronized panels: **OpenFOAM Ground Truth**, **HeatNet Prediction**, and **Absolute Error Map ($|\hat{T} - T|$)** with exact Relative $L_2$ and Peak MAE readouts.

### View 3: Benchmark & Ablation Explorer
- Interactive bar/scatter charts comparing OpenFOAM, POD-Galerkin, U-Net, FNO, HeatNet (no physics), and Proposed HeatNet across accuracy vs. runtime speed-up.
