# 00 · HeatNet Overview

## Project Identity
- **Full Title:** HeatNet: A Physics-Informed Graph Neural Operator for Accelerated Conjugate Heat Transfer Simulation and Thermal Design Exploration
- **Short Title:** HeatNet: Physics-Informed AI for Accelerated Thermal Simulation and Heat-Sink Design
- **Domain:** AI for Engineering / Computational Science and Engineering / Scientific Machine Learning
- **Keywords:** Physics-Informed AI, Computational Fluid Dynamics (CFD), Graph Neural Operators, Conjugate Heat Transfer (CHT), High-Performance Computing (HPC), Deep Learning, Thermal Management, Surrogate Modelling.

## Scientific Problem
Efficient thermal management is critical in electric vehicle batteries, semiconductor devices, HPC systems, power electronics, and data centres. Localised thermal hot spots reduce efficiency, accelerate material degradation, compromise reliability, and introduce safety risks.

Conventional Conjugate Heat Transfer (CHT) CFD workflows numerically solve coupled solid heat conduction and fluid convection equations. Each geometry or operating-condition tweak requires geometry generation, meshing, iterative solving, and post-processing—severely restricting design exploration.

## Core Thesis
HeatNet introduces a **geometry-aware, physics-informed Graph Neural Operator (GNO)** trained on OpenFOAM-generated 2D CHT simulation data. It accelerates preliminary thermal design exploration, hot-spot identification, and candidate ranking while retaining conventional OpenFOAM CFD for final engineering validation.

## Quantitative Success Targets

| Evaluation Metric | Proposed Target | Purpose |
| :--- | :--- | :--- |
| Relative $L_2$ temperature-field error | `< 5%` | Overall spatial prediction accuracy |
| Mean absolute peak-temperature error | `< 2 K` | Critical hot-spot prediction |
| Temperature-field MAE | `< 2 K` | Global thermal accuracy |
| CFD-to-inference speed-up | `>= 100×` | Computational acceleration |
| Validated dataset size | `~250` cases (`120` fallback) | Reproducible scientific data availability |
| Generalisation | Unseen geometry families & high heat flux | Out-of-distribution robustness |
