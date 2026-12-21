# 05 · Demo Walkthrough & Review Video Script

## Purpose
A concise 3–5 minute technical walkthrough demonstrating HeatNet's scientific rigor, physics-informed accuracy, and computational speed-up for competition judges and reviewers.

## Scene-by-Scene Structure

| Segment | Duration | Visual on Screen | Key Message |
| :--- | :--- | :--- | :--- |
| 1. The Thermal Bottleneck | `0:00 – 0:40` | OpenFOAM mesh & slow solver terminal log | High-fidelity CHT CFD is accurate but too slow for broad multi-parameter design exploration. |
| 2. HeatNet Architecture | `0:40 – 1:25` | Mesh-to-graph diagram + 5-term physics loss | Operating directly on mesh graphs with PDE, boundary, interface, and peak losses avoids grid interpolation and enforces physics. |
| 3. Live Interactive Demo | `1:25 – 2:30` | Streamlit dashboard slider sweep | Changing fin height, spacing, inlet velocity, and heat flux updates 2D temperature fields and hot-spot alerts in milliseconds. |
| 4. Ground-Truth Validation | `2:30 – 3:20` | Side-by-side OpenFOAM vs. HeatNet vs. Error Map | Held-out unseen geometry test case showing `< 5%` relative $L_2$ error, `< 2 K` peak error, and `>= 100×` speed-up. |
| 5. Ablations & Open Science | `3:20 – 4:00` | Benchmark comparison table & GitHub repo | Physics loss outperforms data-only ablation and grid baselines; full OpenFOAM-to-GNO pipeline is open and reproducible. |
