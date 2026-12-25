#!/usr/bin/env bash
# HeatNet end-to-end reproduction (spec/04 + build plan Phase 1 -> 8).
#
#   bash scripts/reproduce_demo.sh              # gates + data + training + benchmark
#   SCREEN=1 bash scripts/reproduce_demo.sh     # additionally run design screening
#
# Every step loads its parameters from configs/default.yaml — nothing is
# hardcoded here. Requires: python env from check_env (gmsh works without
# Docker/root; the CFD backend comes from cfd.backend in the config).
set -euo pipefail
cd "$(dirname "$0")/.."

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"
PY="${PYTHON:-python3}"
STEPS=11

step() {
  echo
  echo "================================================================"
  echo "  $1/${STEPS}  $2"
  echo "================================================================"
}

step 1  "Environment gate (Gate 1)"
"$PY" scripts/check_env.py

step 2  "Parameter sampling (250 cases -> manifest.csv)"
"$PY" scripts/sample_parameters.py --n-cases 250

step 3  "Mesh generation (resumable; skips completed cases)"
"$PY" scripts/generate_meshes.py --missing --workers 2

step 4  "Mesh independence study (Gate 2 support)"
"$PY" scripts/mesh_independence.py

step 5  "CFD batch (backend from configs/default.yaml: cfd.backend)"
"$PY" scripts/run_cfd_batch.py --workers 2

step 6  "Independent QA validation (Gate 3: >=120 valid cases)"
"$PY" scripts/validate_cfd_qa.py

step 7  "Mesh -> graph dataset + leakage-free splits (Gate 4)"
"$PY" scripts/build_dataset.py

step 8  "Unit + contract tests (includes Gate 5 overfit)"
"$PY" -m pytest tests/ -q

step 9  "Training (heatnet_full + data-only ablation)"
"$PY" scripts/train.py --experiment heatnet_full
"$PY" scripts/train.py --experiment heatnet_data_only

step 10 "Baselines (POD / U-Net / FNO) + benchmark (Gate 6)"
"$PY" scripts/train_baselines.py --models pod unet fno
"$PY" scripts/evaluate.py

step 11 "Design screening"
if [[ "${SCREEN:-0}" == "1" ]]; then
  "$PY" scripts/screen_designs.py --verify-cfd
else
  echo "(set SCREEN=1 to also run CFD verification of the top-K)"
  "$PY" scripts/screen_designs.py
fi

echo
echo "All steps complete. Launch the dashboard with:"
echo "    streamlit run src/app/dashboard.py"
