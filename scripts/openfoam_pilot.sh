#!/usr/bin/env bash
# HeatNet — real-OpenFOAM pilot (Phases 2-3 smoke test on Docker)
#
# The committed configs/default.yaml keeps cfd.backend=synthetic (the built-in
# finite-volume fallback used for development/CI without Docker). This script
# runs the *ground-truth* path: it derives a throwaway config with
# cfd.backend=docker (image pinned in configs/default.yaml), verifies the
# Docker/OpenFOAM probe, meshes pilot cases through gmshToFoam +
# splitMeshRegions + checkMesh, checks the split-region patch names, then
# solves them with chtMultiRegionSimpleFoam and reports the Phase-3 QA rows.
#
# Usage:
#   bash scripts/openfoam_pilot.sh [N_PILOT_CASES]     # default: 5
#
# Requirements: Docker (daemon running) + `pip install -r requirements.txt`.
# A reusable docker-backend config is left at artifacts/openfoam-docker.yaml
# (git-ignored) for the full 120/250-case runs afterwards.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
N_PILOT="${1:-5}"

case "$N_PILOT" in
    ''|*[!0-9]*) echo "error: pilot case count must be a positive integer (got '${N_PILOT}')" >&2; exit 2 ;;
esac

command -v docker >/dev/null 2>&1 || {
    echo "error: docker CLI not found on PATH — install Docker Desktop / docker-ce first." >&2
    exit 1
}
docker info >/dev/null 2>&1 || {
    echo "error: docker daemon not reachable (docker info failed) — start Docker first." >&2
    exit 1
}

TMP_CFG="$(mktemp "${TMPDIR:-/tmp}/heatnet-openfoam-pilot.XXXXXX.yaml")"
trap 'rm -f "$TMP_CFG"' EXIT

echo "==> Deriving docker-backend config from configs/default.yaml"
"$PY" - "$TMP_CFG" <<'PYEOF'
import re
import shutil
import sys
from pathlib import Path

src = Path("configs/default.yaml").read_text(encoding="utf-8")
src, n = re.subn(r"(?m)^(\s*backend:\s*)synthetic\s*$", r"\1docker", src)
if n != 1:
    raise SystemExit("error: could not flip cfd.backend to docker in configs/default.yaml")
out = Path(sys.argv[1])
out.write_text(src, encoding="utf-8")
Path("artifacts").mkdir(parents=True, exist_ok=True)
shutil.copy(out, Path("artifacts/openfoam-docker.yaml"))
for line in src.splitlines():
    if re.match(r"\s*(backend|image|solver):", line):
        print(f"    {line.strip()}")
PYEOF

echo "==> Gate 1 probe against the docker backend (image + solver must resolve)"
"$PY" scripts/check_env.py --config "$TMP_CFG" --no-write

echo "==> Sampling ${N_PILOT} pilot cases -> artifacts/dataset/pilot_manifest.csv"
"$PY" scripts/sample_parameters.py --config "$TMP_CFG" --n-cases "$N_PILOT" \
    --output artifacts/dataset/pilot_manifest.csv

echo "==> Meshing pilot cases (gmshToFoam -> splitMeshRegions -> checkMesh, per region)"
"$PY" scripts/generate_meshes.py --config "$TMP_CFG" \
    --manifest artifacts/dataset/pilot_manifest.csv --pilot "$N_PILOT"

echo "==> Verifying split-region patch names against the CHT dictionaries"
"$PY" - <<'PYEOF'
import csv
import re
import sys
from pathlib import Path

EXPECTED = {
    "fluid": {"frontAndBack", "inlet", "top", "outlet", "fluid_to_solid"},
    "solid": {"frontAndBack", "heatedBase", "solidSides", "solid_to_fluid"},
}

def patch_names(path: Path) -> set:
    text = path.read_text(encoding="utf-8", errors="replace")
    # boundary entries look like:  <indent>name\n<indent>{  (after the count line)
    return set(re.findall(r"(?m)^\s+([A-Za-z_][\w]*)\s*$", text)) - {"FoamFile"}

rows = list(csv.DictReader(Path("artifacts/dataset/pilot_manifest.csv").open()))
pilots = [r["case_id"] for r in rows if str(r.get("is_pilot", "")).lower() in {"true", "1", "yes"}]
if not pilots:
    pilots = [rows[0]["case_id"]] if rows else []
if not pilots:
    sys.exit("error: pilot manifest has no pilot cases")

problems = []
for cid in pilots[:1]:
    for region, expected in EXPECTED.items():
        bpath = (Path("artifacts/dataset/raw_openfoam") / cid
                 / "constant" / region / "polyMesh" / "boundary")
        if not bpath.is_file():
            problems.append(f"{cid}/{region}: boundary file missing ({bpath})")
            continue
        found = patch_names(bpath)
        missing = expected - found
        print(f"    {cid}/{region}: patches={sorted(found)}")
        if missing:
            problems.append(f"{cid}/{region}: missing expected patches {sorted(missing)} "
                            "(splitMeshRegions interface naming drift?)")
if problems:
    for prob in problems:
        print(f"error: {prob}", file=sys.stderr)
    sys.exit(2)
print("    patch names OK for both regions.")
PYEOF

PILOT_IDS=()
while IFS= read -r cid; do
    [ -n "$cid" ] && PILOT_IDS+=(--case-id "$cid")
done < <("$PY" - <<'PYEOF'
import csv
rows = list(csv.DictReader(open("artifacts/dataset/pilot_manifest.csv")))
for r in rows:
    if str(r.get("is_pilot", "")).lower() in {"true", "1", "yes"}:
        print(r["case_id"])
PYEOF
)
if [ "${#PILOT_IDS[@]}" -eq 0 ]; then
    echo "error: no pilot case ids found in pilot_manifest.csv" >&2
    exit 1
fi

echo "==> Running chtMultiRegionSimpleFoam on the pilot cases (with Phase-3 QA)"
"$PY" scripts/run_cfd_batch.py --config "$TMP_CFG" \
    --manifest artifacts/dataset/pilot_manifest.csv "${PILOT_IDS[@]}"

echo "==> Pilot summary"
"$PY" - <<'PYEOF'
import csv
import json
from pathlib import Path

rows = list(csv.DictReader(Path("artifacts/dataset/pilot_manifest.csv").open()))
for r in rows:
    cid = r["case_id"]
    qa_path = Path("artifacts/dataset/raw_openfoam") / cid / "cfd_qa.json"
    runtime = ""
    if qa_path.is_file():
        try:
            runtime = f" runtime={json.loads(qa_path.read_text()).get('cfd_qa', {}).get('cfd_runtime_s', '?')}s"
        except Exception:
            pass
    print(f"    {cid}: status={r.get('status')} qa_status={r.get('qa_status')}{runtime}"
          + (f" reason={r.get('failure_reason')}" if r.get("failure_reason") else ""))
PYEOF

cat <<EOF

Pilot complete. Next steps for ground-truth data (reuse the docker config at
artifacts/openfoam-docker.yaml — flip configs/default.yaml the same way when
you are ready to make docker the committed default):

  # Milestone A — 120-case fallback, full real OpenFOAM ground truth
  ${PY} scripts/sample_parameters.py --config artifacts/openfoam-docker.yaml --n-cases 120
  ${PY} scripts/generate_meshes.py   --config artifacts/openfoam-docker.yaml --manifest artifacts/dataset/manifest.csv --all --workers 8
  ${PY} scripts/run_cfd_batch.py     --config artifacts/openfoam-docker.yaml --manifest artifacts/dataset/manifest.csv --workers 8

  # Milestone B — full 250 cases, then dataset + training + benchmark
  ${PY} scripts/sample_parameters.py --config artifacts/openfoam-docker.yaml --n-cases 250
  ${PY} scripts/build_dataset.py     --config artifacts/openfoam-docker.yaml
  ${PY} scripts/train.py             --config artifacts/openfoam-docker.yaml --experiment heatnet_full
  ${PY} scripts/evaluate.py          --config artifacts/openfoam-docker.yaml
  cp artifacts/reports/benchmark_summary.csv reports/benchmark_summary.csv
EOF
