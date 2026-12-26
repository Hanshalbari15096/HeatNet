#!/usr/bin/env python
"""Phase 3: parallel OpenFOAM CHT batch runner.

Usage (spec/04-commands-and-skills.md):
    python scripts/run_cfd_batch.py --manifest artifacts/dataset/manifest.csv --workers 8

Each selected case is prepared in its own directory under ``artifacts/dataset/raw_openfoam``:
  1. verify the Phase-2 split region meshes exist; scale legacy mm meshes to metres if needed,
  2. write the CHT dictionaries/fields (``heatnet.cfd_case.write_case_setup``),
  3. run changeDictionary, chtMultiRegionSimpleFoam (wall-clock + in-container timeout),
  4. export ASCII VTK for both regions,
  5. compute Phase-3 QA metrics (residuals, continuity, energy balance, temperature, velocity),
  6. update manifest.csv and write ``<case>/cfd_qa.json``.

Failures are quarantined: ``status=failed`` / ``qa_status=fail`` / ``failure_reason``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heatnet.cfd_case import ensure_fluid_wall_patch_types, write_case_setup  # noqa: E402
from heatnet.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from heatnet.fvm import run_synthetic_case  # noqa: E402
from heatnet.manifest import read_manifest, update_manifest  # noqa: E402
from heatnet.openfoam import (  # noqa: E402
    _first_fatal,
    polymesh_max_extent,
    run_change_dictionary,
    run_openfoam_script,
    run_solver,
    run_vtk_export,
    scale_meshes_script,
)
from heatnet.qa import evaluate_case_qa  # noqa: E402

MESH_METRES_MIN_EXTENT = 0.01
MESH_METRES_MAX_EXTENT = 1.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HeatNet OpenFOAM CHT batch")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--case-id", action="append", default=None, help="run specific case_id (repeatable)")
    parser.add_argument("--overwrite", action="store_true", help="rerun rows currently marked solved")
    parser.add_argument("--retry-failed", action="store_true", help="retry rows currently marked failed")
    return parser.parse_args(argv)


def select_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.case_id:
        wanted = list(dict.fromkeys(args.case_id))
        by_id = {row["case_id"]: row for row in rows}
        missing = [cid for cid in wanted if cid not in by_id]
        if missing:
            raise SystemExit(f"error: case_id not in manifest: {missing}")
        return [by_id[cid] for cid in wanted]
    allowed = {"meshed"}
    if args.overwrite:
        allowed.add("solved")
    if args.retry_failed:
        allowed.add("failed")
    return [row for row in rows if row["status"] in allowed]


def read_existing_qa(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def prepare_case(case_dir: Path, cfg, row: dict[str, str]) -> dict[str, object]:
    """Verify region meshes, remove stale solver outputs, scale legacy mm meshes, write case."""
    for region in ("fluid", "solid"):
        mesh = case_dir / "constant" / region / "polyMesh"
        if not mesh.is_dir():
            raise RuntimeError(
                f"missing meshed region {region}: {mesh}; regenerate with scripts/generate_meshes.py"
            )
    # Remove stale time directories and VTK output so latestTime/latest VTK never picks old data.
    for child in list(case_dir.iterdir()):
        if child.is_dir() and child.name == "VTK":
            shutil.rmtree(child, ignore_errors=True)
        elif child.is_dir() and child.name.isdigit() and child.name != "0":
            shutil.rmtree(child, ignore_errors=True)

    extents_before: dict[str, float] = {}
    scale_regions: list[str] = []
    for region in ("fluid", "solid"):
        extent = polymesh_max_extent(case_dir, region)
        extents_before[region] = extent
        if extent > MESH_METRES_MAX_EXTENT:
            scale_regions.append(region)  # Gmsh millimetres -> metres
        elif extent < MESH_METRES_MIN_EXTENT:
            raise RuntimeError(
                f"mesh {region} extent {extent:.3g} is too small for a metre mesh "
                f"(domain should be ~0.16 m); regenerate with scripts/generate_meshes.py"
            )
    if scale_regions:
        script = scale_meshes_script(scale_regions)
        run_openfoam_script(cfg.cfd.image, case_dir, script, timeout_s=180)
        for region in scale_regions:
            rc_path = case_dir / f"log.transformPoints.{region}.rc"
            rc = rc_path.read_text().strip() if rc_path.exists() else "missing"
            if rc != "0":
                raise RuntimeError(f"transformPoints failed for region {region} (rc={rc})")
            extent = polymesh_max_extent(case_dir, region)
            extents_before[region] = extent
            if not (MESH_METRES_MIN_EXTENT <= extent <= MESH_METRES_MAX_EXTENT):
                raise RuntimeError(f"mesh {region} extent {extent:.3g} unexpected after scaling")

    wall_patches = ensure_fluid_wall_patch_types(case_dir)

    params = {name: float(row[name]) for name in cfg.dataset.parameters}
    write_case_setup(case_dir, cfg, params)
    return {
        "mesh_extents_m": extents_before,
        "scaled_to_metres": scale_regions,
        "fluid_wall_patches": wall_patches,
    }


def run_one(case_id: str, row: dict[str, str], cfg, raw_root: Path) -> tuple[str, dict[str, object]]:
    case_dir = raw_root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    qa_path = case_dir / "cfd_qa.json"
    staging: dict[str, object] = {
        "case_id": case_id,
        "geometry_family": row.get("geometry_family", ""),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash(),
    }
    try:
        if cfg.cfd.backend == "synthetic":
            # Built-in finite-volume CHT solver: needs only mesh/heatnet.msh,
            # writes the same log + VTK artifacts the QA layer parses.
            fvm_result = run_synthetic_case(case_dir, cfg, row)
            staging["synthetic_solve"] = fvm_result
            log_path = case_dir / f"log.{cfg.cfd.solver}"
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            rc_value = 0
            vtk_rc = 0
        else:
            prep = prepare_case(case_dir, cfg, row)
            staging.update(prep)

            cd_checks = run_change_dictionary(case_dir, cfg.cfd.image, timeout_s=120)
            failed_cd = [name for name, check in cd_checks.items() if not check.ok]
            if failed_cd:
                raise RuntimeError("changeDictionary failed: " + ", ".join(failed_cd))

            solver_result = run_solver(
                case_dir, cfg.cfd.image, cfg.cfd.solver, cfg.cfd.timeout_s, cfg.cfd.timeout_s + 180
            )
            rc_path = case_dir / f"log.{cfg.cfd.solver}.rc"
            rc_value = int(rc_path.read_text().strip()) if rc_path.exists() else solver_result.returncode
            log_path = case_dir / f"log.{cfg.cfd.solver}"
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            if rc_value != 0 or "FOAM FATAL" in log_text or not log_text.rstrip().endswith("End"):
                fatal = _first_fatal(log_text)
                detail = f" ({fatal[0]})" if fatal else ""
                raise RuntimeError(f"solver failed rc={rc_value}; see log.{cfg.cfd.solver}{detail}")

            vtk_result = run_vtk_export(case_dir, cfg.cfd.image, timeout_s=300)
            vtk_rc_path = case_dir / "log.foamToVTK.rc"
            vtk_rc = int(vtk_rc_path.read_text().strip()) if vtk_rc_path.exists() else vtk_result.returncode
            if vtk_rc != 0:
                raise RuntimeError(f"foamToVTK failed rc={vtk_rc}; see log.foamToVTK.fluid / .solid")

        qa_result = evaluate_case_qa(case_dir, cfg, row, log_text=log_text)
        qa_result.update(staging)
        qa_result["solver_returncode"] = rc_value
        qa_result["vtk_returncode"] = vtk_rc
        qa_result["cfd_runtime_s"] = round(time.perf_counter() - t0, 3)
        qa_path.write_text(json.dumps(qa_result, indent=2), encoding="utf-8")
        return case_id, qa_result
    except Exception as exc:  # noqa: BLE001 - quarantine the case and keep the batch running
        reason = f"{type(exc).__name__}: {exc}"[:300]
        qa_result = {
            **staging,
            "ok": False,
            "technical_error": reason,
            "failure_reason": reason,
            "checks": {},
            "reasons": ["technical_error"],
            "cfd_runtime_s": round(time.perf_counter() - t0, 3),
        }
        qa_path.write_text(json.dumps(qa_result, indent=2), encoding="utf-8")
        return case_id, qa_result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.paths.resolve("manifest", REPO_ROOT)
    rows = read_manifest(manifest_path)
    selected = select_rows(rows, args)
    if not selected:
        print("No cases selected (mesh cases first with scripts/generate_meshes.py)")
        return 0

    workers = args.workers if args.workers is not None else cfg.cfd.workers
    raw_root = cfg.paths.resolve("raw_openfoam", REPO_ROOT)
    updates: dict[str, dict[str, object]] = {}
    target = f"backend={cfg.cfd.backend}" if cfg.cfd.backend == "synthetic" else f"image {cfg.cfd.image}"
    print(f"HeatNet CFD batch: {len(selected)} case(s), {workers} worker(s), {target}")
    print(f"Manifest: {manifest_path}")
    print("-" * 72)

    consecutive_docker_fails = 0
    aborted_for_docker = False
    max_docker_fails = 3
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, row["case_id"], row, cfg, raw_root): row["case_id"] for row in selected}
        for future in as_completed(futures):
            cid = futures[future]
            if future.cancelled():
                continue
            try:
                case_id, qa = future.result()
            except Exception as exc:  # noqa: BLE001
                case_id = cid
                qa = {"ok": False, "failure_reason": f"worker {type(exc).__name__}: {exc}"[:300]}
            ok = bool(qa.get("ok", False))
            t_max = qa.get("t_max_k", "")
            runtime = qa.get("cfd_runtime_s", "")
            if ok:
                consecutive_docker_fails = 0
                updates[case_id] = {
                    "status": "solved",
                    "qa_status": "pass",
                    "failure_reason": "",
                    "cfd_runtime_s": runtime,
                    "t_max_k": t_max,
                }
                bits = f"Tmax={float(t_max):.1f}K runtime={runtime}s"
            else:
                reason = str(qa.get("failure_reason") or ", ".join(qa.get("reasons", ())))
                is_docker_err = "docker failed" in reason.lower() or "rc=125" in reason.lower()
                consecutive_docker_fails = consecutive_docker_fails + 1 if is_docker_err else 0
                updates[case_id] = {
                    "status": "failed",
                    "qa_status": "fail",
                    "failure_reason": reason[:300],
                    "cfd_runtime_s": runtime,
                    "t_max_k": t_max if isinstance(t_max, (int, float)) else "",
                }
                bits = f"reason={reason}"
            print(f"[{'PASS' if ok else 'FAIL'}] {case_id}  {bits}")
            if consecutive_docker_fails >= max_docker_fails and not aborted_for_docker:
                aborted_for_docker = True
                print(
                    f"ABORTING batch after {consecutive_docker_fails} consecutive Docker failures "
                    "(restart Docker Desktop and re-run with fewer --workers)."
                )
                for pending in futures:
                    pending.cancel()

    update_manifest(manifest_path, updates)
    passed = sum(1 for u in updates.values() if u.get("qa_status") == "pass")
    report_path = cfg.paths.resolve("reports_dir", REPO_ROOT) / "cfd_batch_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash(),
        "selected": len(updates),
        "passed": passed,
        "failed": len(updates) - passed,
        "cases": updates,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 72)
    print(f"CFD batch finished: {passed}/{len(updates)} passed; report={report_path}")
    return 0 if passed == len(updates) else 1


if __name__ == "__main__":
    raise SystemExit(main())
