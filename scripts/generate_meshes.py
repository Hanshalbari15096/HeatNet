#!/usr/bin/env python
"""Phase 2: generate Gmsh meshes for cases and verify them with OpenFOAM checkMesh.

Usage:
    python scripts/generate_meshes.py --manifest artifacts/dataset/manifest.csv --pilot 5
    python scripts/generate_meshes.py --case-id hn-0001 --case-id hn-0002
    python scripts/generate_meshes.py --all --workers 8

For every selected case this script:
  1. builds the parametric 2D fin-array geometry from its manifest row,
  2. generates a one-cell-thick extruded prism mesh with Gmsh (solid + fluid volumes),
  3. runs gmshToFoam -> splitMeshRegions -cellZones -> transformPoints (mm -> m) inside the
     OpenFOAM Docker image,
  4. runs checkMesh on the fluid and solid regions and parses the result,
  5. updates manifest.csv (status=meshed, mesh_cells, mesh_file) and writes <case>/mesh_qa.json.

Exit code is non-zero if any selected case fails (Gate 2: checkMesh zero fatal errors).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heatnet.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from heatnet.fvm import validate_mesh_structure  # noqa: E402
from heatnet.geometry import GeometryError, make_geometry_from_row  # noqa: E402
from heatnet.manifest import parse_flag, read_manifest, update_manifest  # noqa: E402
from heatnet.meshing import MeshGenerationError, generate_mesh  # noqa: E402
from heatnet.openfoam import (  # noqa: E402
    clean_mesh_artifacts,
    run_mesh_pipeline,
    write_mesh_case_files,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and check HeatNet meshes")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to YAML config")
    parser.add_argument("--manifest", default=None, help="manifest CSV (default: config paths.manifest)")
    parser.add_argument("--pilot", type=int, default=None, metavar="N", help="mesh the N pilot cases (is_pilot=true)")
    parser.add_argument("--case-id", action="append", default=None, help="mesh a specific case_id (repeatable)")
    parser.add_argument("--all", action="store_true", help="mesh every case in the manifest")
    parser.add_argument("--missing", action="store_true", help="mesh only rows still in status=sampled")
    parser.add_argument("--workers", type=int, default=1, help="number of parallel mesh workers")
    parser.add_argument("--verbose-gmsh", action="store_true", help="show Gmsh terminal output")
    return parser.parse_args(argv)


def select_rows(rows: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, str]]:
    if args.missing:
        return [r for r in rows if r["status"] == "sampled"]
    if args.all:
        return rows
    if args.case_id:
        wanted = list(dict.fromkeys(args.case_id))
        by_id = {r["case_id"]: r for r in rows}
        missing = [cid for cid in wanted if cid not in by_id]
        if missing:
            raise SystemExit(f"error: case_id not in manifest: {missing}")
        return [by_id[cid] for cid in wanted]
    if args.pilot is not None:
        if args.pilot < 1:
            raise SystemExit("error: --pilot must be >= 1")
        pilots = [r for r in rows if parse_flag(r["is_pilot"])]
        chosen = pilots[: args.pilot]
        if len(chosen) < args.pilot:
            for row in rows:
                if row not in chosen and len(chosen) < args.pilot:
                    chosen.append(row)
        return chosen
    raise SystemExit("error: choose one of --pilot N, --case-id ID or --all")


def relative_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def process_case(
    case_id: str,
    row: dict[str, str],
    cfg,
    raw_root: Path,
    verbose_gmsh: bool = False,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Mesh and check one case. Returns (manifest_update, summary_item, qa)."""
    case_dir = raw_root / case_id
    qa: dict[str, object] = {
        "case_id": case_id,
        "geometry_family": row["geometry_family"],
        "config_hash": cfg.config_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    ok = False
    failure_reason = ""
    mesh_cells: int | str = ""
    try:
        geometry = make_geometry_from_row(row, cfg)
        qa["geometry"] = geometry.to_dict()

        clean_mesh_artifacts(case_dir)
        write_mesh_case_files(case_dir)
        mesh_file = case_dir / "mesh" / "heatnet.msh"
        stats = generate_mesh(geometry, cfg.meshing, mesh_file, verbose=verbose_gmsh)
        qa["mesh"] = stats.to_dict()
        mesh_cells = stats.cells_total

        if cfg.cfd.backend == "synthetic":
            # No Docker/OpenFOAM: validate the mesh structurally (both volumes,
            # manifold faces, all patches, coupled interface) instead of checkMesh.
            pipeline = validate_mesh_structure(mesh_file, cfg)
            qa["mesh_validation"] = "structural (meshio); checkMesh requires Docker/OpenFOAM"
        else:
            pipeline = run_mesh_pipeline(case_dir, cfg.cfd.image, timeout_s=max(300, cfg.cfd.timeout_s // 4))
        qa["check_mesh"] = pipeline.to_dict()
        ok = pipeline.ok
        if not ok:
            failure_reason = pipeline.error or "mesh pipeline failed"
    except (GeometryError, MeshGenerationError) as exc:
        failure_reason = f"{type(exc).__name__}: {exc}"
        qa["error"] = failure_reason
    except Exception as exc:  # noqa: BLE001 - keep the batch running, quarantine the case
        failure_reason = f"unexpected {type(exc).__name__}: {exc}"
        qa["error"] = failure_reason

    qa["ok"] = ok
    qa["failure_reason"] = failure_reason
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "mesh_qa.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")

    if ok:
        update: dict[str, object] = {
            "status": "meshed",
            "qa_status": "pending",
            "failure_reason": "",
            "mesh_cells": int(mesh_cells),
            "mesh_file": relative_to_repo(case_dir / "mesh" / "heatnet.msh"),
        }
    else:
        update = {
            "status": "failed",
            "qa_status": "fail",
            "failure_reason": failure_reason[:300],
            "mesh_cells": "",
            "mesh_file": "",
        }
    summary = {
        "case_id": case_id,
        "geometry_family": row["geometry_family"],
        "ok": ok,
        "failure_reason": failure_reason,
        "mesh_cells": mesh_cells,
        "mesh": qa.get("mesh"),
        "check_mesh": qa.get("check_mesh"),
    }
    return update, summary, qa


def _worker(payload: tuple[str, dict[str, str], str, bool]) -> tuple[str, dict[str, object], dict[str, object], dict[str, object]]:
    case_id, row, config_path, verbose_gmsh = payload
    cfg = load_config(config_path)
    raw_root = cfg.paths.resolve("raw_openfoam", REPO_ROOT)
    update, summary, qa = process_case(case_id, row, cfg, raw_root, verbose_gmsh)
    return case_id, update, summary, qa


def _format_line(ok: bool, row: dict[str, str], case_id: str, summary: dict[str, object], failure_reason: str, qa: dict[str, object]) -> str:
    mesh_cells = summary.get("mesh_cells", "")
    region_bits = ""
    if "check_mesh" in qa:
        region_bits = " | " + " ".join(
            f"{name}:{info['cells']}c{' OK' if info['ok'] else ' FAIL'}"
            for name, info in qa["check_mesh"]["regions"].items()  # type: ignore[index]
        )
    return (
        f"[{'OK' if ok else 'FAIL'}] {case_id}  {row['geometry_family']:<22} "
        f"{'cells=' + str(mesh_cells) if mesh_cells != '' else ''}{region_bits}"
        + (f"  reason={failure_reason}" if failure_reason else "")
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.paths.resolve("manifest", REPO_ROOT)
    rows = read_manifest(manifest_path)
    selected = select_rows(rows, args)
    if not selected:
        print("error: no cases selected")
        return 2

    raw_root = cfg.paths.resolve("raw_openfoam", REPO_ROOT)
    updates: dict[str, dict[str, object]] = {}
    results: dict[str, tuple[dict[str, object], dict[str, object], dict[str, object]]] = {}

    print(
        f"HeatNet mesh generation ({len(selected)} case(s); OpenFOAM image: {cfg.cfd.image}; "
        f"workers: {args.workers})"
    )
    print(f"Manifest: {manifest_path}")
    print("-" * 72, flush=True)

    if args.workers <= 1 or len(selected) == 1:
        for row in selected:
            case_id = row["case_id"]
            update, summary, qa = process_case(case_id, row, cfg, raw_root, args.verbose_gmsh)
            results[case_id] = (update, summary, qa)
            print(_format_line(bool(summary["ok"]), row, case_id, summary, str(summary["failure_reason"]), qa), flush=True)
    else:
        payloads = [(row["case_id"], row, args.config, args.verbose_gmsh) for row in selected]
        row_by_id = {row["case_id"]: row for row in selected}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, payload) for payload in payloads]
            for future in as_completed(futures):
                case_id, update, summary, qa = future.result()
                results[case_id] = (update, summary, qa)
                print(
                    _format_line(
                        bool(summary["ok"]),
                        row_by_id[case_id],
                        case_id,
                        summary,
                        str(summary["failure_reason"]),
                        qa,
                    ),
                    flush=True,
                )

    summary_list: list[dict[str, object]] = []
    for row in selected:
        case_id = row["case_id"]
        if case_id not in results:
            continue
        update, summary, _qa = results[case_id]
        updates[case_id] = update
        summary_list.append(summary)

    update_manifest(manifest_path, updates)

    passed = sum(1 for item in summary_list if item["ok"])
    all_ok = passed == len(summary_list)
    report_path = cfg.paths.resolve("reports_dir", REPO_ROOT) / "mesh_generation_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "gate": "Gate 2 (Mesh): checkMesh reports zero fatal errors on all selected cases",
        "cfd_backend": cfg.cfd.backend,
        "mesh_check_method": (
            "structural meshio validation (checkMesh unavailable: cfd.backend=synthetic)"
            if cfg.cfd.backend == "synthetic"
            else "OpenFOAM checkMesh"
        ),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash(),
        "manifest": relative_to_repo(manifest_path),
        "selected": len(summary_list),
        "passed": passed,
        "all_passed": all_ok,
        "cases": summary_list,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 72)
    print(f"Gate 2 (Mesh): {'PASS' if all_ok else 'FAIL'} ({passed}/{len(summary_list)} cases passed checkMesh)")
    print(f"Report: {report_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
