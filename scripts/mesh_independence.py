#!/usr/bin/env python
"""Phase 2: mesh-independence study setup (3 refinement levels on a representative design).

Usage:
    python scripts/mesh_independence.py --config configs/default.yaml

For a mid-range design configuration the script generates coarse / medium / fine meshes,
converts and checks each with OpenFOAM, and records mesh statistics in
artifacts/reports/mesh_independence.json. Solution metrics (T_max, energy balance) are filled in
by Phase 3 once the CHT case setup exists; until then they are recorded as pending.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heatnet.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from heatnet.fvm import run_synthetic_case, validate_mesh_structure  # noqa: E402
from heatnet.geometry import build_geometry  # noqa: E402
from heatnet.meshing import MeshGenerationError, generate_mesh  # noqa: E402
from heatnet.openfoam import clean_mesh_artifacts, run_mesh_pipeline, write_mesh_case_files  # noqa: E402
from heatnet.sampling import REFERENCE_FAMILY  # noqa: E402

LEVEL_NAMES = ("coarse", "medium", "fine", "extra_fine", "ultra_fine")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate refinement levels for the mesh-independence study")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to YAML config")
    parser.add_argument("--output", default=None, help="report path (default: config reports_dir/mesh_independence.json)")
    return parser.parse_args(argv)


def representative_design(cfg) -> dict[str, float]:
    """Mid-range of every parameter (n_fins rounded to nearest integer)."""
    design: dict[str, float] = {}
    for name, spec in cfg.dataset.parameters.items():
        mid = 0.5 * (spec.min + spec.max)
        design[name] = float(round(mid)) if spec.integer else round(mid, 4)
    return design


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    design = representative_design(cfg)
    geometry = build_geometry(design, cfg, family=REFERENCE_FAMILY)

    root = cfg.paths.resolve("artifacts_dir", REPO_ROOT) / "dataset" / "mesh_independence"
    levels: list[dict[str, object]] = []
    factors = cfg.meshing.mesh_independence_factors
    names = LEVEL_NAMES[: len(factors)]

    print(f"HeatNet mesh-independence study ({len(factors)} levels, seed={cfg.seed})")
    print(f"Representative design: {design}")
    print("-" * 72)
    for name, factor in zip(names, factors):
        case_dir = root / name
        clean_mesh_artifacts(case_dir)
        write_mesh_case_files(case_dir)
        element_size = round(cfg.meshing.element_size_mm * factor, 6)
        interface_size = round(cfg.meshing.interface_refinement_mm * factor, 6)
        entry: dict[str, object] = {
            "level": name,
            "factor": factor,
            "element_size_mm": element_size,
            "interface_refinement_mm": interface_size,
            "solution": {"status": "pending_cfd", "t_max_k": None, "energy_imbalance": None},
        }
        try:
            stats = generate_mesh(
                geometry,
                cfg.meshing,
                case_dir / "mesh" / "heatnet.msh",
                element_size_mm=element_size,
                interface_refinement_mm=interface_size,
            )
            entry["mesh"] = stats.to_dict()
            if cfg.cfd.backend == "synthetic":
                pipeline = validate_mesh_structure(case_dir / "mesh" / "heatnet.msh", cfg)
                entry["mesh_validation"] = "structural (meshio)"
            else:
                pipeline = run_mesh_pipeline(case_dir, cfg.cfd.image, timeout_s=max(300, cfg.cfd.timeout_s // 4))
            entry["check_mesh"] = pipeline.to_dict()
            entry["mesh_ok"] = pipeline.ok
            entry["failure_reason"] = "" if pipeline.ok else pipeline.error

            # Solution metrics: filled by the active CHT backend.
            if pipeline.ok and cfg.cfd.backend == "synthetic":
                row = {k: str(v) for k, v in design.items()}
                row["case_id"] = f"meshindep-{name}"
                row["geometry_family"] = REFERENCE_FAMILY
                metrics = run_synthetic_case(case_dir, cfg, row)
                entry["solution"] = {
                    "status": "solved",
                    "backend": "synthetic",
                    "t_max_k": metrics["t_max_k"],
                    "energy_imbalance": None,  # authoritative value comes from cfd_qa.json
                    "iterations": metrics["iterations"],
                    "residual_final": metrics["residual_final"],
                    "solve_s": metrics["solve_s"],
                }
        except MeshGenerationError as exc:
            entry["mesh_ok"] = False
            entry["failure_reason"] = f"MeshGenerationError: {exc}"
        except Exception as exc:  # noqa: BLE001 - solve failures must not abort the study
            entry["mesh_ok"] = False
            entry["failure_reason"] = f"{type(exc).__name__}: {exc}"
        levels.append(entry)
        mesh = entry.get("mesh") or {}
        cells = mesh.get("cells_total", "n/a") if isinstance(mesh, dict) else "n/a"
        print(
            f"[{'OK' if entry.get('mesh_ok') else 'FAIL'}] {name:<8} factor={factor:<5} "
            f"size={element_size:<6} refine={interface_size:<6} cells={cells}"
            + (f"  reason={entry.get('failure_reason')}" if not entry.get("mesh_ok") else "")
        )

    # Cell growth between consecutive levels (sanity check that refinement actually refines).
    growth: dict[str, float | None] = {}
    for a, b in zip(levels, levels[1:]):
        ca = (a.get("mesh") or {}).get("cells_total") if isinstance(a.get("mesh"), dict) else None
        cb = (b.get("mesh") or {}).get("cells_total") if isinstance(b.get("mesh"), dict) else None
        growth[f"{a['level']}_to_{b['level']}"] = round(cb / ca, 3) if ca and cb else None

    all_ok = all(bool(level.get("mesh_ok")) for level in levels) and bool(levels)
    output = (
        Path(args.output)
        if args.output
        else cfg.paths.resolve("reports_dir", REPO_ROOT) / "mesh_independence.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    solved = sum(1 for lv in levels if (lv.get("solution") or {}).get("status") == "solved")
    report = {
        "gate": (
            f"Mesh-independence study ({solved}/{len(levels)} levels solved with backend="
            f"{cfg.cfd.backend})"
            if solved
            else "Mesh-independence setup (mesh quality verified; solution metrics pending)"
        ),
        "cfd_backend": cfg.cfd.backend,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash(),
        "seed": cfg.seed,
        "representative_design": design,
        "geometry_family": REFERENCE_FAMILY,
        "levels": levels,
        "cell_growth": growth,
        "all_mesh_ok": all_ok,
    }
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 72)
    print(f"Mesh independence meshes: {'PASS' if all_ok else 'FAIL'} | cell growth: {growth}")
    print(f"Report: {output}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
