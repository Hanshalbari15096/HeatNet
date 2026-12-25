#!/usr/bin/env python3
"""Phase 7: CFD-free design screening + optional top-K CFD verification.

    python scripts/screen_designs.py --n-candidates 500 --top-k 5
    python scripts/screen_designs.py --n-candidates 10 --top-k 3 --verify-cfd

Pipeline
--------
1. LHS over the seven design parameters (ranges + seed straight from
   ``configs/default.yaml``).
2. Mesh each candidate (geometry + Gmsh only — **no CFD solve**; inference
   stays CFD-free per spec 01).
3. HeatNet forward pass on the graph -> peak temperature prediction.
4. Rank on two objectives — maximise heat removal ``q'' * A_base`` and
   minimise peak temperature — with **weight-free Pareto ranking** (no
   scalarisation weights exist in the config, so none are invented here);
   ties inside a front are broken by the safety-critical objective (lower
   peak first).
5. With ``--verify-cfd``: re-solve the top-K candidates through the CFD
   backend + QA, compare surrogate vs CFD peaks, and write
   ``paths.verified_designs``.

Outputs: ``artifacts/screening/candidates.csv``,
``artifacts/reports/screening_summary.json``, optional
``artifacts/dataset/verified_designs.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heatnet.config import ProjectConfig, load_config  # noqa: E402
from heatnet.geometry import GeometryError, make_geometry_from_row  # noqa: E402
from heatnet.graph_build import build_inference_graph  # noqa: E402
from heatnet.meshing import MeshGenerationError, generate_mesh  # noqa: E402
from heatnet.model import HeatNetGNO  # noqa: E402
from heatnet.seed_utils import set_seed  # noqa: E402
from heatnet.torch_data import normalise_features  # noqa: E402
from heatnet.trainer import resolve_under_repo  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# Candidate pool
# --------------------------------------------------------------------------------------
def sample_candidates(cfg: ProjectConfig, n: int) -> list[dict[str, float]]:
    """Seeded LHS inside the configured parameter ranges."""
    names = list(cfg.dataset.parameters)
    lo = np.array([cfg.dataset.parameters[k].min for k in names], dtype=np.float64)
    hi = np.array([cfg.dataset.parameters[k].max for k in names], dtype=np.float64)
    sampler = qmc.LatinHypercube(d=len(names), seed=int(cfg.seed))
    unit = sampler.random(n)
    pts = qmc.scale(unit, lo, hi)
    rows = []
    for i in range(n):
        row = {k: float(v) for k, v in zip(names, pts[i])}
        # integer parameter
        if "n_fins" in row:
            row["n_fins"] = float(int(round(row["n_fins"])))
        rows.append(row)
    return rows


def mesh_candidate(cfg: ProjectConfig, case_dir: Path, params: dict[str, float],
                   row: dict) -> int:
    """Mesh one candidate; returns cell count (0 if reusing an existing mesh). Resumable."""
    msh = case_dir / "mesh" / "heatnet.msh"
    if msh.is_file():
        return 0  # avoid parsing the full .msh twice; caller uses graph.x.shape[0]
    geometry = make_geometry_from_row(row, cfg)
    stats = generate_mesh(geometry, cfg.meshing, msh)
    return int(stats.total_cells)


# --------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_peak(cfg: ProjectConfig, graph, scaler: dict, model: HeatNetGNO) -> tuple[float, float]:
    """Return (peak_temperature_K, inference_ms) for one inference graph."""
    from torch_geometric.data import Batch, Data

    names = list(cfg.graph.node_features)
    x = normalise_features(graph.x, scaler, names)
    params = graph.meta.get("params", {})
    data = Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(graph.edge_index),
        edge_attr=torch.from_numpy(graph.edge_attr),
        y=torch.zeros((graph.x.shape[0], 1)),
        u_aux=torch.zeros((graph.x.shape[0], 2)),
        t_mean=torch.tensor([float(scaler["target"]["mean"])]),
        t_std=torch.tensor([float(scaler["target"]["std"])]),
        ops=torch.tensor([float(params.get("heat_flux_w_m2", 0.0)),
                          float(params.get("inlet_temp_k", 0.0))]),
        case_id=graph.case_id,
    )
    batch = Batch.from_data_list([data])
    t0 = time.perf_counter()
    pred = model(batch)
    ms = (time.perf_counter() - t0) * 1000.0
    t_phys = data.t_mean.item() + data.t_std.item() * pred.squeeze(-1)
    return float(t_phys.max()), ms


# --------------------------------------------------------------------------------------
# Pareto ranking (weight-free)
# --------------------------------------------------------------------------------------
def pareto_fronts(objectives: list[tuple[float, float]]) -> list[list[int]]:
    """Non-dominated sorting on (maximise heat removal, minimise peak T)."""
    n = len(objectives)
    remaining = set(range(n))
    fronts: list[list[int]] = []
    while remaining:
        front = []
        for i in remaining:
            hi, ti = objectives[i]
            dominated = any(
                (objectives[j][0] >= hi and objectives[j][1] <= ti)
                and (objectives[j][0] > hi or objectives[j][1] < ti)
                for j in remaining if j != i
            )
            if not dominated:
                front.append(i)
        fronts.append(sorted(front))
        remaining -= set(front)
    return fronts


def select_top_k(objectives: list[tuple[float, float]], k: int) -> list[int]:
    """Front-by-front; ties broken by lower peak temperature (safety first)."""
    chosen: list[int] = []
    for front in pareto_fronts(objectives):
        front_sorted = sorted(front, key=lambda i: objectives[i][1])  # lower peak first
        chosen.extend(front_sorted)
        if len(chosen) >= k:
            break
    return chosen[:k]


# --------------------------------------------------------------------------------------
# CFD verification of the top-K
# --------------------------------------------------------------------------------------
def verify_with_cfd(cfg: ProjectConfig, top_rows: list[dict],
                    work_dir: Path, raw_root: Path) -> list[dict]:
    """Re-mesh (region split) + re-solve top-K through the CFD runner + QA.

    Screening meshes only contain ``mesh/heatnet.msh``; the CFD runner needs
    the region polyMeshes, so each top-K candidate goes through the same
    ``process_case`` pipeline the main batch uses before solving.
    """
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from generate_meshes import process_case  # noqa: E402  (script-local helper)

    for r in top_rows:
        row = {"case_id": r["case_id"],
               **{k: str(r[k]) for k in (
                   "fin_height_mm", "fin_thickness_mm", "fin_spacing_mm", "n_fins",
                   "inlet_velocity_mps", "heat_flux_w_m2", "inlet_temp_k")},
               "geometry_family": r.get("geometry_family", "uniform_fins"),
               "selection_group": "screened",
               "is_pilot": "false"}
        process_case(r["case_id"], row, cfg, raw_root)

    manifest = work_dir / "verify_manifest.csv"
    fields = ["case_id", "fin_height_mm", "fin_thickness_mm", "fin_spacing_mm",
              "n_fins", "inlet_velocity_mps", "heat_flux_w_m2", "inlet_temp_k",
              "geometry_family", "selection_group", "is_pilot", "status",
              "qa_status", "failure_reason", "cfd_runtime_s", "t_max_k",
              "mesh_cells", "mesh_file", "config_hash"]
    with manifest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in top_rows:
            w.writerow({
                "case_id": r["case_id"],
                **{k: r[k] for k in (
                    "fin_height_mm", "fin_thickness_mm", "fin_spacing_mm", "n_fins",
                    "inlet_velocity_mps", "heat_flux_w_m2", "inlet_temp_k")},
                "geometry_family": r.get("geometry_family", "uniform_fins"),
                "selection_group": "screened",
                "is_pilot": False,
                "status": "meshed",          # meshes already exist
                "qa_status": "pending",
                "failure_reason": "", "cfd_runtime_s": "", "t_max_k": "",
                "mesh_cells": r["mesh_cells"], "mesh_file": r["mesh_file"],
                "config_hash": cfg.config_hash(),
            })

    env = dict(os.environ)
    env["MPLCONFIGDIR"] = "/tmp/mpl"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_cfd_batch.py"),
         "--manifest", str(manifest), "--workers", "2"],
        check=True, cwd=REPO_ROOT, env=env)

    results = []
    for r in top_rows:
        qa_path = raw_root / r["case_id"] / "cfd_qa.json"
        entry = {"case_id": r["case_id"],
                 "surrogate_t_max_k": round(r["t_max_pred_k"], 2)}
        if qa_path.is_file():
            qa = json.loads(qa_path.read_text(encoding="utf-8"))
            cfd_t = float(qa.get("t_max_k", float("nan")))
            entry.update({
                "cfd_t_max_k": round(cfd_t, 2),
                "abs_delta_k": round(abs(cfd_t - r["t_max_pred_k"]), 2),
                "cfd_ok": bool(qa.get("ok")),
                "cfd_runtime_s": qa.get("cfd_runtime_s"),
            })
        else:
            entry["cfd_ok"] = False
            entry["error"] = "cfd_qa.json missing"
        results.append(entry)
    return results


# --------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HeatNet design screening (CFD-free)")
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-candidates", type=int, default=None,
                        help="default: screening.n_candidates from config")
    parser.add_argument("--top-k", type=int, default=None,
                        help="default: screening.top_k from config")
    parser.add_argument("--verify-cfd", action="store_true",
                        help="re-solve the top-K with the CFD backend and compare")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    n = args.n_candidates or int(cfg.screening.n_candidates)
    k = min(args.top_k or int(cfg.screening.top_k), n)

    work_dir = resolve_under_repo(str(cfg.paths.artifacts_dir)) / "screening"
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt = resolve_under_repo(cfg.paths.checkpoints_dir) / "heatnet_full.pt"
    if not ckpt.is_file():
        raise SystemExit(f"error: HeatNet checkpoint not found: {ckpt} "
                         "(run scripts/train.py first)")
    scaler_path = cfg.paths.resolve("scaler", REPO_ROOT)
    if not scaler_path.is_file():
        raise SystemExit(f"error: scaler not found: {scaler_path} "
                         "(run scripts/build_dataset.py first)")
    scaler = json.loads(scaler_path.read_text(encoding="utf-8"))

    model = HeatNetGNO(cfg)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    model.eval()

    print(f"screening {n} LHS candidates (seed {cfg.seed}) ...")
    candidates = sample_candidates(cfg, n)

    records: list[dict] = []
    failures: list[dict] = []
    raw_root = cfg.paths.resolve("raw_openfoam", REPO_ROOT)
    raw_root.mkdir(parents=True, exist_ok=True)
    for i, params in enumerate(candidates):
        cid = f"scr-{i:04d}"
        case_dir = raw_root / cid   # same layout the CFD runner expects
        row = {"case_id": cid, **params, "geometry_family": "uniform_fins",
               "selection_group": "screened"}
        try:
            cells = mesh_candidate(cfg, case_dir, params, row)
            graph = build_inference_graph(cfg, case_dir, row)
            if cells == 0:
                cells = int(graph.x.shape[0])
            peak, ms = predict_peak(cfg, graph, scaler, model)
        except Exception as exc:  # noqa: BLE001 — one bad candidate must not kill the sweep
            failures.append({"case_id": cid, "error": str(exc)})
            print(f"  [skip] {cid}: {exc}", flush=True)
            continue

        a_base = (float(cfg.geometry.domain_length_mm) * 1e-3
                  * float(cfg.geometry.depth_mm) * 1e-3)
        heat_w = params["heat_flux_w_m2"] * a_base
        records.append({
            "case_id": cid, **params,
            "mesh_cells": cells,
            "t_max_pred_k": peak,
            "heat_removal_w": heat_w,
            "inference_ms": round(ms, 2),
            "mesh_file": str(case_dir / "mesh" / "heatnet.msh"),
        })
        if (i + 1) % 5 == 0 or i == 0 or (i + 1) == n:
            print(f"  {i + 1}/{n} done (last={cid} Tmax={peak:.1f}K cells={cells})", flush=True)

    if len(records) < k:
        raise SystemExit(f"error: only {len(records)} candidates succeeded (< top-k {k})")

    # Pareto selection: maximise heat removal, minimise peak temperature
    objectives = [(r["heat_removal_w"], r["t_max_pred_k"]) for r in records]
    top_idx = select_top_k(objectives, k)
    top_ids = {records[i]["case_id"] for i in top_idx}
    for r in records:
        r["selected_top_k"] = r["case_id"] in top_ids

    out_csv = work_dir / "candidates.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    top_rows = [r for r in records if r["selected_top_k"]]
    summary: dict = {
        "n_candidates": n,
        "n_succeeded": len(records),
        "n_failed": len(failures),
        "failures": failures[:20],
        "top_k": k,
        "selection_policy": "pareto(heat_removal=max, t_max=min), ties -> lower peak",
        "top": [{kk: r[kk] for kk in ("case_id", "t_max_pred_k", "heat_removal_w",
                                      "mesh_cells", "inference_ms")}
                for r in top_rows],
        "candidates_csv": str(out_csv),
        "checkpoint": str(ckpt),
    }

    if args.verify_cfd:
        print(f"verifying top-{k} with the CFD backend ...")
        summary["verification"] = verify_with_cfd(cfg, top_rows, work_dir, raw_root)
        verified_path = resolve_under_repo(cfg.paths.verified_designs)
        verified_path.parent.mkdir(parents=True, exist_ok=True)
        with verified_path.open("w", newline="", encoding="utf-8") as fh:
            fields = ["case_id", "surrogate_t_max_k", "cfd_t_max_k", "abs_delta_k",
                      "cfd_ok", "cfd_runtime_s"]
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for entry in summary["verification"]:
                w.writerow(entry)
        summary["verified_designs"] = str(verified_path)

    report = (resolve_under_repo(str(cfg.paths.artifacts_dir)) / "reports"
              / "screening_summary.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("-" * 72)
    for r in top_rows:
        print(f"  {r['case_id']}  T_max={r['t_max_pred_k']:.1f} K  "
              f"Q={r['heat_removal_w']:.2f} W  cells={r['mesh_cells']}  "
              f"{r['inference_ms']:.1f} ms")
    print(f"-> {out_csv}")
    print(f"-> {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
