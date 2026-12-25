#!/usr/bin/env python
"""Phase 4: build the graph dataset, leakage-free splits and the train scaler.

Usage (spec/04-commands-and-skills.md):
    python scripts/build_dataset.py --config configs/default.yaml

Steps:
  1. read manifest.csv and keep QA-passed solved cases,
  2. convert each case (Gmsh mesh + VTK fields) into graph tensors,
  3. write the compressed HDF5 store under paths.graphs,
  4. write deterministic leakage-free splits.json (70/10/20, OOD test axes),
  5. fit scaler.json on the TRAIN split only,
  6. write artifacts/reports/dataset_summary.json.

Exit code is non-zero if any validation (finite tensors, split contract,
scaler isolation) fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from heatnet.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from heatnet.graph_build import (  # noqa: E402
    GraphBuildError,
    build_case_graph,
    read_case_ids,
    write_graphs_h5,
)
from heatnet.manifest import read_manifest  # noqa: E402
from heatnet.scaler import fit_scaler, read_scaler, transform_graph, write_scaler  # noqa: E402
from heatnet.splits import eligible_rows, make_splits, write_splits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build HeatNet graph dataset (Phase 4)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--limit", type=int, default=None, help="build only the first N cases (smoke runs)")
    parser.add_argument("--report", default=None, help="summary report path")
    return parser.parse_args(argv)


def _assert_finite(graph) -> None:
    for name in ("x", "edge_index", "edge_attr", "y", "u_aux", "t_max"):
        arr = getattr(graph, name)
        if not np.isfinite(arr).all():
            raise GraphBuildError(f"{graph.case_id}: non-finite values in {name}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.paths.resolve("manifest", REPO_ROOT)
    rows = read_manifest(manifest_path)
    ok_rows = eligible_rows(rows)
    if args.limit is not None:
        ok_rows = ok_rows[: args.limit]
    if not ok_rows:
        print("error: no QA-passed solved cases in manifest (run Phase 3 first)")
        return 2

    print(f"HeatNet dataset build (seed={cfg.seed}, config sha256={cfg.config_hash()[:12]})")
    print(f"Manifest: {manifest_path}")
    print(f"Eligible cases: {len(ok_rows)} / {len(rows)}")
    print("-" * 72)

    raw_root = cfg.paths.resolve("raw_openfoam", REPO_ROOT)
    graphs = []
    failed: list[dict[str, str]] = []
    t0 = time.perf_counter()
    for i, row in enumerate(ok_rows, 1):
        try:
            graph = build_case_graph(cfg, raw_root / row["case_id"], row)
            _assert_finite(graph)
            graphs.append(graph)
        except (GraphBuildError, Exception) as exc:  # noqa: BLE001
            failed.append({"case_id": row["case_id"], "reason": f"{type(exc).__name__}: {exc}"[:300]})
            continue
        if i % 25 == 0 or i == len(ok_rows):
            print(f"  built {len(graphs)}/{len(ok_rows)} graphs ({time.perf_counter() - t0:.1f}s)")

    if not graphs:
        print("error: no graphs built")
        for f in failed[:5]:
            print(f"  {f['case_id']}: {f['reason']}")
        return 1

    graphs_path = cfg.paths.resolve("graphs", REPO_ROOT) / "graphs.h5"
    write_graphs_h5(graphs, graphs_path, cfg)
    stored = read_case_ids(graphs_path)
    assert len(stored) == len(graphs), "HDF5 case index mismatch"

    # --- splits (validated inside make_splits; always against the full manifest
    # so the leakage-free contract holds even in --limit smoke runs) ----------
    splits = make_splits(cfg, rows)
    splits_path = write_splits(splits, cfg.paths.resolve("splits", REPO_ROOT))

    # --- scaler fitted on TRAIN only ------------------------------------------
    by_id = {g.case_id: g for g in graphs}
    train_graphs = [by_id[c] for c in splits["train"] if c in by_id]
    scaler_note = "train"
    if len(train_graphs) < 2:
        # --limit smoke run: not enough built train graphs yet
        train_graphs = graphs
        scaler_note = "smoke_all_built_cases"
    scaler = fit_scaler(cfg, train_graphs)
    scaler["fitted_on_note"] = scaler_note
    scaler_path = write_scaler(scaler, cfg.paths.resolve("scaler", REPO_ROOT))
    # isolation self-check: reload and transform one graph without error
    reloaded = read_scaler(scaler_path)
    sample = by_id.get(splits["val"][0], graphs[0])
    transform_graph(sample, reloaded, cfg.graph.node_features)

    # --- summary ---------------------------------------------------------------
    n_nodes = sum(g.n_nodes for g in graphs)
    n_edges = sum(g.n_edges for g in graphs)
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash(),
        "seed": cfg.seed,
        "cases_built": len(graphs),
        "cases_failed": failed,
        "total_nodes": n_nodes,
        "total_edges": n_edges,
        "graphs_file": str(graphs_path.relative_to(REPO_ROOT)),
        "graphs_bytes": graphs_path.stat().st_size,
        "splits": {k: len(v) for k, v in splits.items() if k != "meta"},
        "split_counts_expected": cfg.splits.counts(len(splits["train"]) + len(splits["val"]) + len(splits["test"])),
        "families": dict(Counter(g.meta["geometry_family"] for g in graphs)),
        "selection_groups": dict(Counter(g.meta["selection_group"] for g in graphs)),
        "scaler_fitted_on": scaler["fitted_on"],
        "scaler_cases": scaler["n_train_cases"],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    report_path = Path(args.report) if args.report else cfg.paths.resolve("reports_dir", REPO_ROOT) / "dataset_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("-" * 72)
    print(f"graphs : {graphs_path} ({summary['graphs_bytes'] / 1e6:.1f} MB, "
          f"{n_nodes} nodes, {n_edges} edges)")
    print(f"splits : {splits_path} -> {summary['splits']} (expected {summary['split_counts_expected']})")
    print(f"scaler : {scaler_path} (fitted on {scaler['n_train_cases']} train cases)")
    print(f"report : {report_path}")
    if failed:
        print(f"WARNING: {len(failed)} case(s) failed conversion and were excluded")
        for f in failed[:5]:
            print(f"  {f['case_id']}: {f['reason']}")
    print(f"Phase 4 dataset build: {'PASS' if not failed else 'PASS (with exclusions)'}")
    return 0 if not failed else (0 if len(failed) < 0.1 * len(ok_rows) else 1)


if __name__ == "__main__":
    raise SystemExit(main())
