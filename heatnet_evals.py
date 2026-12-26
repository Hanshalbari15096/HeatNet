#!/usr/bin/env python3
"""HeatNet Automated Evaluation & Phase-Gate Verification Suite.

Run after any build phase (or end-to-end) to verify repository structure,
configuration bounds, OpenFOAM QA, leakage-free graph splits, physics-informed
model modules, benchmark targets, design exploration, and dashboard health.

Usage:
    python heatnet_evals.py --phase all --repo .
    python heatnet_evals.py --phase 4 --repo . --json-out artifacts/reports/eval_phase4.json
    python heatnet_evals.py --phase all --strict
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import py_compile
import re
import shutil
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Expected HeatNet Specifications (Single Reference Contract)
# ---------------------------------------------------------------------------

EXPECTED_PARAM_BOUNDS: Dict[str, Tuple[float, float]] = {
    "fin_height_mm": (5.0, 30.0),       # mm
    "fin_thickness_mm": (1.0, 4.0),     # mm
    "fin_spacing_mm": (2.0, 10.0),      # mm
    "n_fins": (3.0, 10.0),              # integer count
    "inlet_velocity_mps": (0.5, 5.0),   # m/s
    "heat_flux_w_m2": (1000.0, 20000.0),  # W/m^2
    "inlet_temp_k": (298.0, 313.0),     # K
}

TARGET_CASES = 250
FALLBACK_CASES = 120
TARGET_REL_L2 = 0.05          # <= 5%
TARGET_PEAK_MAE_K = 2.0       # <= 2 K
TARGET_FIELD_MAE_K = 2.0      # <= 2 K
TARGET_SPEEDUP = 100.0        # >= 100x
MAX_ENERGY_BALANCE_ERR = 0.02 # <= 2% (configs/default.yaml qa.energy_balance_rtol)
MAX_TEMP_K = 600.0            # <= 600 K (configs/default.yaml qa.max_temperature_k)


@dataclass
class CheckResult:
    phase: int
    name: str
    status: str  # "PASS", "WARN", "FAIL", "SKIP"
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)


class EvalRunner:
    def __init__(self, repo: Path, strict: bool = False) -> None:
        self.repo = repo.resolve()
        self.strict = strict
        self.results: List[CheckResult] = []
        self._cfg: Optional[Dict[str, Any]] = None

    def record(
        self,
        phase: int,
        name: str,
        status: str,
        detail: str,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.results.append(
            CheckResult(
                phase=phase,
                name=name,
                status=status,
                detail=detail,
                metrics=metrics or {},
            )
        )

    def _load_cfg(self) -> Optional[Dict[str, Any]]:
        if self._cfg is not None:
            return self._cfg
        cfg_path = self.repo / "configs/default.yaml"
        if not cfg_path.exists():
            return None
        try:
            import yaml  # type: ignore

            self._cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            return self._cfg
        except Exception:
            return None

    # -----------------------------------------------------------------------
    # Phase 1: Repository Scaffolding, Environment & Config
    # -----------------------------------------------------------------------
    def eval_phase1(self) -> None:
        required_dirs = [
            "configs",
            "src",
            "tests",
            "scripts",
            "artifacts",
        ]
        missing = [d for d in required_dirs if not (self.repo / d).exists()]
        if missing:
            self.record(1, "repo_structure", "FAIL", f"Missing directories: {missing}")
        else:
            self.record(1, "repo_structure", "PASS", "All required project directories exist.")

        # Config validation (keys AND physical bounds)
        cfg_path = self.repo / "configs/default.yaml"
        if not cfg_path.exists():
            self.record(1, "config_yaml", "FAIL", f"Missing {cfg_path}")
        else:
            try:
                import yaml  # type: ignore

                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                self._cfg = cfg
                params = (cfg.get("dataset") or {}).get("parameters") or {}
                missing_keys = [k for k in EXPECTED_PARAM_BOUNDS if k not in params]
                bound_mismatches = []
                for k, (lo, hi) in EXPECTED_PARAM_BOUNDS.items():
                    if k in params and isinstance(params[k], dict):
                        p_min = _safe_float(params[k].get("min"))
                        p_max = _safe_float(params[k].get("max"))
                        if p_min != lo or p_max != hi:
                            bound_mismatches.append((k, (p_min, p_max), (lo, hi)))
                if missing_keys or bound_mismatches:
                    parts = []
                    if missing_keys:
                        parts.append(f"missing keys: {missing_keys}")
                    if bound_mismatches:
                        parts.append(f"bound mismatches: {bound_mismatches}")
                    self.record(1, "config_yaml", "FAIL", "configs/default.yaml issues: " + "; ".join(parts))
                else:
                    self.record(
                        1,
                        "config_yaml",
                        "PASS",
                        "configs/default.yaml valid with all 7 parameters and expected bounds.",
                    )
            except ImportError:
                self.record(1, "config_yaml", "WARN", "PyYAML not installed; skipped YAML parse check.")
            except Exception as exc:
                self.record(1, "config_yaml", "FAIL", f"Failed parsing configs/default.yaml: {exc}")

        # Python dependencies check
        pkgs = [
            "numpy",
            "scipy",
            "pandas",
            "pydantic",
            "gmsh",
            "torch",
            "torch_geometric",
            "h5py",
            "streamlit",
            "plotly",
            "pyvista",
        ]
        missing_pkgs = [p for p in pkgs if importlib.util.find_spec(p) is None]
        if missing_pkgs:
            self.record(1, "python_dependencies", "WARN", f"Missing optional/stack packages: {missing_pkgs}")
        else:
            self.record(1, "python_dependencies", "PASS", "All core Python scientific/ML packages importable.")

        # OpenFOAM CLI check (native PATH or Docker backend per configs/default.yaml)
        foam_bins = ["blockMesh", "checkMesh", "chtMultiRegionSimpleFoam"]
        missing_bins = [b for b in foam_bins if shutil.which(b) is None]
        cfg = self._load_cfg() or {}
        cfd_backend = str((cfg.get("cfd") or {}).get("backend", "openfoam")).lower()
        if not missing_bins:
            self.record(1, "openfoam_cli", "PASS", "OpenFOAM meshing and CHT solver binaries available on PATH.")
        elif cfd_backend == "docker" and shutil.which("docker") is not None:
            image = (cfg.get("cfd") or {}).get("image", "opencfd/openfoam-default:latest")
            self.record(
                1,
                "openfoam_cli",
                "PASS",
                f"Docker backend configured; Docker CLI available for image '{image}'.",
            )
        else:
            self.record(1, "openfoam_cli", "WARN", f"OpenFOAM binaries not on PATH: {missing_bins}")

    # -----------------------------------------------------------------------
    # Phase 2: Parametric Geometry & Mesh Independence
    # -----------------------------------------------------------------------
    def eval_phase2(self) -> None:
        manifest_path = self.repo / "artifacts/dataset/manifest.csv"
        if not manifest_path.exists():
            self.record(2, "lhs_parameter_bounds", "FAIL", f"Missing {manifest_path}")
        else:
            rows = _read_csv(manifest_path)
            if not rows:
                self.record(2, "lhs_parameter_bounds", "FAIL", "manifest.csv is empty.")
            else:
                violations = []
                checked_values = 0
                missing_cols = [p for p in EXPECTED_PARAM_BOUNDS if p not in rows[0]]
                for idx, row in enumerate(rows):
                    for param, (lo, hi) in EXPECTED_PARAM_BOUNDS.items():
                        raw = row.get(param)
                        val = _safe_float(raw)
                        if val is None:
                            continue
                        checked_values += 1
                        if not (lo <= val <= hi):
                            violations.append((idx, param, val))
                        elif param == "n_fins" and abs(val - round(val)) > 1e-6:
                            violations.append((idx, param, f"{val} (not integer)"))
                if missing_cols:
                    self.record(
                        2,
                        "lhs_parameter_bounds",
                        "FAIL",
                        f"manifest.csv missing expected parameter columns: {missing_cols}",
                    )
                elif checked_values == 0:
                    self.record(2, "lhs_parameter_bounds", "FAIL", "No numeric parameter values checked in manifest.csv.")
                elif violations:
                    self.record(
                        2,
                        "lhs_parameter_bounds",
                        "FAIL",
                        f"{len(violations)} out-of-range/invalid values (first 3: {violations[:3]})",
                    )
                else:
                    self.record(
                        2,
                        "lhs_parameter_bounds",
                        "PASS",
                        f"All {len(rows)} sampled configurations ({checked_values} values) fall within HeatNet bounds.",
                        {"sampled_cases": len(rows), "checked_values": checked_values},
                    )

        mi_path = self.repo / "artifacts/reports/mesh_independence.json"
        if not mi_path.exists():
            self.record(2, "mesh_independence", "FAIL", f"Missing {mi_path}")
        else:
            try:
                mi = json.loads(mi_path.read_text(encoding="utf-8"))
                delta = mi.get("peak_temp_rel_diff")
                if delta is None:
                    delta = mi.get("max_temp_diff_k")

                # Inspect structured levels written by scripts/mesh_independence.py
                levels = mi.get("levels") or []
                all_mesh_ok = mi.get("all_mesh_ok")
                t_max_vals = [
                    _safe_float((lvl.get("solution") or {}).get("t_max_k"))
                    for lvl in levels
                    if isinstance(lvl, dict)
                ]
                t_max_solved = [v for v in t_max_vals if v is not None]

                if delta is not None and float(delta) <= 2.0:
                    self.record(2, "mesh_independence", "PASS", f"Mesh-independence verified (delta={delta}).", mi)
                elif len(t_max_solved) >= 2 and all_mesh_ok is not False:
                    spread = abs(t_max_solved[-1] - t_max_solved[-2])
                    rel_diff = spread / max(abs(t_max_solved[-1]), 1e-9)
                    status = "PASS" if rel_diff <= 0.02 or spread <= 2.0 else "WARN"
                    self.record(
                        2,
                        "mesh_independence",
                        status,
                        f"Mesh-independence CFD delta = {spread:.3f} K ({rel_diff * 100:.2f}%).",
                        {"t_max_spread_k": round(spread, 4), "rel_diff": round(rel_diff, 5), "all_mesh_ok": all_mesh_ok},
                    )
                elif all_mesh_ok is True:
                    self.record(
                        2,
                        "mesh_independence",
                        "WARN",
                        f"All {len(levels)} mesh levels passed checkMesh, but CFD solution metrics are pending.",
                        {"all_mesh_ok": True, "cell_growth": mi.get("cell_growth")},
                    )
                else:
                    self.record(
                        2,
                        "mesh_independence",
                        "FAIL" if all_mesh_ok is False else "WARN",
                        f"Mesh-independence check incomplete or failed (all_mesh_ok={all_mesh_ok}, delta={delta}).",
                        {"all_mesh_ok": all_mesh_ok},
                    )
            except Exception as exc:
                self.record(2, "mesh_independence", "FAIL", f"Invalid mesh_independence.json: {exc}")

    # -----------------------------------------------------------------------
    # Phase 3: Parallel OpenFOAM CHT Pipeline & QA
    # -----------------------------------------------------------------------
    def eval_phase3(self) -> None:
        manifest_path = self.repo / "artifacts/dataset/manifest.csv"
        if not manifest_path.exists():
            self.record(3, "cfd_qa_manifest", "FAIL", f"Missing {manifest_path}")
            return

        rows = _read_csv(manifest_path)
        passed = [r for r in rows if _is_passed_row(r)]
        n_passed = len(passed)

        if n_passed >= TARGET_CASES:
            self.record(3, "cfd_case_count", "PASS", f"{n_passed} valid CFD cases (target >= {TARGET_CASES}).", {"valid_cases": n_passed})
        elif n_passed >= FALLBACK_CASES:
            self.record(3, "cfd_case_count", "WARN", f"{n_passed} valid CFD cases (meets {FALLBACK_CASES} fallback, below {TARGET_CASES} target).", {"valid_cases": n_passed})
        else:
            self.record(3, "cfd_case_count", "FAIL", f"Only {n_passed} valid CFD cases (need >= {FALLBACK_CASES} fallback).", {"valid_cases": n_passed})

        if not passed:
            self.record(3, "cfd_physics_qa", "FAIL", "No QA-passed CFD cases available to verify thermal/energy bounds.")
            return

        bad_physics = []
        raw_root = self.repo / "artifacts/dataset/raw_openfoam"
        eb_checked = 0
        for r in passed:
            cid = r.get("case_id", "")
            t_in = _safe_float(r.get("inlet_temp_k"))
            if t_in is None:
                t_in = _safe_float(r.get("inlet_temp"))
            t_max = _safe_float(r.get("t_max_k"))
            if t_max is None:
                t_max = _safe_float(r.get("t_max") or r.get("T_max"))
            eb_err = _safe_float(r.get("energy_balance_error"))

            if eb_err is None and cid:
                qa_path = raw_root / cid / "cfd_qa.json"
                if qa_path.is_file():
                    try:
                        qa = json.loads(qa_path.read_text(encoding="utf-8"))
                        eb_err = _safe_float(qa.get("energy_balance_error"))
                        if eb_err is None:
                            eb_err = _safe_float((qa.get("energy") or {}).get("rel_error"))
                    except Exception:
                        pass

            if t_max is not None and (math.isnan(t_max) or t_max > MAX_TEMP_K or (t_in is not None and t_max < t_in - 1e-3)):
                bad_physics.append((cid, f"t_max_k={t_max} (t_in={t_in}, max={MAX_TEMP_K})"))
            if eb_err is not None:
                eb_checked += 1
                if eb_err > MAX_ENERGY_BALANCE_ERR:
                    bad_physics.append((cid, f"energy_balance_error={eb_err:.4f} > {MAX_ENERGY_BALANCE_ERR}"))

        if bad_physics:
            self.record(
                3,
                "cfd_physics_qa",
                "FAIL",
                f"{len(bad_physics)} passed cases violate thermal/energy QA: {bad_physics[:3]}",
                {"checked": n_passed, "energy_checked": eb_checked},
            )
        else:
            self.record(
                3,
                "cfd_physics_qa",
                "PASS",
                f"All {n_passed} passed CFD cases satisfy thermal bounds (energy verified on {eb_checked}).",
                {"checked": n_passed, "energy_checked": eb_checked},
            )

    # -----------------------------------------------------------------------
    # Phase 4: Mesh-to-Graph Conversion & Leakage-Free Splits
    # -----------------------------------------------------------------------
    def eval_phase4(self) -> None:
        splits_path = self.repo / "artifacts/dataset/splits.json"
        if not splits_path.exists():
            self.record(4, "leakage_free_splits", "FAIL", f"Missing {splits_path}")
        else:
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            train_ids = set(splits.get("train", []))
            val_ids = set(splits.get("val", []))
            test_ids = set(splits.get("test", []))

            overlap = (train_ids & val_ids) | (train_ids & test_ids) | (val_ids & test_ids)
            total = len(train_ids) + len(val_ids) + len(test_ids)
            family_leak = []
            manifest_path = self.repo / "artifacts/dataset/manifest.csv"
            if manifest_path.exists() and not overlap and total > 0:
                rows_by_id = {r.get("case_id", ""): r for r in _read_csv(manifest_path)}
                reserved_groups = {"test_unseen_family", "test_high_heat_flux"}
                for cid in train_ids | val_ids:
                    r = rows_by_id.get(cid)
                    if r and r.get("selection_group") in reserved_groups:
                        family_leak.append((cid, r.get("selection_group")))

            if overlap:
                self.record(4, "leakage_free_splits", "FAIL", f"Data leakage detected! Overlapping case IDs: {list(overlap)[:5]}")
            elif family_leak:
                self.record(4, "leakage_free_splits", "FAIL", f"Reserved OOD/family leakage into train/val: {family_leak[:5]}")
            elif total == 0:
                self.record(4, "leakage_free_splits", "FAIL", "splits.json contains zero case IDs.")
            else:
                ratios = {
                    "train": round(len(train_ids) / total, 3),
                    "val": round(len(val_ids) / total, 3),
                    "test": round(len(test_ids) / total, 3),
                }
                self.record(4, "leakage_free_splits", "PASS", f"Zero case/family overlap across {total} cases; ratios={ratios}.", ratios)

        scaler_path = self.repo / "artifacts/dataset/scaler.json"
        if not scaler_path.exists():
            self.record(4, "train_only_scaler", "FAIL", f"Missing {scaler_path}")
        else:
            scaler = json.loads(scaler_path.read_text(encoding="utf-8"))
            fit_split = scaler.get("fitted_on")
            if fit_split is None:
                fit_split = scaler.get("fit_split")
            if fit_split != "train":
                self.record(4, "train_only_scaler", "FAIL", f"Scaler fitted_on='{fit_split}' instead of 'train'!")
            else:
                self.record(4, "train_only_scaler", "PASS", "Feature scaler present and fitted strictly on train split.")

        # Graph tensor integrity spot check (HDF5 store preferred, .pt fallback)
        graph_dir = self.repo / "artifacts/dataset/graphs"
        h5_path = graph_dir / "graphs.h5"
        pt_files = sorted(graph_dir.glob("*.pt"))[:5] if graph_dir.exists() else []
        if h5_path.is_file():
            try:
                import h5py  # type: ignore
                import numpy as np  # type: ignore

                with h5py.File(h5_path, "r") as fh:
                    if "case_ids" not in fh:
                        raise ValueError("graphs.h5 missing 'case_ids' dataset")
                    cids = [c.decode() if isinstance(c, (bytes, bytearray)) else str(c) for c in fh["case_ids"][()]]
                    if not cids:
                        raise ValueError("graphs.h5 contains zero cases")
                    sample_ids = cids[:5]
                    for cid in sample_ids:
                        grp = fh[cid]
                        for attr in ("x", "edge_index", "edge_attr", "y", "u_aux", "t_max"):
                            if attr not in grp:
                                raise ValueError(f"{cid} missing dataset '{attr}'")
                            arr = grp[attr][()]
                            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                                raise ValueError(f"{cid}.{attr} contains NaN/Inf")
                self.record(
                    4,
                    "graph_tensor_integrity",
                    "PASS",
                    f"Verified finite HDF5 tensors on {len(sample_ids)}/{len(cids)} cases in graphs.h5.",
                    {"total_graphs": len(cids), "checked": len(sample_ids)},
                )
            except ImportError:
                self.record(4, "graph_tensor_integrity", "WARN", "h5py/numpy not installed; skipped graphs.h5 inspection.")
            except Exception as exc:
                self.record(4, "graph_tensor_integrity", "FAIL", f"graphs.h5 integrity failure: {exc}")
        elif pt_files:
            try:
                import torch  # type: ignore

                for gf in pt_files:
                    g = torch.load(gf, map_location="cpu", weights_only=False)
                    for attr in ("x", "edge_index", "edge_attr", "y"):
                        t = getattr(g, attr, None)
                        if t is None:
                            raise ValueError(f"{gf.name} missing attribute '{attr}'")
                        if t.is_floating_point() and not torch.isfinite(t).all():
                            raise ValueError(f"{gf.name}.{attr} contains NaN/Inf")
                self.record(4, "graph_tensor_integrity", "PASS", f"Verified finite tensors on {len(pt_files)} sample .pt graphs.")
            except ImportError:
                self.record(4, "graph_tensor_integrity", "WARN", "PyTorch not installed; skipped .pt tensor inspection.")
            except Exception as exc:
                self.record(4, "graph_tensor_integrity", "FAIL", f"Graph integrity failure: {exc}")
        else:
            self.record(4, "graph_tensor_integrity", "FAIL", f"No graphs.h5 or .pt graph files found in {graph_dir}")

    # -----------------------------------------------------------------------
    # Phase 5: Physics-Informed Graph Neural Operator & Composite Loss
    # -----------------------------------------------------------------------
    def eval_phase5(self) -> None:
        model_file = self.repo / "src/heatnet/model.py"
        loss_file = self.repo / "src/heatnet/losses.py"
        missing = [str(p.relative_to(self.repo)) for p in (model_file, loss_file) if not p.exists()]
        if missing:
            self.record(5, "model_and_loss_files", "FAIL", f"Missing core Phase 5 modules: {missing}")
            return

        for f in (model_file, loss_file):
            try:
                py_compile.compile(str(f), doraise=True)
            except py_compile.PyCompileError as exc:
                self.record(5, "model_and_loss_syntax", "FAIL", f"Syntax error in {f.name}: {exc}")
                return
        self.record(5, "model_and_loss_syntax", "PASS", "src/heatnet/model.py and losses.py compile cleanly.")

        # Check all 5 loss terms are implemented
        loss_src = loss_file.read_text(encoding="utf-8").lower()
        required_terms = ["data", "physics", "boundary", "interface", "peak"]
        absent = [t for t in required_terms if t not in loss_src]
        if absent:
            self.record(5, "five_term_physics_loss", "FAIL", f"Missing loss components in losses.py: {absent}")
        else:
            self.record(5, "five_term_physics_loss", "PASS", "All 5 composite loss components referenced in losses.py.")

    # -----------------------------------------------------------------------
    # Phase 6: Benchmarks, Targets & Ablations
    # -----------------------------------------------------------------------
    def eval_phase6(self) -> None:
        bench_path = self.repo / "artifacts/reports/benchmark_summary.csv"
        if not bench_path.exists():
            self.record(6, "benchmark_summary", "FAIL", f"Missing {bench_path}")
            return

        rows = _read_csv(bench_path)
        by_model = {str(r.get("model", "")).strip().lower(): r for r in rows}

        full_row = _find_exact_or_substr(
            by_model,
            exact=["heatnet_full", "heatnet", "proposed heatnet"],
            exclude=["data_only", "no_physics", "no physics"],
        )
        ablation_row = _find_exact_or_substr(
            by_model,
            exact=["heatnet_data_only", "heatnet (no physics)", "no_physics"],
            exclude=[],
        )

        if not full_row:
            self.record(6, "heatnet_targets", "FAIL", f"Could not find HeatNet row in {bench_path.name}.")
            return

        rel_l2 = _first_float(full_row, ("rel_l2_mean", "rel_l2_error"))
        peak_mae = _first_float(full_row, ("peak_mae_k_mean", "peak_temp_mae_k"))
        field_mae = _first_float(full_row, ("mae_k_mean", "field_mae_k"))
        speedup = _first_float(full_row, ("speedup", "speedup_vs_cfd"))

        failures = []
        if rel_l2 is None or rel_l2 > TARGET_REL_L2:
            failures.append(f"rel_l2={rel_l2} (target <= {TARGET_REL_L2})")
        if peak_mae is None or peak_mae > TARGET_PEAK_MAE_K:
            failures.append(f"peak_mae={peak_mae}K (target <= {TARGET_PEAK_MAE_K}K)")
        if field_mae is None or field_mae > TARGET_FIELD_MAE_K:
            failures.append(f"field_mae={field_mae}K (target <= {TARGET_FIELD_MAE_K}K)")
        if speedup is None or speedup < TARGET_SPEEDUP:
            failures.append(f"speedup={speedup}x (target >= {TARGET_SPEEDUP}x)")

        metrics = {
            "rel_l2_mean": rel_l2,
            "peak_mae_k_mean": peak_mae,
            "mae_k_mean": field_mae,
            "speedup": speedup,
        }
        if failures:
            self.record(6, "heatnet_targets", "FAIL", "Target metrics missed: " + "; ".join(failures), metrics)
        else:
            self.record(6, "heatnet_targets", "PASS", "All primary HeatNet accuracy and speed-up targets met.", metrics)

        if ablation_row:
            abl_l2 = _first_float(ablation_row, ("rel_l2_mean", "rel_l2_error"))
            if rel_l2 is not None and abl_l2 is not None and rel_l2 < abl_l2:
                self.record(6, "physics_ablation_gain", "PASS", f"Physics-informed HeatNet ({rel_l2:.4f}) beats data-only ablation ({abl_l2:.4f}).")
            else:
                self.record(6, "physics_ablation_gain", "WARN", f"Physics loss did not beat data-only ablation (full={rel_l2}, data_only={abl_l2}).")
        else:
            self.record(6, "physics_ablation_gain", "WARN", "No data-only ablation row found in benchmark_summary.csv.")

        # Physics-violation check: the full model should satisfy the PDE /
        # interface residuals better than the data-only ablation on the
        # identical test split (columns written by scripts/evaluate.py).
        full_phys = _first_float(full_row, ("physics_residual_mean",))
        full_iface = _first_float(full_row, ("interface_residual_mean",))
        if ablation_row:
            abl_phys = _first_float(ablation_row, ("physics_residual_mean",))
            abl_iface = _first_float(ablation_row, ("interface_residual_mean",))
        else:
            abl_phys = abl_iface = None
        if full_phys is not None and abl_phys is not None:
            phys_detail = (
                f"Mean PDE residual: full={full_phys:.6g} vs data-only={abl_phys:.6g}; "
                f"interface flux-jump residual: full={full_iface} vs data-only={abl_iface}."
            )
            status = "PASS" if full_phys < abl_phys else "WARN"
            self.record(6, "physics_residual_gain", status, phys_detail,
                        {"physics_residual_mean": full_phys, "interface_residual_mean": full_iface})
        else:
            self.record(6, "physics_residual_gain", "WARN",
                        "benchmark_summary.csv lacks physics_residual_mean for full/ablation rows "
                        "(re-run scripts/evaluate.py to populate physics-residual columns).")

    # -----------------------------------------------------------------------
    # Phase 7: AI-Assisted Design Exploration & Top-K CFD Verification
    # -----------------------------------------------------------------------
    def eval_phase7(self) -> None:
        cand_path = self.repo / "artifacts/screening/candidates.csv"
        legacy_top_path = self.repo / "artifacts/reports/top_designs.csv"
        summary_path = self.repo / "artifacts/reports/screening_summary.json"
        ver_path = self.repo / "artifacts/reports/top_designs_verified.csv"

        screen_csv = cand_path if cand_path.exists() else (legacy_top_path if legacy_top_path.exists() else None)
        if screen_csv is None:
            self.record(7, "design_screening", "FAIL", f"Missing {cand_path} (and legacy {legacy_top_path})")
        else:
            rows = _read_csv(screen_csv)
            top_selected = [r for r in rows if str(r.get("selected_top_k", "")).strip().lower() in {"true", "1", "yes"}]
            has_preds = sum(
                1
                for r in rows
                if _first_float(r, ("t_max_pred_k", "pred_t_max")) is not None
                and math.isfinite(_first_float(r, ("t_max_pred_k", "pred_t_max")) or float("nan"))
            )
            if len(rows) < 5 or has_preds < 5:
                self.record(
                    7,
                    "design_screening",
                    "FAIL",
                    f"Expected >= 5 predicted candidates in {screen_csv.name}, found {len(rows)} rows ({has_preds} finite preds).",
                )
            elif len(top_selected) == 0 and "selected_top_k" in (rows[0] if rows else {}):
                self.record(7, "design_screening", "FAIL", f"No Pareto top-K designs marked in {screen_csv.name}.")
            else:
                metrics = {
                    "candidates": len(rows),
                    "finite_predictions": has_preds,
                    "selected_top_k": len(top_selected),
                    "summary_present": summary_path.exists(),
                }
                detail = (
                    f"Found {len(rows)} screened candidates ({len(top_selected)} top-K selected)"
                    f" in {screen_csv.relative_to(self.repo)}."
                )
                status = "PASS" if summary_path.exists() else "WARN"
                if not summary_path.exists():
                    detail += " (missing screening_summary.json)"
                self.record(7, "design_screening", status, detail, metrics)

        if not ver_path.exists():
            self.record(7, "top_k_cfd_verification", "FAIL", f"Missing {ver_path}")
        else:
            rows = _read_csv(ver_path)
            errs: List[float] = []
            failed_cfd = 0
            for r in rows:
                pred = _first_float(r, ("surrogate_t_max_k", "pred_t_max"))
                cfd = _first_float(r, ("cfd_t_max_k", "cfd_t_max"))
                ok_raw = str(r.get("cfd_ok", "true")).strip().lower()
                if ok_raw in {"false", "0", "no"}:
                    failed_cfd += 1
                if pred is not None and cfd is not None and math.isfinite(pred) and math.isfinite(cfd):
                    errs.append(abs(pred - cfd))

            if not errs:
                self.record(
                    7,
                    "top_k_cfd_verification",
                    "FAIL",
                    "No valid surrogate_t_max_k / cfd_t_max_k pairs in top_designs_verified.csv.",
                )
            else:
                mean_err = sum(errs) / len(errs)
                if failed_cfd > 0:
                    status = "FAIL"
                elif mean_err <= TARGET_PEAK_MAE_K:
                    status = "PASS"
                elif mean_err < 3.0:
                    status = "WARN"
                else:
                    status = "FAIL"
                self.record(
                    7,
                    "top_k_cfd_verification",
                    status,
                    f"Top-{len(errs)} CFD verification mean peak error = {mean_err:.2f} K (cfd_failed={failed_cfd}).",
                    {"verified_count": len(errs), "failed_cfd": failed_cfd, "mean_peak_err_k": round(mean_err, 3)},
                )

    # -----------------------------------------------------------------------
    # Phase 8: Interactive Dashboard & Reproducibility Package
    # -----------------------------------------------------------------------
    def eval_phase8(self) -> None:
        dash = self.repo / "src/app/dashboard.py"
        readme = self.repo / "README.md"
        repro = self.repo / "scripts/reproduce_demo.sh"

        if not dash.exists():
            self.record(8, "dashboard_file", "FAIL", f"Missing {dash.relative_to(self.repo)}")
        else:
            try:
                py_compile.compile(str(dash), doraise=True)
                dash_src = dash.read_text(encoding="utf-8")
                if "streamlit" in dash_src and "plotly" in dash_src:
                    self.record(8, "dashboard_file", "PASS", "src/app/dashboard.py compiles cleanly and uses Streamlit/Plotly.")
                else:
                    self.record(8, "dashboard_file", "WARN", "src/app/dashboard.py compiles, but missing streamlit/plotly reference.")
            except py_compile.PyCompileError as exc:
                self.record(8, "dashboard_file", "FAIL", f"Syntax error in {dash.name}: {exc}")

        if not readme.exists():
            self.record(8, "readme_file", "FAIL", f"Missing {readme.relative_to(self.repo)}")
        elif readme.stat().st_size == 0:
            self.record(8, "readme_file", "FAIL", "README.md is empty.")
        else:
            self.record(8, "readme_file", "PASS", "README.md exists and is non-empty.")

        if not repro.exists():
            self.record(8, "reproduce_script", "FAIL", f"Missing {repro.relative_to(self.repo)}")
        else:
            repro_src = repro.read_text(encoding="utf-8")
            refs = sorted(set(re.findall(r"scripts/[A-Za-z0-9_.-]+\.py", repro_src)))
            missing_refs = [ref for ref in refs if not (self.repo / ref).exists()]
            if missing_refs:
                self.record(
                    8,
                    "reproduce_script",
                    "FAIL",
                    f"reproduce_demo.sh references missing scripts: {missing_refs}",
                    {"referenced_scripts": len(refs), "missing_scripts": missing_refs},
                )
            else:
                self.record(
                    8,
                    "reproduce_script",
                    "PASS",
                    f"scripts/reproduce_demo.sh exists and all {len(refs)} referenced scripts are present.",
                    {"referenced_scripts": len(refs)},
                )

    def run(self, phases: List[int]) -> int:
        dispatch: Dict[int, Callable[[], None]] = {
            1: self.eval_phase1,
            2: self.eval_phase2,
            3: self.eval_phase3,
            4: self.eval_phase4,
            5: self.eval_phase5,
            6: self.eval_phase6,
            7: self.eval_phase7,
            8: self.eval_phase8,
        }
        for p in phases:
            dispatch[p]()

        fails = sum(1 for r in self.results if r.status == "FAIL")
        warns = sum(1 for r in self.results if r.status == "WARN")
        return 1 if (fails > 0 or (self.strict and warns > 0)) else 0


# ---------------------------------------------------------------------------
# Helpers & CLI
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(val: Any) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _first_float(row: Dict[str, str], keys: Tuple[str, ...]) -> Optional[float]:
    for k in keys:
        v = _safe_float(row.get(k))
        if v is not None:
            return v
    return None


def _is_passed_row(row: Dict[str, str]) -> bool:
    status = str(row.get("status", "")).strip().lower()
    qa_status = str(row.get("qa_status", "")).strip().lower()
    if status == "solved" and qa_status in {"pass", "passed", "ok"}:
        return True
    return status in {"passed", "valid", "converged", "ok"}


def _find_exact_or_substr(
    by_model: Dict[str, Dict[str, str]],
    exact: List[str],
    exclude: List[str],
) -> Optional[Dict[str, str]]:
    for k in exact:
        if k in by_model:
            return by_model[k]
    for model_name, row in by_model.items():
        if any(ex in model_name for ex in exclude):
            continue
        if any(k in model_name for k in exact):
            return row
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="HeatNet Phase-Gate Evaluation Suite")
    parser.add_argument("--repo", default=".", help="Path to HeatNet repository root")
    parser.add_argument("--phase", default="all", help="Phase number (1-8) or 'all'")
    parser.add_argument("--strict", action="store_true", help="Treat WARN checks as FAIL")
    parser.add_argument("--json-out", default=None, help="Optional path to write JSON scorecard")
    args = parser.parse_args()

    if args.phase.lower() == "all":
        phases = list(range(1, 9))
    else:
        phases = [int(p.strip()) for p in args.phase.split(",")]
        for p in phases:
            if p not in range(1, 9):
                raise SystemExit(f"Invalid phase '{p}'. Choose 1-8 or 'all'.")

    runner = EvalRunner(Path(args.repo), strict=args.strict)
    exit_code = runner.run(phases)

    print("=" * 72)
    print(f"HEATNET EVAL SCORECARD  |  Repo: {runner.repo}  |  Phases: {phases}")
    print("=" * 72)
    for r in runner.results:
        print(f"[Phase {r.phase}] [{r.status:4s}] {r.name:28s} — {r.detail}")

    summary = {
        "pass": sum(1 for r in runner.results if r.status == "PASS"),
        "warn": sum(1 for r in runner.results if r.status == "WARN"),
        "fail": sum(1 for r in runner.results if r.status == "FAIL"),
        "exit_code": exit_code,
    }
    print("-" * 72)
    print(f"SUMMARY: {summary['pass']} PASS | {summary['warn']} WARN | {summary['fail']} FAIL  (exit={exit_code})")

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "checks": [asdict(r) for r in runner.results]}
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON scorecard written to: {out}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
