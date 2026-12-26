"""CFD solver-log and VTK quality assurance for Phase 3.

Gate 3 requires that every accepted case is converged and physically consistent:
solver log residual/continuity checks, maximum temperature, non-stagnant flow,
outlet advective enthalpy flux matching the imposed base heat input, and boundary
condition sanity.

OpenFOAM ``foamToVTK -ascii`` writes one ``internal.vtu`` plus one ``.vtp`` per
boundary patch for each region.  All coordinates are in metres because the
OpenFOAM meshes are SI-scaled after Gmsh conversion.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np


# --------------------------------------------------------------------------------------
# Solver log
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SolverLogSummary:
    iterations: int
    completed: bool
    fatal_error: str
    solver_version: str
    final_initial_residuals: dict[str, float]
    final_final_residuals: dict[str, float]
    max_final_residual: float
    final_continuity_error: float
    final_global_continuity_error: float
    final_min_max_t: dict[str, tuple[float, float]]
    log_t_max_k: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TIME_RE = re.compile(r"^Time = (\d+)\s*$", re.MULTILINE)
_SOLVE_RE = re.compile(
    r"Solving for ([A-Za-z0-9_]+), Initial residual = ([\d.eE+-]+), "
    r"Final residual = ([\d.eE+-]+), No Iterations (\d+)"
)
_REGION_RE = re.compile(r"Solving for (fluid|solid) region")
_T_RE = re.compile(r"Min/max T:([\d.eE+-]+) ([\d.eE+-]+)")
_TURBULENCE_VARS = {"k", "omega", "epsilon", "nut"}
_CONT_RE = re.compile(
    r"time step continuity errors : sum local = ([\d.eE+-]+), global = ([\d.eE+-]+), cumulative = ([\d.eE+-]+)"
)


def parse_solver_log(text: str) -> SolverLogSummary:
    """Parse the final time step of a ``chtMultiRegionSimpleFoam`` log."""
    matches = list(_TIME_RE.finditer(text))
    iterations = int(matches[-1].group(1)) if matches else 0
    final_block = text[matches[-1].start():] if matches else ""

    region: str | None = None
    initial: dict[str, float] = {}
    final: dict[str, float] = {}
    minmax: dict[str, tuple[float, float]] = {}
    for line in final_block.splitlines():
        rm = _REGION_RE.search(line)
        if rm:
            region = rm.group(1)
            continue
        sm = _SOLVE_RE.search(line)
        if sm and region:
            var, r_init, r_final, _ = sm.groups()
            key = f"{region}.{var}"
            initial[key] = max(initial.get(key, 0.0), float(r_init))
            final[key] = float(r_final)
            continue
        tm = _T_RE.search(line)
        if tm and region:
            minmax[region] = (float(tm.group(1)), float(tm.group(2)))

    cont_matches = _CONT_RE.findall(final_block)
    if cont_matches:
        sum_local, global_err, _cumulative = cont_matches[-1]
        continuity = abs(float(sum_local))
        global_continuity = abs(float(global_err))
    else:
        continuity = 0.0
        global_continuity = 0.0

    log_t_max = max((float(m.group(2)) for m in _T_RE.finditer(text)), default=0.0)
    fatal = ""
    if "FOAM FATAL" in text:
        idx = text.find("FOAM FATAL")
        fatal = " ".join(text[idx : idx + 240].split())

    version_match = re.search(r"OPENFOAM=(\d+)", text) or re.search(r"Version:\s+(\S+)", text)
    version = version_match.group(1) if version_match else ""

    completed = bool(re.search(r"^End\s*$", text, re.MULTILINE)) and not fatal

    return SolverLogSummary(
        iterations=iterations,
        completed=completed,
        fatal_error=fatal,
        solver_version=version,
        final_initial_residuals=initial,
        final_final_residuals=final,
        # The QA residual bar mirrors the solver's residualControl stopping
        # criteria (momentum / pressure / energy). RAS turbulence variables
        # (k, omega, epsilon, nut) are excluded: their OpenFOAM residuals are
        # normalised differently and are not part of the convergence contract
        # for the solved fields (they remain available in the per-variable dict).
        max_final_residual=max(
            (v for kk, v in initial.items()
             if kk.rsplit(".", 1)[-1] not in _TURBULENCE_VARS),
            default=0.0,
        ),
        final_continuity_error=continuity,
        final_global_continuity_error=global_continuity,
        final_min_max_t=minmax,
        log_t_max_k=log_t_max,
    )


# --------------------------------------------------------------------------------------
# VTK parsing (foamToVTK -ascii XML output)
# --------------------------------------------------------------------------------------
def _data_array(parent: ET.Element | None, name: str, *, dtype: type = float) -> np.ndarray:
    if parent is None:
        raise ValueError(f"missing VTK parent element for array '{name}'")
    for da in parent.iter("DataArray"):
        if da.get("Name") == name:
            if da.get("format", "ascii") != "ascii":
                raise ValueError(f"VTK array '{name}' is not ascii")
            text = (da.text or "").strip()
            ncomp = int(da.get("NumberOfComponents", "1"))
            nums = np.fromstring(text, sep=" ", dtype=float) if text else np.array([], dtype=float)
            if ncomp > 1:
                nums = nums.reshape(-1, ncomp)
            return nums.astype(dtype, copy=False)
    raise ValueError(f"VTK array '{name}' not found")


def _cell_fields(piece: ET.Element) -> dict[str, np.ndarray]:
    cell_data = piece.find("CellData")
    if cell_data is None:
        return {}
    out: dict[str, np.ndarray] = {}
    for da in cell_data.findall("DataArray"):
        name = da.get("Name")
        if name:
            out[name] = _data_array(cell_data, name)
    return out


def read_vtu(path: str | Path) -> dict[str, Any]:
    """Read an ASCII VTK UnstructuredGrid (.vtu) internal field file."""
    root = ET.parse(path).getroot()
    piece = next(root.iter("Piece"))
    points = _data_array(piece.find("Points"), "Points")
    cells = piece.find("Cells")
    connectivity = _data_array(cells, "connectivity", dtype=int)
    offsets = _data_array(cells, "offsets", dtype=int)
    return {
        "points": points,
        "connectivity": connectivity,
        "offsets": offsets,
        "cell": _cell_fields(piece),
    }


def read_vtp(path: str | Path) -> dict[str, Any]:
    """Read an ASCII VTK PolyData (.vtp) boundary patch file."""
    root = ET.parse(path).getroot()
    piece = next(root.iter("Piece"))
    points = _data_array(piece.find("Points"), "Points")
    polys = piece.find("Polys")
    connectivity = _data_array(polys, "connectivity", dtype=int)
    offsets = _data_array(polys, "offsets", dtype=int)
    return {
        "points": points,
        "connectivity": connectivity,
        "offsets": offsets,
        "cell": _cell_fields(piece),
    }


def polygon_geometry(points: np.ndarray, connectivity: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (face centres, outward-ordered area vectors, face areas) in metres."""
    n_faces = len(offsets)
    centres = np.zeros((n_faces, 3))
    vectors = np.zeros((n_faces, 3))
    start = 0
    for i, end in enumerate(offsets):
        ids = connectivity[start:end]
        start = int(end)
        p = points[ids]
        centres[i] = p.mean(axis=0)
        s = np.zeros(3)
        for j in range(len(p)):
            s += np.cross(p[j], p[(j + 1) % len(p)])
        vectors[i] = 0.5 * s
    areas = np.linalg.norm(vectors, axis=1)
    return centres, vectors, areas


def latest_vtk_time(case_dir: str | Path, region: str) -> int | None:
    vtk_dir = Path(case_dir) / "VTK" / region
    if not vtk_dir.is_dir():
        return None
    times: list[int] = []
    for child in vtk_dir.iterdir():
        if child.is_dir() and child.name.startswith("case_"):
            suffix = child.name.split("_", 1)[1]
            if suffix.isdigit():
                times.append(int(suffix))
    return max(times) if times else None


def _orient_vectors(vectors: np.ndarray, areas: np.ndarray, expected_normal: np.ndarray) -> np.ndarray:
    """Flip patch area vectors when their ordering points into the fluid region."""
    if len(vectors) == 0:
        return vectors
    weighted = (vectors * areas[:, None]).sum(axis=0)
    if float(np.dot(weighted, expected_normal)) < 0.0:
        return -vectors
    return vectors


def _foam_patch_block(text: str, patch: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(patch)}\s*\n\s*\{{", text, re.MULTILINE)
    if not match:
        return None
    start = text.find("{", match.start())
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def read_foam_patch_scalar_values(path: str | Path, patch: str) -> np.ndarray | None:
    """Read a boundaryField patch 'value' list from an OpenFOAM ASCII field file."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    block = _foam_patch_block(text, patch)
    if block is None:
        return None
    uniform = re.search(r"\bvalue\s+uniform\s+([^;]+);", block)
    if uniform:
        token = uniform.group(1).strip()
        try:
            return np.array([float(token)], dtype=float)
        except ValueError:
            return None
    nonuniform = re.search(r"\bvalue\s+nonuniform\s+List<scalar>\s+(\d+)\s*\((.*?)\)\s*;", block, re.S)
    if not nonuniform:
        return None
    expected = int(nonuniform.group(1))
    values = np.fromstring(nonuniform.group(2), sep=" ", dtype=float)
    if values.size != expected:
        return None
    return values


# --------------------------------------------------------------------------------------
# QA evaluation
# --------------------------------------------------------------------------------------
def evaluate_checks(cfg, metrics: Mapping[str, Any]) -> tuple[dict[str, bool], tuple[str, ...]]:
    """Evaluate the config QA thresholds against pre-computed metrics."""
    qa_cfg = cfg.qa
    tolerance = 1e-9
    checks = {
        "solver_completed": bool(metrics["solver_completed"]) and not metrics.get("fatal_error"),
        "iterations": int(metrics["iterations"]) >= int(cfg.cfd.min_iterations),
        "residual": float(metrics["max_final_residual"]) <= float(qa_cfg.max_final_residual),
        "continuity": float(metrics["max_continuity_error"]) <= float(qa_cfg.max_continuity_error),
        "energy_balance": float(metrics["energy_balance_error"]) <= float(qa_cfg.energy_balance_rtol) + tolerance,
        "fluid_velocity": float(metrics["min_fluid_velocity_magnitude"]) >= float(qa_cfg.min_fluid_velocity_magnitude),
        "max_temperature": float(metrics["t_max_k"]) <= float(qa_cfg.max_temperature_k) + tolerance
        and math.isfinite(float(metrics["t_max_k"])),
        "boundary_conditions": bool(metrics.get("boundary_conditions_ok", True)),
        "vtk": bool(metrics.get("vtk_ok", True)),
    }
    reasons = tuple(name for name, ok in checks.items() if not ok)
    return checks, reasons


def _failure_detail(name: str, metrics: Mapping[str, Any], cfg) -> str:
    if name == "solver_completed":
        return f"solver did not complete cleanly: {metrics.get('fatal_error') or 'missing End'}"
    if name == "iterations":
        return f"iterations {metrics.get('iterations')} < {cfg.cfd.min_iterations}"
    if name == "residual":
        return f"max final residual {metrics.get('max_final_residual'):.3e} > {cfg.qa.max_final_residual:.1e}"
    if name == "continuity":
        return f"final continuity error {metrics.get('max_continuity_error'):.3e} > {cfg.qa.max_continuity_error:.1e}"
    if name == "energy_balance":
        return f"energy imbalance {metrics.get('energy_balance_error'):.3e} > {cfg.qa.energy_balance_rtol:.3f}"
    if name == "fluid_velocity":
        return f"mean fluid speed {metrics.get('min_fluid_velocity_magnitude'):.3e} < {cfg.qa.min_fluid_velocity_magnitude:.1e}"
    if name == "max_temperature":
        return f"max temperature {metrics.get('t_max_k'):.2f} K > {cfg.qa.max_temperature_k:.1f} K"
    if name == "boundary_conditions":
        return f"boundary conditions: {metrics.get('boundary_detail', 'failed')}"
    if name == "vtk":
        return f"VTK output: {metrics.get('vtk_detail', 'failed')}"
    return name


def evaluate_case_qa(
    case_dir: str | Path,
    cfg,
    row: Mapping[str, Any],
    *,
    log_text: str | None = None,
) -> dict[str, Any]:
    """Run all Phase 3 QA checks for one case directory; never raises."""
    case = Path(case_dir)
    result: dict[str, Any] = {
        "case_id": str(row.get("case_id", case.name)),
        "checks": {},
        "reasons": [],
        "ok": False,
        "failure_reason": "",
    }
    try:
        log_path = case / f"log.{cfg.cfd.solver}"
        if log_text is None:
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        summary = parse_solver_log(log_text)
        result["solver_version"] = summary.solver_version
        result["iterations"] = summary.iterations
        result["residuals"] = {
            "final_iteration": summary.iterations,
            "max_final_residual": summary.max_final_residual,
            "threshold": float(cfg.qa.max_final_residual),
            "by_variable": summary.final_initial_residuals,
        }
        result["continuity"] = {
            "final_sum_local": summary.final_continuity_error,
            "final_global": summary.final_global_continuity_error,
            "threshold": float(cfg.qa.max_continuity_error),
        }
        result["log_t_max_k"] = summary.log_t_max_k
        result["log_min_max_t"] = {k: list(v) for k, v in summary.final_min_max_t.items()}

        # -- VTK fields ---------------------------------------------------------
        fluid_time = latest_vtk_time(case, "fluid")
        solid_time = latest_vtk_time(case, "solid")
        vtk_ok = fluid_time is not None and solid_time is not None and fluid_time == solid_time
        vtk_detail = ""
        if not vtk_ok:
            vtk_detail = f"missing/mismatched VTK times: fluid={fluid_time}, solid={solid_time}"
        vtk_time = fluid_time if fluid_time is not None else solid_time
        result["vtk_time"] = vtk_time

        t_fluid_max = t_solid_max = t_fluid_min = t_solid_min = float("nan")
        mean_speed = max_speed = float("nan")
        q_in = q_out = energy_error = float("nan")
        q_out_vtk = float("nan")
        flux_source = "none"
        mass_balance_rel = float("nan")
        inlet_temp_mean = inlet_speed_mean = float("nan")
        heated_base_area_vtk = float("nan")
        boundary_detail = ""
        boundary_ok = False

        if vtk_ok and vtk_time is not None:
            fluid_dir = case / "VTK" / "fluid" / f"case_{vtk_time}"
            solid_dir = case / "VTK" / "solid" / f"case_{vtk_time}"
            fluid_internal = read_vtu(fluid_dir / "internal.vtu")
            solid_internal = read_vtu(solid_dir / "internal.vtu")
            t_fluid = np.asarray(fluid_internal["cell"]["T"], dtype=float)
            t_solid = np.asarray(solid_internal["cell"]["T"], dtype=float)
            u_fluid = np.asarray(fluid_internal["cell"]["U"], dtype=float)
            if u_fluid.ndim == 1:
                u_fluid = u_fluid.reshape(-1, 1)
            speed = np.linalg.norm(u_fluid[:, :3], axis=1)
            t_fluid_min, t_fluid_max = float(t_fluid.min()), float(t_fluid.max())
            t_solid_min, t_solid_max = float(t_solid.min()), float(t_solid.max())
            mean_speed = float(speed.mean())
            max_speed = float(speed.max())
            if not (np.isfinite(t_fluid).all() and np.isfinite(t_solid).all() and np.isfinite(speed).all()):
                vtk_ok = False
                vtk_detail = "non-finite values in VTK fields"

            # Boundary enthalpy fluxes
            rho = float(cfg.materials.fluid["rho"])
            cp = float(cfg.materials.fluid["cp"])
            t_inlet = float(row["inlet_temp_k"])
            u_inlet = float(row["inlet_velocity_mps"])
            inlet = read_vtp(fluid_dir / "boundary" / "inlet.vtp")
            outlet = read_vtp(fluid_dir / "boundary" / "outlet.vtp")
            _, inlet_vec, inlet_area = polygon_geometry(inlet["points"], inlet["connectivity"], inlet["offsets"])
            _, outlet_vec, outlet_area = polygon_geometry(outlet["points"], outlet["connectivity"], outlet["offsets"])
            # Outward normals: x < 0 at inlet, x > 0 at outlet.
            inlet_vec = _orient_vectors(inlet_vec, inlet_area, np.array([-1.0, 0.0, 0.0]))
            outlet_vec = _orient_vectors(outlet_vec, outlet_area, np.array([1.0, 0.0, 0.0]))
            inlet_t = np.asarray(inlet["cell"]["T"], dtype=float)
            inlet_u = np.asarray(inlet["cell"]["U"], dtype=float)
            outlet_t = np.asarray(outlet["cell"]["T"], dtype=float)
            outlet_u = np.asarray(outlet["cell"]["U"], dtype=float)
            if inlet_u.ndim == 1:
                inlet_u = inlet_u.reshape(-1, 1)
            if outlet_u.ndim == 1:
                outlet_u = outlet_u.reshape(-1, 1)

            inlet_flux_vtk = rho * np.sum(inlet_u[:, :3] * inlet_vec, axis=1)  # kg/s per face
            outlet_flux_vtk = rho * np.sum(outlet_u[:, :3] * outlet_vec, axis=1)
            q_out_vtk = float(
                np.sum(inlet_flux_vtk * cp * (inlet_t - t_inlet))
                + np.sum(outlet_flux_vtk * cp * (outlet_t - t_inlet))
            )

            # Prefer the solver mass flux `phi` (kg/s) for boundary enthalpy fluxes:
            # on recirculating outlets OpenFOAM's face flux carries backflow even
            # though the inletOutlet velocity boundary value is zero there.
            phi_path = case / str(vtk_time) / "fluid" / "phi"
            phi_in = read_foam_patch_scalar_values(phi_path, "inlet")
            phi_out = read_foam_patch_scalar_values(phi_path, "outlet")
            use_phi = (
                phi_in is not None
                and phi_out is not None
                and phi_in.size == inlet_t.size
                and phi_out.size == outlet_t.size
            )
            if use_phi:
                inlet_flux = phi_in
                outlet_flux = phi_out
                flux_source = "phi"
            else:
                inlet_flux = inlet_flux_vtk
                outlet_flux = outlet_flux_vtk
                flux_source = "vtk"

            q_inlet = float(np.sum(inlet_flux * cp * (inlet_t - t_inlet)))
            q_outlet = float(np.sum(outlet_flux * cp * (outlet_t - t_inlet)))
            q_out = q_outlet + q_inlet
            mdot_in = float(inlet_flux.sum())
            mdot_out = float(outlet_flux.sum())
            mass_balance_rel = abs(mdot_in + mdot_out) / max(abs(mdot_in), 1e-30)
            outlet_heat_capacity_flux = float(np.sum(outlet_flux * cp))
            bulk_outlet_t = (
                float(np.sum(outlet_flux * cp * outlet_t) / outlet_heat_capacity_flux)
                if abs(outlet_heat_capacity_flux) > 1e-30
                else float("nan")
            )
            # Inlet temperature is validated on the INFLOW faces only: the
            # synthetic backend uses inletOutlet semantics (T_imposed on inflow,
            # cell value on locally reversed faces). The area-mean signed speed
            # over ALL faces (flux / area) is what the velocity projection
            # normalises, so the speed check uses that.
            signed_flux = -(inlet_u[:, :3] * inlet_vec).sum(axis=1)  # u.n * A
            inflow = signed_flux > 0.0
            area_in = inlet_area[inflow]
            if float(area_in.sum()) > 0.0:
                inlet_temp_mean = float(np.sum(inlet_t[inflow] * area_in) / float(area_in.sum()))
                inlet_speed_mean = float(np.sum(signed_flux[inflow]) / float(area_in.sum()))
            else:
                inlet_temp_mean = float("nan")
                inlet_speed_mean = float("nan")
            inlet_speed_mean_all = float(np.sum(signed_flux) / max(float(inlet_area.sum()), 1e-30))

            # Heated-base area from VTK (cross-check against the geometry value)
            try:
                hb = read_vtp(solid_dir / "boundary" / "heatedBase.vtp")
                _, _, hb_area = polygon_geometry(hb["points"], hb["connectivity"], hb["offsets"])
                heated_base_area_vtk = float(hb_area.sum())
            except (OSError, ValueError, ET.ParseError):
                heated_base_area_vtk = float("nan")

            geometry_area = float(cfg.geometry.domain_length_mm) * 1e-3 * float(cfg.geometry.depth_mm) * 1e-3
            q_flux = float(row["heat_flux_w_m2"])
            q_in = q_flux * geometry_area
            energy_error = abs(q_out - q_in) / max(abs(q_in), 1e-12)

            inlet_ok = (
                abs(inlet_temp_mean - t_inlet) <= 0.5
                and abs(abs(inlet_speed_mean_all) - u_inlet) <= max(0.02 * u_inlet, 1e-6)
            )
            outlet_ok = mdot_out > 0.0 and np.isfinite(bulk_outlet_t)
            mass_ok = mass_balance_rel <= 1.0e-2
            area_ok = not math.isfinite(heated_base_area_vtk) or abs(heated_base_area_vtk - geometry_area) <= 0.02 * geometry_area
            boundary_ok = bool(inlet_ok and outlet_ok and mass_ok and area_ok)
            if not boundary_ok:
                boundary_detail = (
                    f"inlet_ok={inlet_ok} (T={inlet_temp_mean:.3f}, U={abs(inlet_speed_mean_all):.4f}), "
                    f"outlet_ok={outlet_ok} (mdot={mdot_out:.3e}), mass_balance={mass_balance_rel:.2e}, "
                    f"heated_area_ok={area_ok}"
                )
            result["boundary_conditions"] = {
                "inlet_temp_mean_k": inlet_temp_mean,
                "inlet_temp_target_k": t_inlet,
                "inlet_speed_mean_mps": abs(inlet_speed_mean_all),
                "inlet_speed_target_mps": u_inlet,
                "outlet_mdot_kg_s": mdot_out,
                "inlet_mdot_kg_s": mdot_in,
                "mass_balance_rel": mass_balance_rel,
                "bulk_outlet_temp_k": bulk_outlet_t,
                "heated_base_area_m2_geometry": geometry_area,
                "heated_base_area_m2_vtk": heated_base_area_vtk,
                "ok": boundary_ok,
            }

        if not vtk_ok:
            q_in = float(row["heat_flux_w_m2"]) * float(cfg.geometry.domain_length_mm) * 1e-3 * float(cfg.geometry.depth_mm) * 1e-3

        t_max = max(t_fluid_max, t_solid_max)
        if not math.isfinite(t_max):
            t_max = float(summary.log_t_max_k)

        metrics = {
            "solver_completed": summary.completed,
            "fatal_error": summary.fatal_error,
            "iterations": summary.iterations,
            "max_final_residual": summary.max_final_residual,
            "max_continuity_error": summary.final_continuity_error,
            "energy_balance_error": energy_error,
            "min_fluid_velocity_magnitude": mean_speed,
            "t_max_k": t_max,
            "boundary_conditions_ok": boundary_ok,
            "boundary_detail": boundary_detail,
            "vtk_ok": vtk_ok,
            "vtk_detail": vtk_detail,
        }
        checks, reasons = evaluate_checks(cfg, metrics)

        details = [
            _failure_detail(name, metrics, cfg)
            for name in reasons
            if name != "vtk" or vtk_detail
        ]
        # ensure vtk reason is represented even if detail is empty
        if "vtk" in reasons and vtk_detail and not any(d.startswith("VTK output") for d in details):
            details.append(f"VTK output: {vtk_detail}")

        result.update(
            {
                "vtk_ok": vtk_ok,
                "vtk_detail": vtk_detail,
                "temperature": {
                    "max_k": t_max,
                    "limit_k": float(cfg.qa.max_temperature_k),
                    "fluid_min_k": t_fluid_min,
                    "fluid_max_k": t_fluid_max,
                    "solid_min_k": t_solid_min,
                    "solid_max_k": t_solid_max,
                },
                "energy": {
                    "q_in_w": q_in,
                    "q_out_w": q_out,
                    "rel_error": energy_error,
                    "rtol": float(cfg.qa.energy_balance_rtol),
                    "q_inlet_rel_w": q_inlet if vtk_ok else float("nan"),
                    "q_outlet_w": q_outlet if vtk_ok else float("nan"),
                    "q_out_vtk_w": q_out_vtk,
                    "flux_source": flux_source,
                },
                "velocity": {
                    "mean_speed_mps": mean_speed,
                    "max_speed_mps": max_speed,
                    "min_required_mps": float(cfg.qa.min_fluid_velocity_magnitude),
                },
                "t_max_k": t_max,
                "energy_balance_error": energy_error,
                "max_continuity_error": summary.final_continuity_error,
                "max_final_residual": summary.max_final_residual,
                "min_fluid_velocity_magnitude": mean_speed,
                "checks": checks,
                "reasons": list(reasons),
                "ok": not reasons,
                "failure_reason": "; ".join(details)[:300],
            }
        )
    except Exception as exc:  # noqa: BLE001 - QA must never crash the batch
        result["ok"] = False
        result["failure_reason"] = f"QA error {type(exc).__name__}: {exc}"[:300]
    return result
