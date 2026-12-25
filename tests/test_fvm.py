"""Unit + integration tests for the synthetic FV CHT backend (cfd.backend=synthetic).

Builds one small mesh, then verifies the full chain the Gate-3 QA depends on:
mesh loading, divergence-free projection, temperature solve, OpenFOAM-style log
and VTK artifacts consumed by heatnet.qa.evaluate_case_qa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from heatnet.config import load_config
from heatnet.fvm import (
    FVMError,
    assemble_temperature_system,
    build_face_velocity,
    load_mesh,
    project_velocity,
    run_synthetic_case,
    validate_mesh_structure,
    velocity_divergence,
)
from heatnet.geometry import build_geometry, make_geometry_from_row
from heatnet.meshing import BOUNDARY_PATCHES, generate_mesh
from heatnet.qa import evaluate_case_qa, parse_solver_log
from heatnet.sampling import REFERENCE_FAMILY

PARAMS: dict[str, float] = {
    "fin_height_mm": 15.0,
    "fin_thickness_mm": 2.5,
    "fin_spacing_mm": 5.0,
    "n_fins": 5,
    "inlet_velocity_mps": 2.0,
    "heat_flux_w_m2": 5000.0,
    "inlet_temp_k": 300.0,
}

ROW: dict[str, str] = {k: str(v) for k, v in PARAMS.items()}
ROW.update({"case_id": "hn-test-0001", "geometry_family": REFERENCE_FAMILY})


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def msh_path(tmp_path_factory, cfg) -> Path:
    """One small mesh for the whole module (coarse sizes keep tests fast)."""
    out = tmp_path_factory.mktemp("fvm_mesh") / "heatnet.msh"
    geometry = build_geometry(PARAMS, cfg, family=REFERENCE_FAMILY)
    generate_mesh(
        geometry,
        cfg.meshing,
        out,
        element_size_mm=5.0,
        interface_refinement_mm=2.5,
    )
    return out


@pytest.fixture(scope="module")
def mesh(msh_path):
    return load_mesh(msh_path)


def test_load_mesh_builds_complete_topology(mesh):
    assert mesh.n_cells > 100
    counts = mesh.region_counts()
    assert counts["fluid"] > 0 and counts["solid"] > 0
    assert set(mesh.patch_faces) == set(BOUNDARY_PATCHES)
    assert int(mesh.face_is_interface.sum()) > 0  # coupled solid/fluid interface
    assert np.all(mesh.cell_volume > 0)
    assert np.all(mesh.face_area > 0)
    # unit normals
    norms = np.linalg.norm(mesh.face_normal, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-9)
    # interface faces always separate the two regions
    for f in np.flatnonzero(mesh.face_is_interface):
        c0, c1 = mesh.face_cells[f]
        assert mesh.cell_is_solid[c0] != mesh.cell_is_solid[c1]


def test_validate_mesh_structure_passes(msh_path, cfg):
    result = validate_mesh_structure(msh_path, cfg)
    assert result.ok, result.error
    assert result.regions["fluid"].cells > 0
    assert result.regions["solid"].cells > 0
    assert result.to_dict()["regions"]["fluid"]["ok"]


def test_validate_mesh_structure_rejects_missing_file(tmp_path, cfg):
    result = validate_mesh_structure(tmp_path / "nope.msh", cfg)
    assert not result.ok
    assert "not found" in result.error


def test_velocity_is_divergence_free_and_respects_walls(mesh, cfg):
    u_raw = build_face_velocity(mesh, ROW, cfg)
    assert np.isfinite(u_raw).all()
    # prescribed field: zero on every solid-touching face (no penetration)
    solid_touch = mesh.touches_solid()
    assert np.allclose(u_raw[solid_touch], 0.0)

    u = project_velocity(mesh, u_raw, ROW, cfg)
    sum_local, global_flux = velocity_divergence(mesh, u)
    # projected field: discrete continuity to solver precision
    assert sum_local < 1e-9, f"sum |div| = {sum_local:.3e}"
    assert global_flux < 1e-10

    # wall constraint preserved by the projection
    assert np.allclose(u[solid_touch], 0.0, atol=1e-12)

    # area-mean inlet speed equals the sampled target
    inlet = mesh.patch_faces["inlet"]
    n_in = mesh.face_normal[inlet]
    u_dot_n = np.einsum("ij,ij->i", u[inlet], n_in)
    mean_speed = float(np.sum(-u_dot_n * mesh.face_area[inlet]) / mesh.face_area[inlet].sum())
    assert mean_speed == pytest.approx(PARAMS["inlet_velocity_mps"], rel=1e-9)


def test_assembly_shapes_and_sources(mesh, cfg):
    u = project_velocity(mesh, build_face_velocity(mesh, ROW, cfg), ROW, cfg)
    a_mat, b = assemble_temperature_system(mesh, u, ROW, cfg)
    n = mesh.n_cells
    assert a_mat.shape == (n, n)
    assert b.shape == (n,)
    # With velocity present, b also holds inlet advective inflow terms; isolate
    # the heated-base source by assembling with u = 0 (no advection at all).
    a0, b0 = assemble_temperature_system(mesh, np.zeros_like(u), ROW, cfg)
    assert a0.shape == (n, n)
    q_total = b0.sum()
    geometry = make_geometry_from_row(ROW, cfg)
    expected = PARAMS["heat_flux_w_m2"] * geometry.domain_length * geometry.depth * 1e-6
    assert q_total == pytest.approx(expected, rel=1e-9)
    assert b.sum() > q_total  # inflow terms add on top with the real velocity


def test_run_synthetic_case_end_to_end(tmp_path, cfg):
    case_dir = tmp_path / "hn-test-0001"
    msh = case_dir / "mesh" / "heatnet.msh"
    msh.parent.mkdir(parents=True)
    geometry = build_geometry(PARAMS, cfg, family=REFERENCE_FAMILY)
    generate_mesh(geometry, cfg.meshing, msh, element_size_mm=5.0, interface_refinement_mm=2.5)

    metrics = run_synthetic_case(case_dir, cfg, ROW)
    assert metrics["backend"] == "synthetic"
    assert metrics["iterations"] >= cfg.cfd.min_iterations
    assert np.isfinite(metrics["t_max_k"])
    assert metrics["t_max_k"] > PARAMS["inlet_temp_k"]

    # --- log contract (parsed by heatnet.qa.parse_solver_log) ---
    log_text = (case_dir / f"log.{cfg.cfd.solver}").read_text(encoding="utf-8")
    summary = parse_solver_log(log_text)
    assert summary.completed, summary.fatal_error
    assert summary.iterations >= cfg.cfd.min_iterations
    assert summary.max_final_residual <= cfg.qa.max_final_residual
    assert summary.final_continuity_error <= cfg.qa.max_continuity_error
    assert "synthetic" in summary.solver_version
    assert "NOT OpenFOAM" in log_text

    # --- VTK contract ---
    qa = evaluate_case_qa(case_dir, cfg, ROW)
    assert qa["vtk_ok"], qa.get("vtk_detail")
    assert qa["ok"], f"QA failed: {qa['reasons']} / {qa['failure_reason']}"

    # physics QA numbers
    assert qa["energy"]["rel_error"] <= cfg.qa.energy_balance_rtol
    assert qa["boundary_conditions"]["ok"]
    assert qa["t_max_k"] <= cfg.qa.max_temperature_k


def test_run_synthetic_case_requires_mesh(tmp_path, cfg):
    with pytest.raises(FVMError, match="missing mesh file"):
        run_synthetic_case(tmp_path, cfg, ROW)


def test_infeasible_row_quarantines(tmp_path, cfg):
    bad = dict(ROW)
    bad["n_fins"] = "10"
    bad["fin_spacing_mm"] = "10.0"
    bad["fin_thickness_mm"] = "4.0"  # footprint 130mm + clearances > usable
    with pytest.raises(Exception):  # GeometryError from the feasibility filter
        run_synthetic_case(tmp_path, cfg, bad)
