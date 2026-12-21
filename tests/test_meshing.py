"""Tests for Gmsh mesh generation and OpenFOAM checkMesh parsing (Phase 2)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from heatnet.config import load_config
from heatnet.geometry import build_geometry
from heatnet.meshing import BOUNDARY_PATCHES, MeshGenerationError, generate_mesh
from heatnet.openfoam import (
    clean_mesh_artifacts,
    parse_check_mesh,
    run_mesh_pipeline,
    write_mesh_case_files,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def mid_geometry(cfg):
    params = {}
    for name, spec in cfg.dataset.parameters.items():
        params[name] = float(round(0.5 * (spec.min + spec.max))) if spec.integer else 0.5 * (spec.min + spec.max)
    # Smaller array keeps the test mesh fast.
    params["n_fins"] = 4.0
    params["fin_height_mm"] = 12.0
    params["fin_thickness_mm"] = 2.0
    params["fin_spacing_mm"] = 5.0
    return build_geometry(params, cfg)


# --------------------------------------------------------------------------
# checkMesh parsing (pure)
# --------------------------------------------------------------------------
GOOD_LOG = """
    cells:            11244
    boundary patches: 5

    Max aspect ratio = 5.92757 OK.
    Mesh non-orthogonality Max: 35.75229 average: 6.896089
    Non-orthogonality check OK.
    Max skewness = 0.6940235 OK.

Mesh OK.

End
"""


def test_parse_check_mesh_ok():
    r = parse_check_mesh(GOOD_LOG, "fluid", returncode=0)
    assert r.ok is True
    assert r.cells == 11244
    assert r.max_non_orthogonality == pytest.approx(35.75229)
    assert r.max_skewness == pytest.approx(0.6940235)
    assert r.max_aspect_ratio == pytest.approx(5.92757)
    assert r.failed_checks == 0
    assert r.errors == ()


def test_parse_check_mesh_failed_checks():
    text = GOOD_LOG.replace("Mesh OK.", "Failed 1 mesh checks.")
    r = parse_check_mesh(text, "solid", returncode=0)
    assert r.ok is False
    assert r.failed_checks == 1
    assert any("Failed 1 mesh checks" in e for e in r.errors)


def test_parse_check_mesh_fatal_error():
    text = "--> FOAM FATAL ERROR:\n    cannot find file controlDict\n"
    r = parse_check_mesh(text, "fluid", returncode=1)
    assert r.ok is False
    assert r.cells == 0
    assert any("FOAM FATAL" in e for e in r.errors)


def test_parse_check_mesh_missing_log():
    r = parse_check_mesh("", "fluid", returncode=None)
    assert r.ok is False
    assert "log missing" in r.errors[0]


def test_parse_check_mesh_ok_but_nonzero_exit():
    r = parse_check_mesh(GOOD_LOG, "fluid", returncode=2)
    assert r.ok is False


# --------------------------------------------------------------------------
# Gmsh generation (no Docker)
# --------------------------------------------------------------------------
def test_generate_mesh_contract(cfg, mid_geometry, tmp_path):
    msh = tmp_path / "mesh" / "heatnet.msh"
    stats = generate_mesh(
        mid_geometry,
        cfg.meshing,
        msh,
        element_size_mm=8.0,
        interface_refinement_mm=3.0,
    )
    assert msh.exists() and msh.stat().st_size > 0
    assert stats.all_prisms is True
    assert stats.cells_fluid > 0 and stats.cells_solid > 0
    assert stats.cells_total == stats.cells_fluid + stats.cells_solid
    assert stats.nodes > 0

    text = msh.read_text(encoding="utf-8", errors="replace")
    assert "$PhysicalNames" in text
    for name in ("solid", "fluid", *BOUNDARY_PATCHES):
        assert f'"{name}"' in text, name


def test_generate_mesh_rejects_invalid_sizes(cfg, mid_geometry, tmp_path):
    with pytest.raises(MeshGenerationError):
        generate_mesh(
            mid_geometry,
            cfg.meshing,
            tmp_path / "bad.msh",
            element_size_mm=1.0,
            interface_refinement_mm=2.0,  # min > max
        )


def test_generate_mesh_requires_existing_parent_writes_ok(cfg, mid_geometry, tmp_path):
    msh = tmp_path / "nested" / "deeper" / "heatnet.msh"
    stats = generate_mesh(mid_geometry, cfg.meshing, msh, element_size_mm=10.0, interface_refinement_mm=4.0)
    assert stats.cells_total > 0
    assert msh.exists()


def test_clean_mesh_artifacts_removes_generated_data(tmp_path):
    case = tmp_path / "case"
    write_mesh_case_files(case)
    (case / "constant" / "polyMesh").mkdir(parents=True)
    (case / "constant" / "polyMesh" / "points").write_text("x", encoding="utf-8")
    (case / "constant" / "fluid" / "polyMesh").mkdir(parents=True)
    (case / "log.gmshToFoam").write_text("log", encoding="utf-8")
    (case / "system" / "controlDict").exists()

    clean_mesh_artifacts(case)

    assert (case / "system" / "controlDict").exists()
    assert not (case / "constant" / "polyMesh").exists()
    assert not (case / "constant" / "fluid").exists()
    assert not (case / "log.gmshToFoam").exists()


# --------------------------------------------------------------------------
# End-to-end mesh pipeline via Docker + OpenFOAM (Gate 2 integration)
# --------------------------------------------------------------------------
def _docker_image_available(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
            capture_output=True,
            timeout=30,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.integration
def test_mesh_pipeline_openfoam_checkmesh_passes(cfg, mid_geometry, tmp_path):
    if not _docker_image_available(cfg.cfd.image):
        pytest.skip(f"Docker image {cfg.cfd.image} not available")
    case = tmp_path / "hn-test"
    write_mesh_case_files(case)
    msh = case / "mesh" / "heatnet.msh"
    stats = generate_mesh(mid_geometry, cfg.meshing, msh)
    assert stats.all_prisms

    result = run_mesh_pipeline(case, cfg.cfd.image, timeout_s=300)
    assert result.ok, result.error
    assert result.commands["gmshToFoam"].ok
    assert result.commands["splitMeshRegions"].ok
    assert set(result.regions) == {"fluid", "solid"}
    for region in result.regions.values():
        assert region.ok, region.errors
        assert region.cells > 0
        assert region.failed_checks == 0

    solid_boundary = (case / "constant" / "solid" / "polyMesh" / "boundary").read_text(encoding="utf-8")
    fluid_boundary = (case / "constant" / "fluid" / "polyMesh" / "boundary").read_text(encoding="utf-8")
    assert "solid_to_fluid" in solid_boundary
    assert "fluid_to_solid" in fluid_boundary
    assert "inlet" in fluid_boundary and "outlet" in fluid_boundary
    assert "heatedBase" in solid_boundary
    assert (case / "constant" / "regionProperties").exists()
