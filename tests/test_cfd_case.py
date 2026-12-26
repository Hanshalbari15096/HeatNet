"""Unit tests for Phase 3 CHT setup and QA parsing."""

from __future__ import annotations

from heatnet.cfd_case import write_case_setup
from heatnet.config import load_config


def test_cfd_case_writes_region_properties(tmp_path):
    cfg = load_config()
    case = tmp_path / "case"
    for region in ("fluid", "solid"):
        (case / "constant" / region / "polyMesh").mkdir(parents=True)
    params = {name: spec.min for name, spec in cfg.dataset.parameters.items()}
    params["n_fins"] = 3.0
    write_case_setup(case, cfg, params)
    rp = (case / "constant" / "regionProperties").read_text()
    assert "fluid   (fluid)" in rp
    assert "solid   (solid)" in rp
    solid_solver = (case / "system" / "solid" / "fvSolution").read_text()
    assert "h               0.99;" in solid_solver
    fluid_schemes = (case / "system" / "fluid" / "fvSchemes").read_text()
    assert "div(phi,h)      bounded Gauss upwind;" in fluid_schemes
    assert "wallDist" in fluid_schemes and "meshWave" in fluid_schemes
    top_solution = (case / "system" / "fvSolution").read_text()
    assert "energyCoupling" in top_solution
    fluid_solution = (case / "system" / "fluid" / "fvSolution").read_text()
    assert "h               0.95;" in fluid_solution
    assert "kOmegaSST" in (case / "constant" / "fluid" / "turbulenceProperties").read_text()
    assert "laminar" in (case / "constant" / "solid" / "turbulenceProperties").read_text()
    for field in ("k", "omega", "nut", "alphat"):
        assert (case / "0" / "fluid" / field).is_file()
    alphat_text = (case / "0" / "fluid" / "alphat").read_text()
    assert "compressible::alphatJayatillekeWallFunction" in alphat_text
    assert "dimensions      [1 -1 -1 0 0 0 0];" in alphat_text


def test_cfd_case_has_si_interface_and_flux(tmp_path):
    cfg = load_config()
    case = tmp_path / "case"
    write_case_setup(
        case,
        cfg,
        {
            "fin_height_mm": 10.0,
            "fin_thickness_mm": 2.0,
            "fin_spacing_mm": 5.0,
            "n_fins": 4,
            "inlet_velocity_mps": 1.0,
            "heat_flux_w_m2": 1000.0,
            "inlet_temp_k": 298.0,
        },
    )
    fluid_t = (case / "0" / "fluid" / "T").read_text()
    solid_t = (case / "0" / "solid" / "T").read_text()
    assert "compressible::turbulentTemperatureCoupledBaffleMixed" in fluid_t
    assert "outlet\n    {\n        type            zeroGradient;\n    }" in fluid_t
    assert "q               uniform 1000" in solid_t


def test_ensure_fluid_wall_patch_types_rewrites_boundary(tmp_path):
    """Wall-function patches must be type wall in polyMesh/boundary.

    Regression: gmshToFoam emits type patch everywhere; v2312 wall-function
    patch fields abort in checkType() unless the patch type is wall.
    """
    from heatnet.cfd_case import ensure_fluid_wall_patch_types

    boundary = tmp_path / "constant" / "fluid" / "polyMesh" / "boundary"
    boundary.parent.mkdir(parents=True)
    boundary.write_text(
        "5\n(\n"
        "    frontAndBack\n    {\n        type empty;\n        faces (0);\n    }\n"
        "    inlet\n    {\n        type patch;\n        faces (1);\n    }\n"
        "    top\n    {\n        type patch;\n        faces (2);\n    }\n"
        "    fluid_to_solid\n    {\n        type mappedWall;\n        sampleRegion solid;\n        samplePatch solid_to_fluid;\n        faces (3);\n    }\n"
        "    outlet\n    {\n        type patch;\n        faces (4);\n    }\n"
        ")\n"
    )
    changed = ensure_fluid_wall_patch_types(tmp_path)
    assert changed == ["top"]
    text = boundary.read_text()
    assert text.count("type wall;") == 1  # only top flips; fluid_to_solid stays mappedWall
    assert "type empty;" in text
    assert text.count("type patch;") == 2  # inlet/outlet untouched
    assert "sampleRegion solid;" in text  # mappedWall extras preserved (inert)
    assert "type mappedWall;" in text  # coupled patch keeps mapped type
    # idempotent
    ensure_fluid_wall_patch_types(tmp_path)
    assert boundary.read_text().count("type wall;") == 1


def test_ensure_fluid_wall_patch_types_missing_patch_raises(tmp_path):
    from heatnet.cfd_case import ensure_fluid_wall_patch_types

    boundary = tmp_path / "constant" / "fluid" / "polyMesh" / "boundary"
    boundary.parent.mkdir(parents=True)
    boundary.write_text("1\n(\n    inlet\n    {\n        type patch;\n    }\n)\n")
    try:
        ensure_fluid_wall_patch_types(tmp_path)
    except RuntimeError as exc:
        assert "top" in str(exc)
    else:
        raise AssertionError("missing wall patch must raise")


def test_ensure_fluid_wall_patch_types_repairs_wall_coupled_patch(tmp_path):
    """A coupled patch previously flipped to plain wall must be restored.

    Regression: an earlier helper version flipped fluid_to_solid to wall,
    breaking the mapped coupling BC; blocks still carrying sampleRegion
    are restored to mappedWall on rerun.
    """
    from heatnet.cfd_case import ensure_fluid_wall_patch_types

    boundary = tmp_path / "constant" / "fluid" / "polyMesh" / "boundary"
    boundary.parent.mkdir(parents=True)
    boundary.write_text(
        "3\n(\n"
        "    top\n    {\n        type patch;\n        faces (1);\n    }\n"
        "    fluid_to_solid\n    {\n        type wall;\n"
        "        sampleRegion solid;\n        samplePatch solid_to_fluid;\n"
        "        faces (2);\n    }\n"
        "    inlet\n    {\n        type patch;\n        faces (3);\n    }\n"
        ")\n"
    )
    ensure_fluid_wall_patch_types(tmp_path)
    text = boundary.read_text()
    assert "type mappedWall;" in text
    assert text.count("type wall;") == 1  # top only
