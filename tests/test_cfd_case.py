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
    assert "h               0.5;" in solid_solver
    fluid_schemes = (case / "system" / "fluid" / "fvSchemes").read_text()
    assert "div(phi,h)      bounded Gauss upwind;" in fluid_schemes
    top_solution = (case / "system" / "fvSolution").read_text()
    assert "energyCoupling" in top_solution
    fluid_solution = (case / "system" / "fluid" / "fvSolution").read_text()
    assert "h               0.4;" in fluid_solution
    assert "kOmegaSST" in (case / "constant" / "fluid" / "turbulenceProperties").read_text()
    assert "laminar" in (case / "constant" / "solid" / "turbulenceProperties").read_text()
    for field in ("k", "omega", "nut", "alphat"):
        assert (case / "0" / "fluid" / field).is_file()
    assert "alphatJayatillekeWallFunction" in (case / "0" / "fluid" / "alphat").read_text()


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
