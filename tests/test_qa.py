"""Unit tests for Phase 3 CFD solver-log and VTK QA logic."""

from __future__ import annotations

import pytest

from heatnet.config import load_config
from heatnet.qa import evaluate_case_qa, evaluate_checks, parse_solver_log


LOG = """
Build  : some-build OPENFOAM=2512 version=2512
Time = 1
Solving for fluid region fluid
DILUPBiCGStab:  Solving for Ux, Initial residual = 1e-3, Final residual = 8e-5, No Iterations 1
DILUPBiCGStab:  Solving for Uy, Initial residual = 1e-3, Final residual = 8e-5, No Iterations 1
DILUPBiCGStab:  Solving for h, Initial residual = 2e-3, Final residual = 7e-5, No Iterations 1
GAMG:  Solving for p_rgh, Initial residual = 1e-3, Final residual = 6e-5, No Iterations 2
Min/max T:298 350
time step continuity errors : sum local = 2e-5, global = 1e-5, cumulative = 1e-4
Solving for solid region solid
DICPCG:  Solving for h, Initial residual = 4e-3, Final residual = 2e-4, No Iterations 2
Min/max T:300 352
Time = 200
Solving for fluid region fluid
DILUPBiCGStab:  Solving for Ux, Initial residual = 5e-5, Final residual = 3e-6, No Iterations 1
DILUPBiCGStab:  Solving for Uy, Initial residual = 6e-5, Final residual = 3e-6, No Iterations 1
DILUPBiCGStab:  Solving for h, Initial residual = 8e-5, Final residual = 4e-6, No Iterations 1
GAMG:  Solving for p_rgh, Initial residual = 9e-5, Final residual = 2e-6, No Iterations 2
Min/max T:298 400
time step continuity errors : sum local = 2e-6, global = 1e-6, cumulative = 2e-5
Solving for solid region solid
DICPCG:  Solving for h, Initial residual = 4e-5, Final residual = 2e-6, No Iterations 2
Min/max T:300 402
End
"""


def test_parse_solver_log_final_iteration():
    parsed = parse_solver_log(LOG)
    assert parsed.iterations == 200
    assert parsed.completed is True
    assert parsed.solver_version == "2512"
    assert parsed.max_final_residual == pytest.approx(9e-5)
    assert parsed.final_continuity_error == pytest.approx(2e-6)
    assert parsed.final_initial_residuals["fluid.Ux"] == pytest.approx(5e-5)
    assert parsed.final_initial_residuals["solid.h"] == pytest.approx(4e-5)
    assert parsed.final_min_max_t["fluid"] == (298.0, 400.0)
    assert parsed.log_t_max_k == pytest.approx(402.0)


def _metrics(**overrides):
    base = {
        "solver_completed": True,
        "fatal_error": "",
        "iterations": 200,
        "max_final_residual": 9e-5,
        "max_continuity_error": 2e-6,
        "energy_balance_error": 1e-3,
        "min_fluid_velocity_magnitude": 0.45,
        "t_max_k": 402.0,
        "boundary_conditions_ok": True,
        "vtk_ok": True,
    }
    base.update(overrides)
    return base


def test_evaluate_checks_pass():
    cfg = load_config()
    checks, reasons = evaluate_checks(cfg, _metrics())
    assert all(checks.values()), checks
    assert reasons == ()


def test_evaluate_checks_energy_temperature_and_residual_fail():
    cfg = load_config()
    checks, reasons = evaluate_checks(
        cfg,
        _metrics(energy_balance_error=0.1, t_max_k=650.0, max_final_residual=5e-3),
    )
    assert not checks["energy_balance"]
    assert not checks["max_temperature"]
    assert not checks["residual"]
    assert set(reasons) == {"energy_balance", "max_temperature", "residual"}


def test_evaluate_case_qa_missing_artifacts_is_quarantined(tmp_path):
    cfg = load_config()
    row = {name: spec.min for name, spec in cfg.dataset.parameters.items()}
    row["case_id"] = "hn-test"
    result = evaluate_case_qa(tmp_path / "missing", cfg, row)
    assert result["ok"] is False
    assert result["failure_reason"]


def test_parse_solver_log_excludes_turbulence_residuals_from_max():
    """RAS turbulence variables must not drive the QA residual bar.

    The bar mirrors residualControl (U/p_rgh/h); k/omega residuals are
    normalised differently in OpenFOAM and stay in the per-variable dict.
    """
    log = LOG.replace(
        "GAMG:  Solving for p_rgh, Initial residual = 9e-5, Final residual = 2e-6, No Iterations 2",
        "GAMG:  Solving for p_rgh, Initial residual = 9e-5, Final residual = 2e-6, No Iterations 2\n"
        "DILUPBiCGStab:  Solving for omega, Initial residual = 5e-3, Final residual = 4e-5, No Iterations 3\n"
        "DILUPBiCGStab:  Solving for k, Initial residual = 2e-3, Final residual = 9e-6, No Iterations 2",
    )
    parsed = parse_solver_log(log)
    assert parsed.final_initial_residuals["fluid.omega"] == pytest.approx(5e-3)
    assert parsed.max_final_residual == pytest.approx(9e-5)
