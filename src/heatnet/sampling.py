"""Seeded Latin Hypercube sampling with feasibility filtering (Phase 2).

Design of the 250-case (or fallback 120-case) manifest:
  * the test share (20%) is reserved up-front into two test-only groups:
      - test_unseen_family : held-out geometry families never seen during training
      - test_high_heat_flux: reference family with heat flux in the top reserved band
  * the remaining 80% (train + val pool) consists of:
      - pilot corner cases (sampling.pilot_corner_cases) spanning min/max parameter corners
      - space-filling LHS configurations of the reference ``uniform_fins`` family
  * every configuration is validated against the geometric feasibility filter.

The split itself (which cases are train vs val) is produced in Phase 4; this module only assigns
each case its ``selection_group`` and ``geometry_family`` so leakage-free splitting is possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from scipy.stats import qmc

from heatnet.config import REQUIRED_PARAMETERS, ProjectConfig
from heatnet.geometry import GeometryError, build_geometry

SELECTION_MAIN = "main"
SELECTION_TEST_UNSEEN = "test_unseen_family"
SELECTION_TEST_HIGH_FLUX = "test_high_heat_flux"
SELECTION_GROUPS: tuple[str, ...] = (SELECTION_MAIN, SELECTION_TEST_UNSEEN, SELECTION_TEST_HIGH_FLUX)

REFERENCE_FAMILY = "uniform_fins"
_FEASIBILITY_ATTEMPTS = 2000


@dataclass(frozen=True)
class SampledCase:
    case_id: str
    parameters: dict[str, float]
    family: str
    selection_group: str
    is_pilot: bool


def _to_parameters(
    unit: np.ndarray, cfg: ProjectConfig, high_heat_flux_lower_fraction: float | None = None
) -> dict[str, float]:
    """Map a unit-cube vector in [0,1]^7 to parameter values within the configured bounds."""
    params: dict[str, float] = {}
    for j, name in enumerate(REQUIRED_PARAMETERS):
        spec = cfg.dataset.parameters[name]
        u = float(min(max(unit[j], 0.0), 1.0))
        if name == "heat_flux_w_m2" and high_heat_flux_lower_fraction is not None:
            q = high_heat_flux_lower_fraction
            u = q + u * (1.0 - q)
        if spec.integer:
            count = int(spec.max - spec.min + 1)
            value = int(spec.min) + min(int(np.floor(u * count)), count - 1)
            params[name] = float(value)
        else:
            value = spec.min + u * (spec.max - spec.min)
            value = round(min(max(value, spec.min), spec.max), 4)
            params[name] = float(value)
    return params


def _corner_indices(n_corner: int, dimension: int = len(REQUIRED_PARAMETERS)) -> list[int]:
    """Pick n_corner vertices of the unit hypercube, alternating low/high so extremes come first."""
    total = 2**dimension
    n_corner = max(1, min(n_corner, total))
    if n_corner == 1:
        return [0]
    base = sorted({int(round(k * (total - 1) / (n_corner - 1))) for k in range(n_corner)})
    ordered: list[int] = []
    lo, hi = 0, len(base) - 1
    while lo <= hi:
        ordered.append(base[lo])
        if lo != hi:
            ordered.append(base[hi])
        lo += 1
        hi -= 1
    return ordered[:n_corner]


def _corner_parameters(index: int, cfg: ProjectConfig) -> dict[str, float]:
    params: dict[str, float] = {}
    for j, name in enumerate(REQUIRED_PARAMETERS):
        spec = cfg.dataset.parameters[name]
        high = (index >> j) & 1
        params[name] = float(spec.max if high else spec.min)
    return params


def _sample_feasible_group(
    n: int,
    seed: int,
    cfg: ProjectConfig,
    families: list[str],
    *,
    high_heat_flux_lower_fraction: float | None = None,
) -> list[tuple[dict[str, float], str]]:
    """Draw n LHS configurations; infeasible draws are replaced by seeded random draws."""
    if n == 0:
        return []
    d = len(REQUIRED_PARAMETERS)
    unit = qmc.LatinHypercube(d=d, seed=int(seed)).random(n)
    replacement_rng = np.random.default_rng(seed ^ 0x5EED5EED)
    accepted: list[tuple[dict[str, float], str]] = []
    for i in range(n):
        family = families[i]
        last_error: Exception | None = None
        for attempt in range(_FEASIBILITY_ATTEMPTS):
            u = unit[i] if attempt == 0 else replacement_rng.random(d)
            params = _to_parameters(u, cfg, high_heat_flux_lower_fraction)
            try:
                build_geometry(params, cfg, family=family)
            except GeometryError as exc:
                last_error = exc
                continue
            accepted.append((params, family))
            break
        else:  # pragma: no cover - only for pathological configs
            raise RuntimeError(
                f"could not draw a feasible configuration for family '{family}' after "
                f"{_FEASIBILITY_ATTEMPTS} attempts: {last_error}"
            )
    return accepted


def planned_group_counts(cfg: ProjectConfig, n_cases: int | None = None) -> dict[str, int]:
    n_total = int(n_cases if n_cases is not None else cfg.dataset.n_cases)
    if n_total < 2:
        raise ValueError("n_cases must be >= 2")
    test_n = cfg.splits.counts(n_total)["test"]
    main_n = n_total - test_n
    n_unseen = int(round(test_n * (1.0 - cfg.splits.high_heat_flux_test_fraction)))
    n_unseen = min(max(n_unseen, 0), test_n)
    n_high_flux = test_n - n_unseen
    n_corner = min(cfg.sampling.pilot_corner_cases, main_n)
    n_main_lhs = main_n - n_corner
    return {
        "total": n_total,
        "main": main_n,
        "pilot_corner": n_corner,
        "main_lhs": n_main_lhs,
        "test_unseen_family": n_unseen,
        "test_high_heat_flux": n_high_flux,
    }


def sample_cases(cfg: ProjectConfig, n_cases: int | None = None) -> list[SampledCase]:
    """Deterministically generate the full case manifest contents for the configured seed."""
    counts = planned_group_counts(cfg, n_cases)
    seed_seq = np.random.SeedSequence(cfg.seed)
    seeds = [int(child.generate_state(1)[0]) for child in seed_seq.spawn(3)]
    unseen_families = list(cfg.splits.unseen_geometry_families)
    if counts["test_unseen_family"] > 0 and not unseen_families:
        raise ValueError("splits.unseen_geometry_families must not be empty when test cases reserve unseen families")

    draws: list[tuple[dict[str, float], str, str, bool]] = []

    # 1. Pilot corner cases (train/val pool; executed first in Phase 3).
    for idx in _corner_indices(counts["pilot_corner"]):
        params = _corner_parameters(idx, cfg)
        build_geometry(params, cfg, family=REFERENCE_FAMILY)  # corners must be feasible for uniform fins
        draws.append((params, REFERENCE_FAMILY, SELECTION_MAIN, True))

    # 2. Space-filling LHS for the reference family (train/val pool).
    for params, family in _sample_feasible_group(
        counts["main_lhs"], seeds[0], cfg, [REFERENCE_FAMILY] * counts["main_lhs"]
    ):
        draws.append((params, family, SELECTION_MAIN, False))

    # 3. Held-out geometry families (test-only).
    family_cycle = [unseen_families[i % len(unseen_families)] for i in range(counts["test_unseen_family"])]
    for params, family in _sample_feasible_group(counts["test_unseen_family"], seeds[1], cfg, family_cycle):
        draws.append((params, family, SELECTION_TEST_UNSEEN, False))

    # 4. Reference family in the reserved high-heat-flux band (test-only).
    q = cfg.splits.high_heat_flux_lower_fraction
    for params, family in _sample_feasible_group(
        counts["test_high_heat_flux"],
        seeds[2],
        cfg,
        [REFERENCE_FAMILY] * counts["test_high_heat_flux"],
        high_heat_flux_lower_fraction=q,
    ):
        draws.append((params, family, SELECTION_TEST_HIGH_FLUX, False))

    assert len(draws) == counts["total"], (len(draws), counts["total"])
    return [
        SampledCase(
            case_id=f"hn-{i + 1:04d}",
            parameters=params,
            family=family,
            selection_group=group,
            is_pilot=is_pilot,
        )
        for i, (params, family, group, is_pilot) in enumerate(draws)
    ]


def manifest_rows(cases: list[SampledCase], cfg: ProjectConfig) -> list[dict[str, Any]]:
    """Convert sampled cases into manifest rows (status=sampled, qa_status=pending)."""
    config_hash = cfg.config_hash()
    rows: list[dict[str, Any]] = []
    for case in cases:
        row: dict[str, Any] = {
            "case_id": case.case_id,
            **{name: case.parameters[name] for name in REQUIRED_PARAMETERS},
            "geometry_family": case.family,
            "selection_group": case.selection_group,
            "is_pilot": case.is_pilot,
            "status": "sampled",
            "qa_status": "pending",
            "failure_reason": "",
            "cfd_runtime_s": "",
            "t_max_k": "",
            "mesh_cells": "",
            "mesh_file": "",
            "config_hash": config_hash,
        }
        rows.append(row)
    return rows
