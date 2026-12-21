"""Tests for seeded LHS sampling, feasibility filtering and manifest registry (Phase 2)."""

from __future__ import annotations

import csv

import pytest

from heatnet.config import REQUIRED_PARAMETERS, load_config
from heatnet.geometry import build_geometry, is_feasible
from heatnet.manifest import MANIFEST_COLUMNS, parse_flag, read_manifest, update_manifest, write_manifest
from heatnet.sampling import (
    REFERENCE_FAMILY,
    SELECTION_MAIN,
    SELECTION_TEST_HIGH_FLUX,
    SELECTION_TEST_UNSEEN,
    manifest_rows,
    planned_group_counts,
    sample_cases,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def cases(cfg):
    return sample_cases(cfg)


def test_planned_counts_for_250(cfg):
    planned = planned_group_counts(cfg, 250)
    assert planned["total"] == 250
    assert planned["main"] == 200
    assert planned["pilot_corner"] == 10
    assert planned["main_lhs"] == 190
    assert planned["test_unseen_family"] == 25
    assert planned["test_high_heat_flux"] == 25


def test_planned_counts_for_fallback_120(cfg):
    planned = planned_group_counts(cfg, 120)
    assert planned == {
        "total": 120,
        "main": 96,
        "pilot_corner": 10,
        "main_lhs": 86,
        "test_unseen_family": 12,
        "test_high_heat_flux": 12,
    }


def test_sample_size_and_case_ids(cases):
    assert len(cases) == 250
    assert len({c.case_id for c in cases}) == 250
    assert cases[0].case_id == "hn-0001"
    assert cases[-1].case_id == "hn-0250"


def test_sampling_is_deterministic(cfg, cases):
    again = sample_cases(cfg)
    assert again == cases


def test_different_seed_changes_samples(cfg, cases):
    other_cfg = cfg.model_copy(update={"seed": cfg.seed + 1})
    other = sample_cases(other_cfg)
    assert other != cases


def test_selection_group_counts(cases):
    groups = [c.selection_group for c in cases]
    assert groups.count(SELECTION_MAIN) == 200
    assert groups.count(SELECTION_TEST_UNSEEN) == 25
    assert groups.count(SELECTION_TEST_HIGH_FLUX) == 25


def test_test_unseen_group_uses_only_unseen_families(cfg, cases):
    unseen = set(cfg.splits.unseen_geometry_families)
    test_unseen = [c for c in cases if c.selection_group == SELECTION_TEST_UNSEEN]
    assert {c.family for c in test_unseen} == unseen
    for c in test_unseen:
        assert c.family in unseen
        assert not c.is_pilot


def test_main_and_high_flux_groups_use_reference_family(cases):
    for c in cases:
        if c.selection_group in (SELECTION_MAIN, SELECTION_TEST_HIGH_FLUX):
            assert c.family == REFERENCE_FAMILY


def test_high_heat_flux_group_lies_in_reserved_band(cfg, cases):
    spec = cfg.dataset.parameters["heat_flux_w_m2"]
    lower = spec.min + cfg.splits.high_heat_flux_lower_fraction * (spec.max - spec.min)
    high = [c for c in cases if c.selection_group == SELECTION_TEST_HIGH_FLUX]
    assert high and len(high) == 25
    for c in high:
        assert lower - 1e-3 <= c.parameters["heat_flux_w_m2"] <= spec.max + 1e-9
    main_flux = [c.parameters["heat_flux_w_m2"] for c in cases if c.selection_group == SELECTION_MAIN]
    assert min(main_flux) < lower  # the main pool is not restricted to the high band


def test_pilot_corner_cases_cover_extremes(cfg, cases):
    pilots = [c for c in cases if c.is_pilot]
    assert len(pilots) == cfg.sampling.pilot_corner_cases == 10
    assert all(c.selection_group == SELECTION_MAIN for c in pilots)
    assert cases[:10] == pilots  # pilots lead the manifest so --pilot picks them first
    for c in pilots:
        for name, spec in cfg.dataset.parameters.items():
            assert c.parameters[name] in (spec.min, spec.max), (c.case_id, name, c.parameters[name])
    all_min = {name: spec.min for name, spec in cfg.dataset.parameters.items()}
    all_max = {name: spec.max for name, spec in cfg.dataset.parameters.items()}
    assert pilots[0].parameters == all_min
    assert pilots[1].parameters == all_max
    assert len({tuple(c.parameters.items()) for c in pilots}) == 10


def test_all_sampled_cases_are_feasible(cfg, cases):
    for c in cases:
        g = build_geometry(c.parameters, cfg, family=c.family)
        assert g.family == c.family
        for name, spec in cfg.dataset.parameters.items():
            value = c.parameters[name]
            assert spec.min <= value <= spec.max
            if spec.integer:
                assert float(value).is_integer()


def test_fallback_120(cfg):
    small = sample_cases(cfg, n_cases=120)
    assert len(small) == 120
    groups = [c.selection_group for c in small]
    assert groups.count(SELECTION_TEST_UNSEEN) == 12
    assert groups.count(SELECTION_TEST_HIGH_FLUX) == 12
    assert groups.count(SELECTION_MAIN) == 96
    assert sum(1 for c in small if c.is_pilot) == 10


def test_feasibility_filter_replaces_infeasible_draws(cfg, monkeypatch):
    import heatnet.sampling as sampling_mod
    from heatnet.geometry import GeometryError

    real = sampling_mod.build_geometry
    state = {"rejected": 0}

    def flaky(params, cfg_, family="uniform_fins"):
        g = real(params, cfg_, family)  # real geometry must be valid for the params/family
        if family == "asymmetric_spacing" and state["rejected"] < 5:
            state["rejected"] += 1
            raise GeometryError("forced infeasibility for test")
        return g

    monkeypatch.setattr(sampling_mod, "build_geometry", flaky)
    cases = sample_cases(cfg)
    assert state["rejected"] == 5  # rejected draws were replaced, not dropped
    assert len(cases) == 250
    for c in cases:
        assert is_feasible(c.parameters, cfg, family=c.family), c.case_id


def test_infeasible_pilot_corner_raises(cfg):
    tight = cfg.model_copy(
        update={"geometry": cfg.geometry.model_copy(update={"fin_array_max_length_mm": 55.0})}
    )
    with pytest.raises(Exception, match="footprint"):
        sample_cases(tight)


# --------------------------------------------------------------------------
# Manifest registry
# --------------------------------------------------------------------------
def test_manifest_roundtrip_and_update(cfg, cases, tmp_path):
    path = tmp_path / "manifest.csv"
    rows = manifest_rows(cases[:12], cfg)
    write_manifest(rows, path)

    with path.open("r", encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    assert tuple(header) == MANIFEST_COLUMNS
    assert REQUIRED_PARAMETERS[0] in header

    loaded = read_manifest(path)
    assert len(loaded) == 12
    assert loaded[0]["case_id"] == "hn-0001"
    assert loaded[0]["status"] == "sampled"
    assert loaded[0]["qa_status"] == "pending"
    assert parse_flag(loaded[0]["is_pilot"]) is True
    assert parse_flag(loaded[11]["is_pilot"]) is False
    assert loaded[0]["n_fins"] == "3"
    assert loaded[0]["config_hash"] == cfg.config_hash()

    updated = update_manifest(path, {"hn-0001": {"status": "meshed", "mesh_cells": 16051, "failure_reason": ""}})
    assert updated[0]["status"] == "meshed"
    assert updated[0]["mesh_cells"] == "16051"
    assert read_manifest(path)[0]["mesh_cells"] == "16051"


def test_manifest_update_unknown_case_fails(tmp_path, cfg, cases):
    path = tmp_path / "manifest.csv"
    write_manifest(manifest_rows(cases[:2], cfg), path)
    with pytest.raises(KeyError):
        update_manifest(path, {"hn-9999": {"status": "failed"}})


def test_manifest_missing_columns_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("case_id,status\nhn-0001,sampled\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        read_manifest(path)


def test_manifest_failed_row_keeps_failure_reason(cfg, cases, tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest(manifest_rows(cases[:1], cfg), path)
    update_manifest(path, {"hn-0001": {"status": "failed", "failure_reason": "checkMesh: bad face"}})
    row = read_manifest(path)[0]
    assert row["status"] == "failed"
    assert row["failure_reason"] == "checkMesh: bad face"
