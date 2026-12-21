"""Unit tests for parametric fin-array geometry and the feasibility filter (Phase 2)."""

from __future__ import annotations

import pytest

from heatnet.config import GEOMETRY_FAMILIES, UNSEEN_GEOMETRY_FAMILIES, load_config
from heatnet.geometry import (
    ASYMMETRIC_SPACING_RATIO,
    MIXED_WIDTH_FACTORS,
    GeometryError,
    build_geometry,
    is_feasible,
    make_geometry_from_row,
    validate_parameters,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def mid_params(cfg, **overrides):
    params = {}
    for name, spec in cfg.dataset.parameters.items():
        params[name] = float(round(0.5 * (spec.min + spec.max))) if spec.integer else 0.5 * (spec.min + spec.max)
    params.update(overrides)
    return params


def test_uniform_geometry_layout_and_area(cfg):
    p = mid_params(cfg, fin_height_mm=20.0, fin_thickness_mm=3.0, fin_spacing_mm=5.0, n_fins=5)
    g = build_geometry(p, cfg)
    assert g.family == "uniform_fins"
    assert g.n_fins == 5
    footprint = 5 * 3.0 + 4 * 5.0
    assert g.footprint == pytest.approx(footprint)
    # Centered in the domain
    first_x0 = g.fins[0].x0
    last_x1 = g.fins[-1].x1
    assert first_x0 == pytest.approx((cfg.geometry.domain_length_mm - footprint) / 2)
    assert (cfg.geometry.domain_length_mm - last_x1) == pytest.approx(first_x0)
    # Equal gaps, equal heights, base anchored at y=0
    assert g.channel_gaps == pytest.approx((5.0,) * 4)
    assert g.fin_heights == pytest.approx((20.0,) * 5)
    assert g.fin_rects[0] == pytest.approx((first_x0, cfg.geometry.base_plate_thickness_mm, first_x0 + 3.0, 24.0))
    assert g.solid_area == pytest.approx(cfg.geometry.domain_length_mm * 4.0 + 5 * 3.0 * 20.0)
    assert g.flow_clearance == pytest.approx(cfg.geometry.domain_height_mm - 24.0)
    assert g.max_fin_top == pytest.approx(24.0)


def test_geometry_to_dict_roundtrip_fields(cfg):
    g = build_geometry(mid_params(cfg, n_fins=4), cfg)
    d = g.to_dict()
    assert d["n_fins"] == 4
    assert len(d["fins"]) == 4
    assert d["family"] == "uniform_fins"


def test_out_of_bounds_parameter_is_rejected(cfg):
    p = mid_params(cfg, fin_height_mm=31.0)
    with pytest.raises(GeometryError, match="fin_height_mm"):
        build_geometry(p, cfg)
    with pytest.raises(GeometryError, match="heat_flux_w_m2"):
        build_geometry(mid_params(cfg, heat_flux_w_m2=999.0), cfg)


def test_non_integer_fin_count_is_rejected(cfg):
    with pytest.raises(GeometryError, match="integer"):
        build_geometry(mid_params(cfg, n_fins=4.5), cfg)


def test_missing_and_unknown_parameters_are_rejected(cfg):
    p = mid_params(cfg)
    p.pop("inlet_temp_k")
    with pytest.raises(GeometryError, match="missing"):
        build_geometry(p, cfg)
    with pytest.raises(GeometryError, match="unknown"):
        build_geometry({**mid_params(cfg), "fin_width_mm": 2.0}, cfg)


def test_footprint_limit_is_enforced(cfg):
    # Force a footprint beyond fin_array_max_length_mm via a tightened geometry config.
    tight = cfg.model_copy(update={"geometry": cfg.geometry.model_copy(update={"fin_array_max_length_mm": 40.0})})
    p = mid_params(tight, n_fins=6, fin_thickness_mm=3.0, fin_spacing_mm=6.0)
    with pytest.raises(GeometryError, match="footprint"):
        build_geometry(p, tight)
    assert not is_feasible(p, tight)


def test_flow_clearance_is_enforced(cfg):
    short = cfg.model_copy(
        update={"geometry": cfg.geometry.model_copy(update={"domain_height_mm": 30.0, "min_flow_clearance_mm": 5.0})}
    )
    p = mid_params(short, fin_height_mm=25.0)
    with pytest.raises(GeometryError, match="clearance"):
        build_geometry(p, short)


def test_unknown_family_is_rejected(cfg):
    with pytest.raises(GeometryError, match="unknown geometry family"):
        build_geometry(mid_params(cfg), cfg, family="staggered_pins")


@pytest.mark.parametrize("family", UNSEEN_GEOMETRY_FAMILIES)
def test_unseen_families_are_feasible_and_distinct(cfg, family):
    p = mid_params(cfg, n_fins=6, fin_height_mm=20.0, fin_thickness_mm=2.0, fin_spacing_mm=5.0)
    g = build_geometry(p, cfg, family=family)
    assert g.family == family
    assert g.n_fins == 6
    assert g.footprint <= cfg.geometry.fin_array_max_length_mm + 1e-6
    assert g.flow_clearance >= cfg.geometry.min_flow_clearance_mm - 1e-6
    for f in g.fins:
        assert 0 <= f.x0 < f.x1 <= cfg.geometry.domain_length_mm
        assert f.height > 0
    assert g != build_geometry(p, cfg, family="uniform_fins")


def test_variable_height_family_decreases_toward_outlet(cfg):
    p = mid_params(cfg, n_fins=6, fin_height_mm=20.0)
    g = build_geometry(p, cfg, family="variable_height_fins")
    heights = g.fin_heights
    assert heights[0] == pytest.approx(20.0)
    assert heights[-1] == pytest.approx(20.0 * 0.60)
    assert all(a > b for a, b in zip(heights, heights[1:]))


def test_mixed_width_family_alternates_thickness(cfg):
    p = mid_params(cfg, n_fins=6, fin_thickness_mm=2.0, fin_spacing_mm=5.0)
    g = build_geometry(p, cfg, family="mixed_width_fins")
    widths = [f.width for f in g.fins]
    expected = [2.0 * MIXED_WIDTH_FACTORS[i % 2] for i in range(6)]
    assert widths == pytest.approx(expected)
    assert g.fin_heights == pytest.approx((p["fin_height_mm"],) * 6)
    assert g.channel_gaps == pytest.approx((5.0,) * 5)


def test_asymmetric_spacing_family_uses_geometric_gaps(cfg):
    p = mid_params(cfg, n_fins=5, fin_thickness_mm=2.0, fin_spacing_mm=4.0)
    g = build_geometry(p, cfg, family="asymmetric_spacing")
    gaps = g.channel_gaps
    assert len(gaps) == 4
    ratios = [b / a for a, b in zip(gaps, gaps[1:])]
    assert ratios == pytest.approx([ASYMMETRIC_SPACING_RATIO] * 3)
    # Log-symmetric around nominal spacing: product of end gaps is s^2
    assert gaps[0] * gaps[-1] == pytest.approx(4.0**2)


def test_all_families_are_known_to_config(cfg):
    assert set(cfg.splits.unseen_geometry_families) <= set(UNSEEN_GEOMETRY_FAMILIES)
    assert "uniform_fins" in GEOMETRY_FAMILIES


def test_validate_parameters_accepts_intlike_fin_count(cfg):
    p = mid_params(cfg)
    p["n_fins"] = 6.0
    clean = validate_parameters(p, cfg)
    assert clean["n_fins"] == 6.0


def test_make_geometry_from_manifest_row(cfg):
    row = {
        "fin_height_mm": "12.0",
        "fin_thickness_mm": "2.0",
        "fin_spacing_mm": "4.0",
        "n_fins": "6",
        "inlet_velocity_mps": "2.0",
        "heat_flux_w_m2": "5000.0",
        "inlet_temp_k": "300.0",
        "geometry_family": "uniform_fins",
    }
    g = make_geometry_from_row(row, cfg)
    assert g.n_fins == 6
    assert g.fins[0].height == pytest.approx(12.0)
