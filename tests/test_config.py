"""Unit tests for configs/default.yaml and heatnet.config (Phase 1, Gate 1)."""

from __future__ import annotations

import copy

import pytest
import yaml
from pydantic import ValidationError

from heatnet.config import (
    DEFAULT_CONFIG_PATH,
    LOSS_TERMS,
    REPO_ROOT,
    REQUIRED_PARAMETERS,
    ProjectConfig,
    load_config,
    load_config_from_dict,
)


@pytest.fixture(scope="module")
def cfg() -> ProjectConfig:
    return load_config(DEFAULT_CONFIG_PATH)


@pytest.fixture(scope="module")
def raw() -> dict:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------
# Loading and identity
# --------------------------------------------------------------------------
def test_default_config_file_exists():
    assert DEFAULT_CONFIG_PATH.exists()
    assert DEFAULT_CONFIG_PATH == REPO_ROOT / "configs" / "default.yaml"


def test_default_config_loads(cfg: ProjectConfig):
    assert isinstance(cfg, ProjectConfig)
    assert cfg.project.name == "HeatNet"
    assert isinstance(cfg.seed, int) and cfg.seed >= 0


def test_config_hash_is_deterministic_and_sensitive(cfg: ProjectConfig, raw: dict):
    again = load_config()
    assert cfg.config_hash() == again.config_hash()
    assert len(cfg.config_hash()) == 64

    mutated = copy.deepcopy(raw)
    mutated["seed"] = cfg.seed + 1
    assert load_config_from_dict(mutated).config_hash() != cfg.config_hash()


def test_missing_config_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_non_mapping_root_is_rejected(tmp_path):
    bad = tmp_path / "list.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad)


# --------------------------------------------------------------------------
# Parameter space (spec 01-data-and-sync.md)
# --------------------------------------------------------------------------
def test_seven_parameters_defined_in_order(cfg: ProjectConfig):
    assert tuple(cfg.dataset.parameters.keys()) == REQUIRED_PARAMETERS
    assert len(cfg.dataset.parameters) == 7


@pytest.mark.parametrize(
    ("name", "lo", "hi", "integer"),
    [
        ("fin_height_mm", 5, 30, False),
        ("fin_thickness_mm", 1, 4, False),
        ("fin_spacing_mm", 2, 10, False),
        ("n_fins", 3, 10, True),
        ("inlet_velocity_mps", 0.5, 5.0, False),
        ("heat_flux_w_m2", 1000, 20000, False),
        ("inlet_temp_k", 298, 313, False),
    ],
)
def test_parameter_ranges_match_spec(cfg: ProjectConfig, name, lo, hi, integer):
    spec = cfg.dataset.parameters[name]
    assert (spec.min, spec.max) == (lo, hi)
    assert spec.integer is integer
    assert spec.min < spec.max


def test_integer_parameter_bounds_are_whole_numbers():
    from heatnet.config import ParameterSpec

    with pytest.raises(ValidationError):
        ParameterSpec(min=2.5, max=10, integer=True)


def test_parameter_min_must_be_less_than_max():
    from heatnet.config import ParameterSpec

    with pytest.raises(ValidationError):
        ParameterSpec(min=10, max=10)
    with pytest.raises(ValidationError):
        ParameterSpec(min=12, max=3)


def test_case_counts_targets_and_fallback(cfg: ProjectConfig):
    assert cfg.dataset.n_cases == 250
    assert cfg.dataset.n_cases_fallback == 120
    assert cfg.dataset.pilot_cases >= 1
    assert cfg.dataset.pilot_cases <= cfg.dataset.n_cases_fallback


def test_fallback_must_not_exceed_target(raw: dict):
    raw = copy.deepcopy(raw)
    raw["dataset"]["n_cases_fallback"] = raw["dataset"]["n_cases"] + 1
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_missing_parameter_is_rejected(raw: dict):
    raw = copy.deepcopy(raw)
    del raw["dataset"]["parameters"]["inlet_temp_k"]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_extra_parameter_is_rejected(raw: dict):
    raw = copy.deepcopy(raw)
    raw["dataset"]["parameters"]["fin_width_mm"] = {"min": 1, "max": 2}
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


# --------------------------------------------------------------------------
# Splits (leakage-free 70/10/20)
# --------------------------------------------------------------------------
def test_split_fractions_and_counts(cfg: ProjectConfig):
    assert cfg.splits.train == pytest.approx(0.70)
    assert cfg.splits.val == pytest.approx(0.10)
    assert cfg.splits.test == pytest.approx(0.20)
    assert cfg.split_counts() == {"train": 175, "val": 25, "test": 50}
    assert sum(cfg.split_counts().values()) == cfg.dataset.n_cases
    assert cfg.splits.counts(120) == {"train": 84, "val": 12, "test": 24}


def test_split_fractions_must_sum_to_one(raw: dict):
    raw = copy.deepcopy(raw)
    raw["splits"]["train"] = 0.8
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_split_test_reserves_unseen_families(cfg: ProjectConfig):
    assert cfg.splits.unseen_geometry_families, "test split must reserve unseen geometry families"
    assert cfg.splits.high_heat_flux_test_fraction > 0


# --------------------------------------------------------------------------
# Model, loss and tensor contracts (spec 02, 07)
# --------------------------------------------------------------------------
def test_loss_has_exactly_five_non_negative_terms(cfg: ProjectConfig):
    assert tuple(cfg.loss.weights.keys()) == LOSS_TERMS
    assert len(cfg.loss.lambdas) == 5
    assert cfg.loss.weights["data"] > 0
    assert all(v >= 0 for v in cfg.loss.weights.values())


def test_loss_warmup_excludes_data(cfg: ProjectConfig):
    assert "data" not in cfg.loss.warmup_terms
    assert set(cfg.loss.warmup_terms) <= {"physics", "boundary", "interface", "peak"}
    assert cfg.loss.warmup_epochs >= 0
    assert cfg.loss.grad_clip_norm > 0


def test_loss_must_define_all_terms(raw: dict):
    raw = copy.deepcopy(raw)
    del raw["loss"]["weights"]["peak"]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_loss_rejects_negative_weight(raw: dict):
    raw = copy.deepcopy(raw)
    raw["loss"]["weights"]["physics"] = -0.1
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_loss_warmup_rejects_unknown_term(raw: dict):
    raw = copy.deepcopy(raw)
    raw["loss"]["warmup_terms"] = ["physics", "magic"]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_graph_tensor_contract(cfg: ProjectConfig):
    g = cfg.graph
    assert g.edge_features == ["dx", "dy", "distance", "is_interface"]
    assert g.edge_feature_dim == 4
    assert g.node_feature_dim == len(g.node_features)
    assert g.target == "T"
    assert g.auxiliary_targets == ["u_x", "u_y"]


def test_graph_rejects_bad_edge_contract(raw: dict):
    raw = copy.deepcopy(raw)
    raw["graph"]["edge_features"] = ["dx", "dy", "distance"]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_model_hidden_dim_is_128(cfg: ProjectConfig):
    assert cfg.model.hidden_dim == 128
    assert cfg.model.processor_layers >= 1


# --------------------------------------------------------------------------
# Success targets, screening, UI, paths
# --------------------------------------------------------------------------
def test_evaluation_targets_match_spec(cfg: ProjectConfig):
    ev = cfg.evaluation
    assert ev.rel_l2_max == pytest.approx(0.05)
    assert ev.peak_mae_k_max == pytest.approx(2.0)
    assert ev.mae_k_max == pytest.approx(2.0)
    assert ev.speedup_min == pytest.approx(100.0)


def test_screening_defaults(cfg: ProjectConfig):
    assert cfg.screening.n_candidates == 500
    assert cfg.screening.top_k == 5


def test_ui_palette_matches_spec(cfg: ProjectConfig):
    p = cfg.ui.palette
    assert cfg.ui.framework == "streamlit"
    assert cfg.ui.charting == "plotly"
    assert p.midnight_navy == "#0D1B2A"
    assert p.slate_blue == "#1B4965"
    assert p.thermal_orange == "#F97316"
    assert p.canvas == "#F8FAFC"


def test_invalid_palette_colour_rejected(raw: dict):
    raw = copy.deepcopy(raw)
    raw["ui"]["palette"]["thermal_orange"] = "orange"
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_artifact_paths_resolve_under_artifacts(cfg: ProjectConfig):
    root = REPO_ROOT
    for attr in (
        "artifacts_dir",
        "raw_openfoam",
        "graphs",
        "manifest",
        "splits",
        "scaler",
        "checkpoints_dir",
        "baselines_dir",
        "reports_dir",
        "benchmark_summary",
        "verified_designs",
        "env_report",
    ):
        resolved = cfg.paths.resolve(attr, root)
        assert root in resolved.parents


def test_unknown_top_level_key_is_rejected(raw: dict):
    raw = copy.deepcopy(raw)
    raw["unknown_section"] = {"a": 1}
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_unknown_nested_key_is_rejected(raw: dict):
    raw = copy.deepcopy(raw)
    raw["model"]["typo_hidden_dim"] = 256
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_meshing_independence_factors(cfg: ProjectConfig):
    m = cfg.meshing
    assert len(m.mesh_independence_factors) == m.mesh_independence_cases == 3
    assert m.mesh_independence_factors == sorted(m.mesh_independence_factors, reverse=True)
    assert all(f > 0 for f in m.mesh_independence_factors)


def test_meshing_rejects_unsorted_factors(raw: dict):
    raw = copy.deepcopy(raw)
    raw["meshing"]["mesh_independence_factors"] = [0.65, 1.0, 1.6]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_meshing_rejects_wrong_factor_count(raw: dict):
    raw = copy.deepcopy(raw)
    raw["meshing"]["mesh_independence_factors"] = [1.5, 1.0]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_geometry_depth_and_reserved_flux_band(cfg: ProjectConfig):
    assert cfg.geometry.depth_mm > 0
    assert 0 < cfg.splits.high_heat_flux_lower_fraction < 1


def test_unseen_geometry_families_are_known(cfg: ProjectConfig):
    from heatnet.config import UNSEEN_GEOMETRY_FAMILIES

    assert set(cfg.splits.unseen_geometry_families) <= set(UNSEEN_GEOMETRY_FAMILIES)
    assert "uniform_fins" not in cfg.splits.unseen_geometry_families


def test_unknown_unseen_family_is_rejected(raw: dict):
    raw = copy.deepcopy(raw)
    raw["splits"]["unseen_geometry_families"] = ["interrupted_fins"]
    with pytest.raises(ValidationError):
        load_config_from_dict(raw)


def test_geometry_can_host_max_fin_height(cfg: ProjectConfig):
    g = cfg.geometry
    max_fin_h = cfg.dataset.parameters["fin_height_mm"].max
    assert max_fin_h <= g.domain_height_mm - g.base_plate_thickness_mm
