"""Typed, validated configuration for HeatNet.

``configs/default.yaml`` is the single source of truth for every phase
(spec 03-memory-and-context.md, rule 1).  Unknown keys are rejected so that
typos in the YAML fail loudly instead of silently falling back to defaults.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"

# The seven design parameters of the proof of concept (spec 01-data-and-sync.md).
REQUIRED_PARAMETERS: tuple[str, ...] = (
    "fin_height_mm",
    "fin_thickness_mm",
    "fin_spacing_mm",
    "n_fins",
    "inlet_velocity_mps",
    "heat_flux_w_m2",
    "inlet_temp_k",
)

# The five terms of the composite loss (spec 02-agent-and-tools.md).
LOSS_TERMS: tuple[str, ...] = ("data", "physics", "boundary", "interface", "peak")

# Geometry families: the reference family plus held-out variants reserved for the test split.
GEOMETRY_FAMILIES: tuple[str, ...] = (
    "uniform_fins",
    "variable_height_fins",
    "mixed_width_fins",
    "asymmetric_spacing",
)
UNSEEN_GEOMETRY_FAMILIES: tuple[str, ...] = GEOMETRY_FAMILIES[1:]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ParameterSpec(_StrictModel):
    """One design parameter with inclusive bounds."""

    min: float
    max: float
    unit: str = ""
    integer: bool = False
    description: str = ""

    @model_validator(mode="after")
    def _check_bounds(self) -> "ParameterSpec":
        if not self.min < self.max:
            raise ValueError(f"parameter min ({self.min}) must be < max ({self.max})")
        if self.integer and (float(self.min).is_integer() is False or float(self.max).is_integer() is False):
            raise ValueError("integer parameter bounds must be whole numbers")
        return self

    def contains(self, value: float) -> bool:
        return self.min <= value <= self.max


class DatasetSettings(_StrictModel):
    dimension: Literal[2, 3] = 2
    solid_material: str
    fluid_material: str
    n_cases: int = Field(ge=1)
    n_cases_fallback: int = Field(ge=1)
    pilot_cases: int = Field(ge=1)
    parameters: dict[str, ParameterSpec]

    @model_validator(mode="after")
    def _check(self) -> "DatasetSettings":
        if tuple(self.parameters.keys()) != REQUIRED_PARAMETERS:
            raise ValueError(
                f"dataset.parameters must define exactly {REQUIRED_PARAMETERS} in order, "
                f"got {tuple(self.parameters.keys())}"
            )
        if self.n_cases_fallback > self.n_cases:
            raise ValueError("dataset.n_cases_fallback must be <= dataset.n_cases")
        if self.pilot_cases > self.n_cases_fallback:
            raise ValueError("dataset.pilot_cases must be <= dataset.n_cases_fallback")
        return self


class MaterialsSettings(_StrictModel):
    solid: dict[str, float]
    fluid: dict[str, float]

    @field_validator("solid")
    @classmethod
    def _solid_positive(cls, v: dict[str, float]) -> dict[str, float]:
        for key in ("k", "rho", "cp"):
            if v.get(key, 0) <= 0:
                raise ValueError(f"solid material property '{key}' must be > 0")
        return v

    @field_validator("fluid")
    @classmethod
    def _fluid_positive(cls, v: dict[str, float]) -> dict[str, float]:
        for key in ("k", "rho", "cp", "mu"):
            if v.get(key, 0) <= 0:
                raise ValueError(f"fluid material property '{key}' must be > 0")
        return v


class GeometrySettings(_StrictModel):
    """2D fin-array bounding box used by the mesh generator and feasibility filter."""

    domain_length_mm: float = Field(gt=0)
    domain_height_mm: float = Field(gt=0)
    base_plate_thickness_mm: float = Field(gt=0)
    # One-cell extrusion thickness used to make the 2D mesh a valid 3D OpenFOAM mesh.
    depth_mm: float = Field(gt=0)
    fin_array_max_length_mm: float = Field(gt=0)
    min_flow_clearance_mm: float = Field(ge=0)


class SamplingSettings(_StrictModel):
    method: Literal["lhs"] = "lhs"
    pilot_corner_cases: int = Field(ge=0)
    feasibility_filter: bool = True


class MeshingSettings(_StrictModel):
    tool: Literal["gmsh", "blockmesh"] = "gmsh"
    element_size_mm: float = Field(gt=0)
    interface_refinement_mm: float = Field(gt=0)
    refinement_ratio: float = Field(gt=1.0)
    mesh_independence_cases: int = Field(ge=1)
    # Characteristic-size multipliers for the mesh-independence study: coarse -> fine.
    mesh_independence_factors: list[float]

    @model_validator(mode="after")
    def _check_factors(self) -> "MeshingSettings":
        if len(self.mesh_independence_factors) != self.mesh_independence_cases:
            raise ValueError("meshing.mesh_independence_factors length must equal meshing.mesh_independence_cases")
        if any(f <= 0 for f in self.mesh_independence_factors):
            raise ValueError("meshing.mesh_independence_factors must all be > 0")
        if any(a <= b for a, b in zip(self.mesh_independence_factors, self.mesh_independence_factors[1:])):
            raise ValueError("meshing.mesh_independence_factors must be strictly decreasing (coarse -> fine)")
        return self


class CFDSettings(_StrictModel):
    # synthetic: built-in finite-volume CHT solver (no Docker/OpenFOAM required);
    # docker/native: real OpenFOAM runs (ground truth) on hosts that have them.
    backend: Literal["native", "docker", "synthetic"] = "docker"
    image: str
    solver: str
    end_time: int = Field(ge=1)
    workers: int = Field(ge=1)
    timeout_s: int = Field(ge=60)
    min_iterations: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_iterations(self) -> "CFDSettings":
        if self.min_iterations > self.end_time:
            raise ValueError("cfd.min_iterations must be <= cfd.end_time")
        return self


class QASettings(_StrictModel):
    max_final_residual: float = Field(gt=0)
    max_continuity_error: float = Field(ge=0)
    energy_balance_rtol: float = Field(gt=0, le=1)
    min_fluid_velocity_magnitude: float = Field(ge=0)
    max_temperature_k: float = Field(gt=0)


class SplitsSettings(_StrictModel):
    train: float = Field(gt=0, lt=1)
    val: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)
    unseen_geometry_families: list[str]
    high_heat_flux_test_fraction: float = Field(ge=0, le=1)
    # Lower edge of the reserved high-heat-flux band as a fraction of the parameter range (0.8 = top 20%).
    high_heat_flux_lower_fraction: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def _sum_to_one(self) -> "SplitsSettings":
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")
        if len(set(self.unseen_geometry_families)) != len(self.unseen_geometry_families):
            raise ValueError("splits.unseen_geometry_families must be unique")
        unknown = set(self.unseen_geometry_families) - set(UNSEEN_GEOMETRY_FAMILIES)
        if unknown:
            raise ValueError(
                f"splits.unseen_geometry_families contains unknown families {sorted(unknown)}; "
                f"expected a subset of {UNSEEN_GEOMETRY_FAMILIES}"
            )
        return self

    def counts(self, n_cases: int) -> dict[str, int]:
        """Deterministic integer allocation: floor train/val, remainder to test."""
        train = int(n_cases * self.train)
        val = int(n_cases * self.val)
        return {"train": train, "val": val, "test": n_cases - train - val}


class GraphSettings(_StrictModel):
    node_features: list[str]
    edge_features: list[str]
    target: str = "T"
    auxiliary_targets: list[str] = Field(default_factory=lambda: ["u_x", "u_y"])

    @model_validator(mode="after")
    def _check_contract(self) -> "GraphSettings":
        if self.edge_features != ["dx", "dy", "distance", "is_interface"]:
            raise ValueError("graph.edge_features must match the tensor contract: [dx, dy, distance, is_interface]")
        if not self.node_features:
            raise ValueError("graph.node_features must not be empty")
        if len(self.auxiliary_targets) != 2:
            raise ValueError("graph.auxiliary_targets must contain exactly two velocity components")
        return self

    @property
    def node_feature_dim(self) -> int:
        return len(self.node_features)

    @property
    def edge_feature_dim(self) -> int:
        return len(self.edge_features)


class ModelSettings(_StrictModel):
    encoder_layers: int = Field(ge=1)
    processor_layers: int = Field(ge=1)
    decoder_layers: int = Field(ge=1)
    hidden_dim: int = Field(ge=1)
    dropout: float = Field(ge=0, lt=1)
    activation: Literal["gelu", "relu", "silu"] = "gelu"
    norm: Literal["layernorm", "rmsnorm", "none"] = "layernorm"
    residual: bool = True


class LossSettings(_StrictModel):
    weights: dict[str, float]
    warmup_epochs: int = Field(ge=0)
    warmup_terms: list[str]
    grad_clip_norm: float = Field(gt=0)
    # L_peak: Huber penalty on the peak-T error and on the top-k hottest cells.
    peak_top_k: int = Field(ge=1)
    huber_delta_k: float = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> "LossSettings":
        if tuple(self.weights.keys()) != LOSS_TERMS:
            raise ValueError(f"loss.weights must contain exactly {LOSS_TERMS}")
        if self.weights["data"] <= 0:
            raise ValueError("loss.weights.data must be > 0")
        for name, value in self.weights.items():
            if value < 0:
                raise ValueError(f"loss.weights.{name} must be >= 0")
        unknown = set(self.warmup_terms) - set(LOSS_TERMS)
        if unknown:
            raise ValueError(f"loss.warmup_terms contains unknown terms: {sorted(unknown)}")
        if "data" in self.warmup_terms:
            raise ValueError("loss.warmup_terms must not include 'data' (L_data is active from step 0)")
        return self

    @property
    def lambdas(self) -> tuple[float, ...]:
        """(lambda_1, ..., lambda_5) ordered as data, physics, boundary, interface, peak."""
        return tuple(float(self.weights[t]) for t in LOSS_TERMS)


class TrainingSettings(_StrictModel):
    epochs: int = Field(ge=1)
    batch_size: int = Field(ge=1)
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    early_stopping_patience: int = Field(ge=1)
    experiments: list[Literal["heatnet_full", "heatnet_data_only"]]
    device: Literal["auto", "cpu", "cuda"] = "auto"
    num_workers: int = Field(ge=0)


class BaselineSettings(_StrictModel):
    enabled: list[Literal["pod", "unet", "fno"]]
    pod_rank: int = Field(ge=1)
    unet_base_channels: int = Field(ge=1)
    fno_modes: int = Field(ge=1)
    fno_width: int = Field(ge=1)


class EvaluationSettings(_StrictModel):
    """Quantitative success targets from spec 00-overview.md."""

    rel_l2_max: float = Field(gt=0)
    peak_mae_k_max: float = Field(gt=0)
    mae_k_max: float = Field(gt=0)
    speedup_min: float = Field(gt=1)
    batch_size: int = Field(ge=1)


class ScreeningSettings(_StrictModel):
    n_candidates: int = Field(ge=1)
    top_k: int = Field(ge=1)

    @model_validator(mode="after")
    def _check(self) -> "ScreeningSettings":
        if self.top_k > self.n_candidates:
            raise ValueError("screening.top_k must be <= screening.n_candidates")
        return self


class PaletteSettings(_StrictModel):
    midnight_navy: str
    slate_blue: str
    thermal_orange: str
    canvas: str

    @field_validator("*")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not (isinstance(v, str) and len(v) == 7 and v.startswith("#")):
            raise ValueError(f"palette colour must be a #RRGGBB hex string, got {v!r}")
        int(v[1:], 16)
        return v.upper()


class UISettings(_StrictModel):
    framework: Literal["streamlit"]
    charting: Literal["plotly"]
    palette: PaletteSettings


class PathsSettings(_StrictModel):
    """Paths relative to the repository root. Use ``resolve`` to anchor them."""

    artifacts_dir: str = "artifacts"
    raw_openfoam: str = "artifacts/dataset/raw_openfoam"
    graphs: str = "artifacts/dataset/graphs"
    manifest: str = "artifacts/dataset/manifest.csv"
    splits: str = "artifacts/dataset/splits.json"
    scaler: str = "artifacts/dataset/scaler.json"
    checkpoints_dir: str = "artifacts/checkpoints"
    baselines_dir: str = "artifacts/checkpoints/baselines"
    reports_dir: str = "artifacts/reports"
    benchmark_summary: str = "artifacts/reports/benchmark_summary.csv"
    verified_designs: str = "artifacts/reports/top_designs_verified.csv"
    env_report: str = "artifacts/reports/env_check.json"

    def resolve(self, attr: str, root: Path = REPO_ROOT) -> Path:
        return (Path(root) / getattr(self, attr)).resolve()


class ProjectSettings(_StrictModel):
    name: str = "HeatNet"
    version: str = "0.1.0"


class ProjectConfig(_StrictModel):
    """Root configuration object mirroring configs/default.yaml."""

    project: ProjectSettings
    seed: int = Field(ge=0)
    paths: PathsSettings
    dataset: DatasetSettings
    materials: MaterialsSettings
    geometry: GeometrySettings
    sampling: SamplingSettings
    meshing: MeshingSettings
    cfd: CFDSettings
    qa: QASettings
    splits: SplitsSettings
    graph: GraphSettings
    model: ModelSettings
    loss: LossSettings
    training: TrainingSettings
    baselines: BaselineSettings
    evaluation: EvaluationSettings
    screening: ScreeningSettings
    ui: UISettings

    @model_validator(mode="after")
    def _cross_section_checks(self) -> "ProjectConfig":
        g = self.geometry
        d = self.dataset
        if g.base_plate_thickness_mm >= g.domain_height_mm:
            raise ValueError("geometry.base_plate_thickness_mm must be < geometry.domain_height_mm")
        fin_h = d.parameters["fin_height_mm"]
        if fin_h.max > g.domain_height_mm - g.base_plate_thickness_mm:
            raise ValueError("fin_height_mm max does not fit above the base plate inside the domain")
        if self.screening.top_k > self.screening.n_candidates:
            raise ValueError("screening.top_k must be <= screening.n_candidates")
        return self

    # -- convenience helpers ------------------------------------------------
    def parameter_bounds(self) -> dict[str, tuple[float, float]]:
        return {name: (spec.min, spec.max) for name, spec in self.dataset.parameters.items()}

    def split_counts(self) -> dict[str, int]:
        return self.splits.counts(self.dataset.n_cases)

    def canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load and validate a YAML config. Raises FileNotFoundError / ValidationError."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        candidate = REPO_ROOT / cfg_path
        cfg_path = candidate if candidate.exists() else cfg_path.resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: Any = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"config root must be a mapping, got {type(raw).__name__}")
    return ProjectConfig.model_validate(raw)


def load_config_from_dict(raw: dict[str, Any]) -> ProjectConfig:
    """Validate an in-memory mapping (used by tests)."""
    return ProjectConfig.model_validate(raw)
