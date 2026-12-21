"""Parametric 2D fin-array geometry for HeatNet (Phase 2).

All coordinates are millimetres in the x-y plane (x = streamwise, y = wall-normal):
  * domain      : [0, domain_length] x [0, domain_height]
  * base plate  : solid strip [0, domain_length] x [0, base_thickness]
  * fins        : solid rectangles standing on the base plate (base_thickness .. +height)
  * fluid       : domain minus solid

Geometry families
  uniform_fins          reference family: equal heights, thicknesses, gaps
  variable_height_fins  held-out: fin heights decrease linearly across the array
  mixed_width_fins      held-out: fin thickness alternates thin/thick
  asymmetric_spacing    held-out: channel gaps follow a geometric progression
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from heatnet.config import GEOMETRY_FAMILIES, ProjectConfig

Rect = tuple[float, float, float, float]  # (x0, y0, x1, y1) in mm

VARIABLE_HEIGHT_MIN_FRACTION = 0.60  # shortest fin height as a fraction of fin_height_mm
MIXED_WIDTH_FACTORS = (0.75, 1.25)  # alternating thickness multipliers around fin_thickness_mm
ASYMMETRIC_SPACING_RATIO = 1.20  # ratio between consecutive channel gaps

_TOL = 1e-9


class GeometryError(ValueError):
    """Raised when a parameter set is invalid or geometrically infeasible."""


@dataclass(frozen=True)
class Fin:
    index: int
    x0: float
    x1: float
    height: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0


@dataclass(frozen=True)
class FinArrayGeometry:
    """Concrete 2D geometry derived from one design configuration."""

    family: str
    domain_length: float
    domain_height: float
    base_thickness: float
    depth: float
    n_fins: int
    fins: tuple[Fin, ...]
    footprint: float  # x-extent of the fin array (first fin leading edge to last fin trailing edge)

    @property
    def base_rect(self) -> Rect:
        return (0.0, 0.0, self.domain_length, self.base_thickness)

    @property
    def fin_rects(self) -> tuple[Rect, ...]:
        return tuple(
            (f.x0, self.base_thickness, f.x1, self.base_thickness + f.height) for f in self.fins
        )

    @property
    def solid_rects(self) -> tuple[Rect, ...]:
        return (self.base_rect, *self.fin_rects)

    @property
    def solid_area(self) -> float:
        """Cross-sectional area of the solid region in mm^2."""
        return self.domain_length * self.base_thickness + sum(f.width * f.height for f in self.fins)

    @property
    def max_fin_top(self) -> float:
        return self.base_thickness + max(f.height for f in self.fins)

    @property
    def flow_clearance(self) -> float:
        """Clearance between the tallest fin tip and the top of the domain."""
        return self.domain_height - self.max_fin_top

    @property
    def fin_x_spans(self) -> tuple[tuple[float, float], ...]:
        return tuple((f.x0, f.x1) for f in self.fins)

    @property
    def fin_heights(self) -> tuple[float, ...]:
        return tuple(f.height for f in self.fins)

    @property
    def channel_gaps(self) -> tuple[float, ...]:
        return tuple(self.fins[i + 1].x0 - self.fins[i].x1 for i in range(len(self.fins) - 1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "domain_length_mm": self.domain_length,
            "domain_height_mm": self.domain_height,
            "base_thickness_mm": self.base_thickness,
            "depth_mm": self.depth,
            "n_fins": self.n_fins,
            "footprint_mm": round(self.footprint, 6),
            "flow_clearance_mm": round(self.flow_clearance, 6),
            "solid_area_mm2": round(self.solid_area, 6),
            "fins": [
                {"index": f.index, "x0_mm": round(f.x0, 6), "x1_mm": round(f.x1, 6), "height_mm": round(f.height, 6)}
                for f in self.fins
            ],
        }


def validate_parameters(
    parameters: Mapping[str, float], cfg: ProjectConfig
) -> dict[str, float]:
    """Check the seven design parameters against the config bounds. Returns clean values."""
    specs = cfg.dataset.parameters
    missing = [name for name in specs if name not in parameters]
    if missing:
        raise GeometryError(f"missing parameters: {missing}")
    extra = [name for name in parameters if name not in specs]
    if extra:
        raise GeometryError(f"unknown parameters: {extra}")

    clean: dict[str, float] = {}
    for name, spec in specs.items():
        raw = parameters[name]
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise GeometryError(f"parameter '{name}' is not numeric: {raw!r}") from exc
        if not (value == value) or value in (float("inf"), float("-inf")):
            raise GeometryError(f"parameter '{name}' is not finite: {raw!r}")
        if spec.integer:
            rounded = round(value)
            if abs(value - rounded) > 1e-6:
                raise GeometryError(f"parameter '{name}' must be an integer, got {value}")
            value = float(rounded)
        if value < spec.min - _TOL or value > spec.max + _TOL:
            raise GeometryError(
                f"parameter '{name}'={value} outside allowed range [{spec.min}, {spec.max}] {spec.unit}".rstrip()
            )
        value = min(max(value, spec.min), spec.max)  # clamp tolerance-level rounding
        clean[name] = float(rounded) if spec.integer else value
    return clean


def _centered_layout(
    widths: Sequence[float], gaps: Sequence[float], domain_length: float
) -> list[tuple[float, float]]:
    total = float(sum(widths) + sum(gaps))
    if total > domain_length + _TOL:
        raise GeometryError(f"fin array span {total:.4f} mm exceeds domain length {domain_length} mm")
    x = (domain_length - total) / 2.0
    spans: list[tuple[float, float]] = []
    for i, width in enumerate(widths):
        spans.append((x, x + width))
        if i < len(gaps):
            x += width + gaps[i]
    return spans


def build_geometry(
    parameters: Mapping[str, float],
    cfg: ProjectConfig,
    family: str = "uniform_fins",
) -> FinArrayGeometry:
    """Build and validate the fin-array geometry for a parameter set and family.

    Raises GeometryError when parameters are out of bounds or the resulting layout is infeasible
    (footprint too long, insufficient flow clearance, degenerate dimensions).
    """
    if family not in GEOMETRY_FAMILIES:
        raise GeometryError(f"unknown geometry family '{family}'; expected one of {GEOMETRY_FAMILIES}")

    p = validate_parameters(parameters, cfg)
    g = cfg.geometry
    n = int(round(p["n_fins"]))
    t = p["fin_thickness_mm"]
    s = p["fin_spacing_mm"]
    h = p["fin_height_mm"]

    if n < 1 or t <= 0 or s <= 0 or h <= 0:
        raise GeometryError("fin dimensions and fin count must be positive")

    if family == "uniform_fins":
        widths = [t] * n
        gaps = [s] * (n - 1)
        heights = [h] * n
    elif family == "variable_height_fins":
        widths = [t] * n
        gaps = [s] * (n - 1)
        heights = [h * (1.0 - (1.0 - VARIABLE_HEIGHT_MIN_FRACTION) * (i / (n - 1))) for i in range(n)] if n > 1 else [h]
    elif family == "mixed_width_fins":
        widths = [t * MIXED_WIDTH_FACTORS[i % 2] for i in range(n)]
        gaps = [s] * (n - 1)
        heights = [h] * n
    elif family == "asymmetric_spacing":
        widths = [t] * n
        # Log-symmetric geometric progression centred on the nominal spacing s.
        gaps = [s * ASYMMETRIC_SPACING_RATIO ** (i - (n - 2) / 2.0) for i in range(n - 1)]
        heights = [h] * n
    else:  # pragma: no cover - guarded above
        raise GeometryError(f"unhandled geometry family '{family}'")

    spans = _centered_layout(widths, gaps, g.domain_length_mm)
    footprint = spans[-1][1] - spans[0][0]

    if footprint > g.fin_array_max_length_mm + 1e-6:
        raise GeometryError(
            f"fin array footprint {footprint:.3f} mm exceeds fin_array_max_length_mm={g.fin_array_max_length_mm}"
        )
    if spans[0][0] < -1e-6 or spans[-1][1] > g.domain_length_mm + 1e-6:
        raise GeometryError("fin array does not fit inside the domain")

    max_height = max(heights)
    if g.base_plate_thickness_mm + max_height + g.min_flow_clearance_mm > g.domain_height_mm + 1e-6:
        raise GeometryError(
            f"base ({g.base_plate_thickness_mm}) + max fin height ({max_height:.3f}) + minimum clearance "
            f"({g.min_flow_clearance_mm}) exceeds domain height ({g.domain_height_mm}) mm"
        )

    fins = tuple(Fin(index=i, x0=spans[i][0], x1=spans[i][1], height=heights[i]) for i in range(n))

    return FinArrayGeometry(
        family=family,
        domain_length=g.domain_length_mm,
        domain_height=g.domain_height_mm,
        base_thickness=g.base_plate_thickness_mm,
        depth=g.depth_mm,
        n_fins=n,
        fins=fins,
        footprint=footprint,
    )


def is_feasible(parameters: Mapping[str, float], cfg: ProjectConfig, family: str = "uniform_fins") -> bool:
    try:
        build_geometry(parameters, cfg, family)
        return True
    except GeometryError:
        return False


def make_geometry_from_row(row: Mapping[str, str], cfg: ProjectConfig) -> FinArrayGeometry:
    """Build geometry from a manifest row (string values)."""
    params = {name: float(row[name]) for name in cfg.dataset.parameters}
    return build_geometry(params, cfg, family=row.get("geometry_family", "uniform_fins"))
