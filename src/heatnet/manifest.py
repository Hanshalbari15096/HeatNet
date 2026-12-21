"""Manifest registry for the HeatNet dataset (artifacts/dataset/manifest.csv).

Every sampled case has exactly one row. Failed cases stay in the manifest with
``status=failed`` and ``failure_reason`` set (spec 03-memory-and-context.md, rule 4).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping

from heatnet.config import REQUIRED_PARAMETERS

MANIFEST_COLUMNS: tuple[str, ...] = (
    "case_id",
    *REQUIRED_PARAMETERS,
    "geometry_family",
    "selection_group",
    "is_pilot",
    "status",
    "qa_status",
    "failure_reason",
    "cfd_runtime_s",
    "t_max_k",
    "mesh_cells",
    "mesh_file",
    "config_hash",
)

FLAG_COLUMNS = ("is_pilot",)
INT_COLUMNS = ("n_fins", "mesh_cells")


def _format_value(column: str, value: Any) -> str:
    if value is None:
        return ""
    if column in FLAG_COLUMNS:
        if isinstance(value, str):
            lowered = value.strip().lower()
            return "true" if lowered in ("true", "1", "yes") else "false"
        return "true" if bool(value) else "false"
    if column in INT_COLUMNS:
        return "" if value == "" else str(int(round(float(value))))
    if column in REQUIRED_PARAMETERS:
        if column == "n_fins":
            return str(int(round(float(value))))
        return f"{float(value):.4f}"
    return str(value)


def normalize_row(row: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for col in MANIFEST_COLUMNS:
        out[col] = _format_value(col, row.get(col, ""))
    return out


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing = [c for c in MANIFEST_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"manifest {path} is missing columns: {missing}")
        return [normalize_row(raw) for raw in reader]


def write_manifest(rows: Iterable[Mapping[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = [normalize_row(r) for r in rows]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n")
        writer.writeheader()
        writer.writerows(normalized)


def update_manifest(path: str | Path, updates: Mapping[str, Mapping[str, Any]]) -> list[dict[str, str]]:
    """Apply updates keyed by case_id and rewrite the manifest atomically. Returns all rows."""
    rows = read_manifest(path)
    known = {row["case_id"] for row in rows}
    unknown = [cid for cid in updates if cid not in known]
    if unknown:
        raise KeyError(f"case_id not found in manifest: {unknown}")
    for row in rows:
        if row["case_id"] in updates:
            merged = {**row, **updates[row["case_id"]]}
            row.clear()
            row.update(normalize_row(merged))
    write_manifest(rows, path)
    return rows


def parse_flag(value: Any) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")
