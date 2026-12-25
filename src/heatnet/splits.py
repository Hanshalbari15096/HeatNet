"""Phase 4: deterministic, leakage-free train/val/test splits.

Rules (spec/03-memory-and-context.md, spec/08-milestones.md):

* Only QA-passed, solved cases enter any split; failed/quarantined cases are
  excluded entirely (rule: failure quarantine).
* The two reserved selection groups from sampling are **test-only**:
    - ``test_unseen_family``  -> every unseen geometry family case,
    - ``test_high_heat_flux`` -> the reserved high-heat-flux band.
* The ``main`` pool (reference family) is shuffled deterministically with
  ``cfg.seed`` and partitioned into train/val with the configured ratios.
* Case IDs are disjoint across splits and family-level leakage is asserted
  by ``validate_splits`` before anything is written.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from heatnet.config import ProjectConfig
from heatnet.manifest import parse_flag
from heatnet.sampling import SELECTION_MAIN, SELECTION_TEST_HIGH_FLUX, SELECTION_TEST_UNSEEN

TEST_GROUPS = (SELECTION_TEST_UNSEEN, SELECTION_TEST_HIGH_FLUX)


class SplitError(ValueError):
    """Raised when a proposed split violates the leakage-free contract."""


def eligible_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Solved + QA-passed rows only (failed cases never enter a split)."""
    return [
        dict(r)
        for r in rows
        if str(r.get("status", "")) == "solved" and str(r.get("qa_status", "")) == "pass"
    ]


def expected_counts(cfg: ProjectConfig, n_ok: int, n_reserved: int) -> dict[str, int]:
    """Exact per-split counts for ``n_ok`` eligible cases with ``n_reserved``
    of them in the two test-only selection groups.

    Nominal path (no quarantine): matches ``cfg.splits.counts`` exactly
    (175/25/50 for 250 cases). When quarantined cases shift the totals the
    allocation adapts deterministically: excess reserved cases stay test-only
    (train absorbs the difference); a reserved-group shortfall is refilled from
    the shuffled main pool so the configured ratios still hold.
    """
    nominal = cfg.splits.counts(n_ok)
    train_t, val_t, test_t = nominal["train"], nominal["val"], nominal["test"]
    if n_reserved <= test_t:
        return {"train": train_t, "val": val_t, "test": test_t}
    train_adj = n_ok - n_reserved - val_t
    if train_adj < 1:
        raise SplitError(
            f"too many reserved test cases ({n_reserved}) for {n_ok} eligible cases"
        )
    return {"train": train_adj, "val": val_t, "test": n_reserved}


def make_splits(cfg: ProjectConfig, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the deterministic split dict for the eligible manifest rows."""
    ok = eligible_rows(rows)
    if not ok:
        raise SplitError("no QA-passed solved cases available for splitting")

    test_rows = [r for r in ok if r["selection_group"] in TEST_GROUPS]
    main_rows = [r for r in ok if r["selection_group"] == SELECTION_MAIN]
    unknown = [r for r in ok if r["selection_group"] not in (SELECTION_MAIN, *TEST_GROUPS)]
    if unknown:
        raise SplitError(f"unknown selection_group values: {sorted({r['selection_group'] for r in unknown})}")
    if not main_rows:
        raise SplitError("no main-pool cases available for train/val")

    counts = expected_counts(cfg, len(ok), len(test_rows))
    if len(main_rows) < counts["train"] + counts["val"]:
        raise SplitError(
            f"main pool has {len(main_rows)} cases, need {counts['train'] + counts['val']} for train/val"
        )

    # Deterministic shuffle of the main pool (seeded by the config seed).
    order = np.random.default_rng(cfg.seed).permutation(len(main_rows))
    train_n, val_n = counts["train"], counts["val"]
    fill = counts["test"] - len(test_rows)  # reserved-group shortfall refilled from main
    train_ids = [main_rows[i]["case_id"] for i in order[:train_n]]
    val_ids = [main_rows[i]["case_id"] for i in order[train_n: train_n + val_n]]
    main_test_ids = [
        main_rows[i]["case_id"] for i in order[train_n + val_n: train_n + val_n + fill]
    ]
    test_ids = [r["case_id"] for r in test_rows] + main_test_ids

    splits = {"train": train_ids, "val": val_ids, "test": test_ids}
    meta = {
        "seed": int(cfg.seed),
        "config_hash": cfg.config_hash(),
        "counts": {k: len(v) for k, v in splits.items()},
        "expected_counts": counts,
        "n_reserved_test_groups": len(test_rows),
        "ratios": {"train": cfg.splits.train, "val": cfg.splits.val, "test": cfg.splits.test},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    validate_splits({**splits, "meta": meta}, rows, cfg)
    return {**splits, "meta": meta}


def validate_splits(splits: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
                    cfg: ProjectConfig) -> None:
    """Assert the leakage-free contract; raises ``SplitError`` on violation."""
    by_id = {str(r["case_id"]): dict(r) for r in rows}
    train = list(splits["train"])
    val = list(splits["val"])
    test = list(splits["test"])

    # 1. disjointness
    all_ids = train + val + test
    if len(all_ids) != len(set(all_ids)):
        dupes = sorted({i for i in all_ids if all_ids.count(i) > 1})
        raise SplitError(f"case_id appears in multiple splits: {dupes[:5]}")

    # 2. every split case exists and is QA-passed
    for cid in all_ids:
        row = by_id.get(cid)
        if row is None:
            raise SplitError(f"split references unknown case_id {cid}")
        if not (row.get("status") == "solved" and row.get("qa_status") == "pass"):
            raise SplitError(f"split references non-passed case {cid} (status={row.get('status')})")

    # 3. counts match the deterministic allocation for the eligible population
    ok_rows = eligible_rows(rows)
    n_reserved = sum(1 for r in ok_rows if r["selection_group"] in TEST_GROUPS)
    counts = expected_counts(cfg, len(ok_rows), n_reserved)
    for name, expected in counts.items():
        if len(splits[name]) != expected:
            raise SplitError(f"split '{name}' has {len(splits[name])} cases, expected {expected}")

    # 4. unseen geometry families are test-only (family-level leakage guard)
    unseen = set(cfg.splits.unseen_geometry_families)
    train_fams = {by_id[c]["geometry_family"] for c in train}
    val_fams = {by_id[c]["geometry_family"] for c in val}
    leaked = unseen & (train_fams | val_fams)
    if leaked:
        raise SplitError(f"unseen geometry families leaked into train/val: {sorted(leaked)}")

    # 5. reserved selection groups are test-only
    for cid in train + val:
        if by_id[cid]["selection_group"] in TEST_GROUPS:
            raise SplitError(f"reserved test case {cid} leaked into train/val")

    # 6. test actually covers both OOD axes
    test_groups = {by_id[c]["selection_group"] for c in test}
    if SELECTION_TEST_UNSEEN not in test_groups:
        raise SplitError("test split contains no unseen-geometry-family cases")
    if SELECTION_TEST_HIGH_FLUX not in test_groups:
        raise SplitError("test split contains no reserved high-heat-flux cases")

    # 7. high-heat-flux band coverage in test (reserved top-20% band)
    q_lo = float(cfg.splits.high_heat_flux_lower_fraction)
    q_spec = cfg.dataset.parameters["heat_flux_w_m2"]
    q_threshold = q_spec.min + q_lo * (q_spec.max - q_spec.min)
    n_band = sum(1 for c in test if float(by_id[c]["heat_flux_w_m2"]) >= q_threshold)
    if n_band == 0:
        raise SplitError("test split has no cases inside the reserved high-heat-flux band")


def write_splits(splits: Mapping[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return path


def read_splits(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"splits file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("train", "val", "test"):
        if key not in data:
            raise ValueError(f"splits file missing '{key}' list")
    return data


__all__ = [
    "SplitError",
    "TEST_GROUPS",
    "eligible_rows",
    "expected_counts",
    "make_splits",
    "validate_splits",
    "write_splits",
    "read_splits",
]
