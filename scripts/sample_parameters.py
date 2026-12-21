#!/usr/bin/env python
"""Phase 2: Latin Hypercube sampling of design configurations -> manifest.csv.

Usage:
    python scripts/sample_parameters.py --config configs/default.yaml --n-cases 250

Writes artifacts/dataset/manifest.csv (path from config) with status=sampled.
Deterministic for a fixed config (seed=config.seed, config hash recorded).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heatnet.config import DEFAULT_CONFIG_PATH, REQUIRED_PARAMETERS, load_config  # noqa: E402
from heatnet.manifest import write_manifest  # noqa: E402
from heatnet.sampling import manifest_rows, planned_group_counts, sample_cases  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample HeatNet design configurations (LHS + feasibility filter)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to YAML config")
    parser.add_argument("--n-cases", type=int, default=None, help="override dataset.n_cases (e.g. 120 fallback)")
    parser.add_argument("--output", default=None, help="manifest output path (default: config paths.manifest)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    n_total = args.n_cases if args.n_cases is not None else cfg.dataset.n_cases
    if n_total < 2:
        print("error: --n-cases must be >= 2")
        return 2

    cases = sample_cases(cfg, n_cases=n_total)
    rows = manifest_rows(cases, cfg)
    output = Path(args.output) if args.output else cfg.paths.resolve("manifest", REPO_ROOT)
    write_manifest(rows, output)

    planned = planned_group_counts(cfg, n_total)
    by_group = Counter(c.selection_group for c in cases)
    by_family = Counter(c.family for c in cases)
    pilots = [c.case_id for c in cases if c.is_pilot]

    print(f"HeatNet parameter sampling (seed={cfg.seed})")
    print(f"Config : {Path(args.config)}  sha256={cfg.config_hash()[:12]}")
    print(f"Manifest: {output}")
    print(f"Cases  : {len(cases)} (target={cfg.dataset.n_cases}, fallback={cfg.dataset.n_cases_fallback})")
    print("-" * 72)
    print("selection_group          planned  sampled")
    for group in ("main", "test_unseen_family", "test_high_heat_flux"):
        print(f"{group:<24} {planned.get(group, 0):>7}  {by_group.get(group, 0):>7}")
    print("-" * 72)
    print("geometry_family          sampled")
    for family, count in sorted(by_family.items()):
        print(f"{family:<24} {count:>7}")
    print("-" * 72)
    print(f"Pilot corner cases ({len(pilots)}): {', '.join(pilots)}")

    # Compact parameter summary.
    print("-" * 72)
    print(f"{'parameter':<22}{'min':>12}{'max':>12}")
    for name in REQUIRED_PARAMETERS:
        values = [c.parameters[name] for c in cases]
        print(f"{name:<22}{min(values):>12.4f}{max(values):>12.4f}")

    if len(cases) != n_total:
        print(f"error: produced {len(cases)} cases, expected {n_total}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
