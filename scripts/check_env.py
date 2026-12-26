#!/usr/bin/env python
"""Gate 1 (Environment): verify the HeatNet toolchain before any science runs.

Checks
  1. Python version
  2. Required Python packages (present, importable, minimum version)
  3. configs/default.yaml loads and validates against the typed schema
  4. Artifact directories are writable
  5. OpenFOAM CLI responds cleanly (native binaries or the configured Docker image),
     and the configured multi-region CHT solver exists

Writes a JSON report to artifacts/reports/env_check.json and exits non-zero if
any required check fails.

Usage:
    python scripts/check_env.py [--config configs/default.yaml] [--skip-openfoam] [--no-write]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heatnet.config import DEFAULT_CONFIG_PATH, ProjectConfig, load_config  # noqa: E402
from heatnet.env import (  # noqa: E402
    FAIL,
    SKIP,
    WARN,
    CheckResult,
    artifact_dirs_writable,
    check_openfoam,
    check_packages,
    check_python,
    check_torch_accelerator,
    git_commit,
    platform_summary,
)

STATUS_ORDER = {"FAIL": 0, "WARN": 1, "SKIP": 2, "PASS": 3}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HeatNet Gate 1 environment check")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to YAML config")
    parser.add_argument("--skip-openfoam", action="store_true", help="skip the OpenFOAM probe (reported as SKIP)")
    parser.add_argument("--no-write", action="store_true", help="do not write artifacts/reports/env_check.json")
    parser.add_argument("--openfoam-timeout", type=int, default=180, help="seconds allowed for the OpenFOAM probe")
    return parser.parse_args(argv)


def print_table(checks: list[CheckResult]) -> None:
    width = max(len(c.name) for c in checks) + 2
    for c in checks:
        line = f"[{c.status}] {c.name:<{width}} {c.detail}"
        print(line)
        if c.hint and c.status in (FAIL, WARN):
            print(f"       {'':<{width}} -> {c.hint}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    checks: list[CheckResult] = []

    checks.append(check_python())
    checks.extend(check_packages())

    # Config validation (rule 1: config is the single source of truth).
    cfg: ProjectConfig | None = None
    try:
        cfg = load_config(args.config)
        checks.append(
            CheckResult(
                "config",
                "PASS",
                f"{Path(args.config)} valid; {len(cfg.dataset.parameters)} parameters; seed={cfg.seed}; "
                f"sha256={cfg.config_hash()[:12]}",
            )
        )
    except Exception as exc:  # noqa: BLE001
        checks.append(CheckResult("config", FAIL, f"{type(exc).__name__}: {exc}", "Fix configs/default.yaml against src/heatnet/config.py."))

    if cfg is not None:
        checks.extend(
            artifact_dirs_writable(
                {
                    "artifacts": cfg.paths.resolve("artifacts_dir", REPO_ROOT),
                    "dataset": cfg.paths.resolve("raw_openfoam", REPO_ROOT).parent,
                    "graphs": cfg.paths.resolve("graphs", REPO_ROOT),
                    "checkpoints": cfg.paths.resolve("checkpoints_dir", REPO_ROOT),
                    "baselines": cfg.paths.resolve("baselines_dir", REPO_ROOT),
                    "reports": cfg.paths.resolve("reports_dir", REPO_ROOT),
                }
            )
        )

        if args.skip_openfoam:
            checks.append(CheckResult("OpenFOAM", SKIP, "OpenFOAM probe skipped by --skip-openfoam"))
        elif cfg.cfd.backend == "synthetic":
            checks.append(
                CheckResult(
                    "OpenFOAM",
                    SKIP,
                    "cfd.backend=synthetic: built-in finite-volume solver selected; "
                    "Docker/OpenFOAM not required for this run — ground-truth runs: "
                    "scripts/openfoam_pilot.sh",
                )
            )
        else:
            checks.extend(check_openfoam(cfg.cfd.image, cfg.cfd.solver, timeout=args.openfoam_timeout))

    checks.append(check_torch_accelerator())

    failed = [c for c in checks if c.status == FAIL]
    gate1_pass = len(failed) == 0

    print("HeatNet - Gate 1 environment check")
    print(f"Repo: {REPO_ROOT}")
    print("-" * 72)
    print_table(checks)
    print("-" * 72)
    print(f"Gate 1: {'PASS' if gate1_pass else 'FAIL'} ({len(checks) - len(failed)}/{len(checks)} checks ok, {len(failed)} failed)")
    if failed:
        print("Failed checks:")
        for c in failed:
            print(f"  - {c.name}: {c.detail}" + (f" -> {c.hint}" if c.hint else ""))

    if not args.no_write and cfg is not None:
        report_path = cfg.paths.resolve("env_report", REPO_ROOT)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "gate": "Gate 1 (Env)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "passed": gate1_pass,
            "openfoam_skipped": bool(args.skip_openfoam),
            "config_path": str(args.config),
            "config_hash": cfg.config_hash(),
            "seed": cfg.seed,
            "git_commit": git_commit(REPO_ROOT),
            "platform": platform_summary(),
            "checks": [c.to_dict() for c in checks],
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report: {report_path}")

    return 0 if gate1_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
