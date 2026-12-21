#!/usr/bin/env python
"""Phase 3: independently re-run CFD QA from on-disk logs/VTK and enforce Gate 3.

Usage (spec/04-commands-and-skills.md):
    python scripts/validate_cfd_qa.py --manifest artifacts/dataset/manifest.csv

For every case that has CFD artifacts (status solved/failed with a cfd_qa.json or log),
this script re-parses the OpenFOAM solver log and VTK output, applies the configured QA
thresholds, updates ``<case>/cfd_qa.json`` and ``manifest.csv``, and writes the Gate 3
report.  Gate 3 requires >= 120 valid cases (target 250).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from heatnet.config import DEFAULT_CONFIG_PATH, load_config  # noqa: E402
from heatnet.manifest import read_manifest, update_manifest  # noqa: E402
from heatnet.qa import evaluate_case_qa  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate HeatNet CFD QA artifacts (Gate 3)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--manifest", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    manifest_path = Path(args.manifest) if args.manifest else cfg.paths.resolve("manifest", REPO_ROOT)
    rows = read_manifest(manifest_path)
    raw_root = cfg.paths.resolve("raw_openfoam", REPO_ROOT)

    updates: dict[str, dict[str, object]] = {}
    case_reports: list[dict[str, object]] = []
    valid_by_family: Counter[str] = Counter()
    valid_by_group: Counter[str] = Counter()
    failure_reasons: Counter[str] = Counter()
    valid_count = 0
    evaluated = 0

    for row in rows:
        cid = row["case_id"]
        case_dir = raw_root / cid
        qa_path = case_dir / "cfd_qa.json"
        has_cfd_state = row["status"] in ("solved", "failed") and (
            qa_path.exists() or (case_dir / f"log.{cfg.cfd.solver}").exists()
        )
        if not has_cfd_state:
            continue
        evaluated += 1
        existing: dict[str, object] = {}
        if qa_path.exists():
            try:
                loaded = json.loads(qa_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                existing = {}

        if existing.get("technical_error"):
            ok = False
            reason = str(existing.get("technical_error"))[:300]
            qa = dict(existing)
            qa["ok"] = False
            qa["failure_reason"] = reason
            qa["checks"] = dict(existing.get("checks") or {})
            qa["reasons"] = ["technical_error"]
        else:
            fresh = evaluate_case_qa(case_dir, cfg, row)
            qa = {
                **existing,
                **fresh,
                "case_id": cid,
                "geometry_family": row.get("geometry_family", ""),
                "config_hash": cfg.config_hash(),
                "validated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            qa["ok"] = bool(fresh.get("ok", False))
            ok = qa["ok"]
            if not ok:
                reason = str(qa.get("failure_reason") or ", ".join(qa.get("reasons", ())))[:300]
            if qa_path.parent.exists():
                qa_path.write_text(json.dumps(qa, indent=2), encoding="utf-8")

        if ok:
            valid_count += 1
            valid_by_family[row["geometry_family"]] += 1
            valid_by_group[row["selection_group"]] += 1
            updates[cid] = {
                "status": "solved",
                "qa_status": "pass",
                "failure_reason": "",
                "cfd_runtime_s": qa.get("cfd_runtime_s", row["cfd_runtime_s"]),
                "t_max_k": qa.get("t_max_k", row["t_max_k"]),
            }
            case_reports.append(
                {
                    "case_id": cid,
                    "ok": True,
                    "iterations": qa.get("iterations"),
                    "max_final_residual": qa.get("max_final_residual"),
                    "max_continuity_error": qa.get("max_continuity_error"),
                    "energy_balance_error": qa.get("energy_balance_error"),
                    "t_max_k": qa.get("t_max_k"),
                    "cfd_runtime_s": qa.get("cfd_runtime_s"),
                }
            )
        else:
            reason = str(
                qa.get("failure_reason")
                or existing.get("failure_reason")
                or ", ".join(qa.get("reasons", ()))
                or "QA failed"
            )[:300]
            failure_reasons[reason.split(":")[0].split(";")[0][:80]] += 1
            updates[cid] = {
                "status": "failed",
                "qa_status": "fail",
                "failure_reason": reason,
                "cfd_runtime_s": qa.get("cfd_runtime_s", row["cfd_runtime_s"]),
                "t_max_k": qa.get("t_max_k", row["t_max_k"]),
            }
            case_reports.append({"case_id": cid, "ok": False, "failure_reason": reason})

    if updates:
        update_manifest(manifest_path, updates)

    minimum = int(cfg.dataset.n_cases_fallback)
    target = int(cfg.dataset.n_cases)
    gate_pass = valid_count >= minimum
    target_reached = valid_count >= target
    report_path = cfg.paths.resolve("reports_dir", REPO_ROOT) / "cfd_batch_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "gate": "Gate 3 (Data): >= 120 valid cases (target 250) passing residual and energy-balance checks",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_hash": cfg.config_hash(),
        "manifest": str(manifest_path),
        "evaluated_cases": evaluated,
        "valid_cases": valid_count,
        "failed_cases": evaluated - valid_count,
        "fallback_minimum": minimum,
        "target_cases": target,
        "gate_pass": gate_pass,
        "target_reached": target_reached,
        "valid_by_geometry_family": dict(valid_by_family),
        "valid_by_selection_group": dict(valid_by_group),
        "failure_reason_counts": dict(failure_reasons),
        "cases": case_reports,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 72)
    print(
        f"Gate 3 (Data): {'PASS' if gate_pass else 'FAIL'} "
        f"({valid_count} valid; minimum {minimum}; target {target}"
        f"{' reached' if target_reached else ''})"
    )
    if failure_reasons:
        print("Top failure reasons:")
        for reason, count in failure_reasons.most_common(5):
            print(f"  {count:4d}  {reason}")
    print(f"Report: {report_path}")
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
