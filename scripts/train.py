#!/usr/bin/env python3
"""Phase 5/6 CLI: train a HeatNet experiment.

Examples
--------
    python scripts/train.py --experiment heatnet_full
    python scripts/train.py --experiment heatnet_data_only --max-epochs 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from heatnet.config import load_config  # noqa: E402
from heatnet.trainer import Trainer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a HeatNet experiment")
    parser.add_argument("--config", default=None, help="path to configs/default.yaml")
    parser.add_argument("--experiment", required=True,
                        choices=["heatnet_full", "heatnet_data_only"])
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"],
                        help="default: training.device from the config")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="cap epochs (smoke tests / budget-limited runs)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    trainer = Trainer(cfg, args.experiment, device=args.device)
    summary = trainer.fit(max_epochs=args.max_epochs)

    print("-" * 72)
    for key in ("experiment", "epochs_run", "best_epoch", "val_rel_l2",
                "wall_seconds", "n_parameters", "checkpoint"):
        print(f"{key:>20}: {summary[key]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
