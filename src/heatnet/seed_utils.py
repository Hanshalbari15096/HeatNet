"""Deterministic seeding helpers (spec: seed determinism rule)."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED, deterministic: bool = True) -> int:
    """Fix seeds for python ``random``, ``numpy`` and ``torch`` (incl. CUDA)."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:  # pragma: no cover - older torch
            pass
    return seed


def make_generator(seed: int = DEFAULT_SEED) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(seed))
    return g


__all__ = ["set_seed", "make_generator", "DEFAULT_SEED"]
