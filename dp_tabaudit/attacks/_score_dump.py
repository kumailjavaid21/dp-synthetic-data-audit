"""Opt-in per-record score / label dump for the 4 attacks.

Enabled by setting AUDIT_DUMP_SCORES_DIR to a directory path. Each attack
calls `dump(attack_name, **arrays)` right after it computes the per-example
scores / labels arrays that currently feed into `roc_auc_score`. The arrays
go to <AUDIT_DUMP_SCORES_DIR>/attack_scores_<attack_name>.npz.

The behavior is a strict no-op when the env var is unset, so production
attack runs (grid orchestrator, direct run_cell.py) are byte-identical to
before this module existed. Phase 7 rescoring pipelines set the env var to
capture the arrays without modifying anything else about the attack.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any

import numpy as np


def get_dump_dir() -> Path | None:
    """Return the per-cell dump directory if AUDIT_DUMP_SCORES_DIR is set, else None."""
    d = os.environ.get("AUDIT_DUMP_SCORES_DIR")
    return Path(d) if d else None


def dump(attack_name: str, **arrays: Any) -> None:
    """Persist per-record arrays for the named attack. No-op if unset.

    Callers pass numpy arrays or scalars via keyword arguments. Non-array
    values are wrapped for consistent .npz storage; array dtypes are
    preserved.
    """
    d = get_dump_dir()
    if d is None:
        return
    d.mkdir(parents=True, exist_ok=True)
    payload = {}
    for k, v in arrays.items():
        if isinstance(v, np.ndarray):
            payload[k] = v
        elif isinstance(v, (list, tuple)):
            payload[k] = np.asarray(v)
        else:
            payload[k] = np.asarray(v)
    np.savez(d / f"attack_scores_{attack_name}.npz", **payload)
