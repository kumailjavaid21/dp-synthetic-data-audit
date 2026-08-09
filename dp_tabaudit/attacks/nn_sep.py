"""NN-sep: median k-NN distance between real and synth (no AUC, continuous metric).

Wraps audits/privacy_audits.py:compute_nnsep_metrics. Dataset-agnostic by
construction. Returns advantage/auc as None and exposes the numeric NN-distance
medians in `extra`.
"""
from __future__ import annotations
from typing import Any, ClassVar, Dict
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make audits/ importable without changing CWD.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from audits.privacy_audits import compute_nnsep_metrics  # noqa: E402

from dp_tabaudit.attacks.base import BaseAttack, empty_result
from dp_tabaudit.attacks.registry import register_attack, AttackResult
from dp_tabaudit.attacks._common import drop_leaky_cols, count_nonfinite


@register_attack("nn_sep")
class NNSepAttack(BaseAttack):
    name: ClassVar[str] = "nn_sep"

    def run(
        self,
        *,
        synth_df: pd.DataFrame,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        meta: Dict[str, Any],
        seed: int,
    ) -> AttackResult:
        # Phase 5.5: verification showed compute_nnsep_metrics' nan_to_num
        # still overflows sklearn distance math on hard +/-inf synth, so guard
        # here too for consistency with the other four attacks.
        n_nonfinite = count_nonfinite(synth_df)
        if n_nonfinite > 0:
            return {
                "advantage": None, "auc": None, "worst_case_auc": None,
                "extra": {
                    "skipped": "nonfinite_synth",
                    "n_nonfinite_values": int(n_nonfinite),
                    "n_synth_rows": int(len(synth_df)),
                },
            }
        label_col = meta.get("label_col") or meta.get("target_col") or "target"
        rt = drop_leaky_cols(train_df.drop(columns=[label_col], errors="ignore"))
        syn = drop_leaky_cols(synth_df.drop(columns=[label_col], errors="ignore"), ref_df=rt)
        common = sorted(set(rt.columns) & set(syn.columns))
        if not common:
            return empty_result("no common feature columns")
        rt = rt[common]; syn = syn[common]
        combined = pd.concat([rt, syn], axis=0, ignore_index=True)
        combined = pd.get_dummies(combined, drop_first=False).astype(np.float32)
        n_tr = len(rt)
        X_real = combined.iloc[:n_tr].to_numpy()
        X_synth = combined.iloc[n_tr:].to_numpy()
        if X_real.shape[1] < 1 or X_synth.shape[0] < 1:
            return empty_result("insufficient features or rows")
        metrics = compute_nnsep_metrics(X_real, X_synth)
        return {
            "advantage": None,
            "auc": None,
            "worst_case_auc": None,
            "extra": {
                "nnsep_k1_raw": metrics.get("nnsep_k1_raw"),
                "nnsep_k1_log10": metrics.get("nnsep_k1_log10"),
                "nnsep_k5mean_raw": metrics.get("nnsep_k5mean_raw"),
                "nnsep_k5mean_log10": metrics.get("nnsep_k5mean_log10"),
                "n_real": int(X_real.shape[0]),
                "n_synth": int(X_synth.shape[0]),
            },
        }
