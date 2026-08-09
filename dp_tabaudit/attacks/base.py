"""Base attack class."""
from __future__ import annotations
from typing import ClassVar, Dict, Any
import pandas as pd

from dp_tabaudit.attacks.registry import AttackResult


class BaseAttack:
    name: ClassVar[str]

    def run(
        self,
        *,
        synth_df: pd.DataFrame,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        meta: Dict[str, Any],
        seed: int,
    ) -> AttackResult:
        raise NotImplementedError


def empty_result(reason: str = "skipped") -> AttackResult:
    """Use for attacks that legitimately cannot run on a given dataset."""
    return {
        "advantage": None,
        "auc": None,
        "worst_case_auc": None,
        "extra": {"skipped": reason},
    }


def worst_case_auc(auc: float) -> float:
    """Symmetric worst-case AUC: max(auc, 1-auc)."""
    return max(float(auc), 1.0 - float(auc))
