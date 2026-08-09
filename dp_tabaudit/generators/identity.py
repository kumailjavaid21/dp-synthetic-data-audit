"""Identity release generator — synth == real training data.

Rung 1 of the Phase 10B leakage ladder: the maximum-possible-leakage
reference. If our attack suite cannot detect leakage here, the pipeline is
broken and the ~0 epsilon-hat findings elsewhere are meaningless.

Not differentially private (privacy_spent returns eps=inf). Never pool with
the DP grid's ε-slope analyses.
"""
from __future__ import annotations
from typing import Any, Dict, ClassVar
import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator


@register_generator("identity")
class IdentityGenerator(BaseGenerator):
    name: ClassVar[str] = "identity"
    method_family: ClassVar[str] = "nonprivate_identity"

    def fit(self, df_train: pd.DataFrame, *, meta: Dict[str, Any],
             epsilon: float, delta: float, seed: int) -> "IdentityGenerator":
        self._train = df_train.copy()
        self._actual_epsilon = float("inf")
        self._delta = float(delta) if delta is not None else 0.0
        return self

    def sample(self, n: int) -> pd.DataFrame:
        if n <= len(self._train):
            rng = np.random.default_rng(0)
            idx = rng.choice(len(self._train), size=n, replace=False)
            return self._train.iloc[idx].reset_index(drop=True)
        # If n > len(train) we return the whole train with resampling to fill.
        rng = np.random.default_rng(0)
        idx = rng.choice(len(self._train), size=n, replace=True)
        return self._train.iloc[idx].reset_index(drop=True)

    def privacy_spent(self) -> Dict[str, float]:
        return {"epsilon": float("inf"), "delta": float(self._delta or 0.0)}
