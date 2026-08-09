"""Non-private independent-marginal sampler — Rung 2b of Phase 10B ladder.

Samples each column independently from its empirical distribution in the real
training data. Destroys all joint structure BUT reproduces every column's
marginal exactly (up to sampling noise). No privacy mechanism — records
epsilon=inf.

This is the naive non-private analog of a marginal-based method: what leakage
would be observed without noise but also without any joint modelling. Together
with dp_aim / mst it lets the paper distinguish the mechanism-family floor
from the mechanism-family choice.
"""
from __future__ import annotations
from typing import Any, Dict, ClassVar
import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator


@register_generator("nonprivate_marginal")
class NonPrivateMarginalGenerator(BaseGenerator):
    name: ClassVar[str] = "nonprivate_marginal"
    method_family: ClassVar[str] = "nonprivate_marginal"

    def fit(self, df_train: pd.DataFrame, *, meta: Dict[str, Any],
             epsilon: float, delta: float, seed: int
             ) -> "NonPrivateMarginalGenerator":
        self._train = df_train.copy()
        self._seed = int(seed)
        self._actual_epsilon = float("inf")
        self._delta = float(delta) if delta is not None else 0.0
        return self

    def sample(self, n: int) -> pd.DataFrame:
        rng = np.random.default_rng(self._seed)
        out = {}
        for c in self._train.columns:
            col = self._train[c].to_numpy()
            idx = rng.integers(0, len(col), size=n)
            out[c] = col[idx]
        return pd.DataFrame(out)

    def privacy_spent(self) -> Dict[str, float]:
        return {"epsilon": float("inf"), "delta": float(self._delta or 0.0)}
