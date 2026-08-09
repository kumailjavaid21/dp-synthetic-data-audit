"""Base generator class."""
from __future__ import annotations
from typing import Dict, Any, ClassVar, Optional
import pandas as pd


class BaseGenerator:
    name: ClassVar[str]
    method_family: ClassVar[str]

    def __init__(self, **kwargs):
        self._fit_kwargs: Dict[str, Any] = {}
        self._actual_epsilon: float | None = None
        self._delta: float | None = None

    @property
    def max_supported_features(self) -> Optional[int]:
        """Soft cap on input feature dimension. None = no cap (the generator
        scales fine). Generators that degrade past a dimension (e.g. PrivBayes)
        override this; the grid driver and the generator's own fit() use it to
        decide whether to feature-select.
        """
        return None

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "BaseGenerator":
        raise NotImplementedError

    def sample(self, n: int) -> pd.DataFrame:
        raise NotImplementedError

    def privacy_spent(self) -> Dict[str, float]:
        return {
            "epsilon": float(self._actual_epsilon) if self._actual_epsilon is not None else float("nan"),
            "delta": float(self._delta) if self._delta is not None else float("nan"),
        }
