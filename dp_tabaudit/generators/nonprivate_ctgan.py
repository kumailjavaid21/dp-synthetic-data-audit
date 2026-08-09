"""Non-private CTGAN wrapper — Rung 2a of Phase 10B ladder.

Uses the standalone `ctgan` package (no DP). Trained for the same number of
epochs as our dp_ctgan (100) so the ONLY structural difference is the
absence of noise + gradient clipping. Records epsilon=inf.
"""
from __future__ import annotations
from typing import Any, Dict, ClassVar, List, Optional
import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator


def _pick_categorical_cols(df: pd.DataFrame, meta: Dict[str, Any],
                            label_col: str) -> List[str]:
    """Same convention as dp_ctgan: OHE binary + declared cat + <=2 unique."""
    declared_cat = [c for c in (meta.get("cat_cols") or []) if c in df.columns]
    declared_num = [c for c in (meta.get("num_cols") or []) if c in df.columns]
    cat = set(declared_cat)
    for c in declared_num:
        if df[c].nunique(dropna=True) <= 2:
            cat.add(c)
    classified = cat | set(declared_num) | {label_col}
    for c in df.columns:
        if c in classified: continue
        ser = df[c]
        n_uniq = ser.nunique(dropna=True)
        if n_uniq <= 2:
            cat.add(c)
        elif ser.dtype.kind in "iuf" and n_uniq > 10:
            pass  # continuous
        else:
            cat.add(c)
    if label_col in df.columns:
        cat.add(label_col)
    return sorted(cat)


@register_generator("nonprivate_ctgan")
class NonPrivateCTGANGenerator(BaseGenerator):
    name: ClassVar[str] = "nonprivate_ctgan"
    method_family: ClassVar[str] = "nonprivate_gan"

    def __init__(self, *, epochs: int = 100, batch_size: int = 500,
                  **_: Any):
        super().__init__()
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self._synth: Optional[Any] = None
        self._all_cols: List[str] = []

    def fit(self, df_train: pd.DataFrame, *, meta: Dict[str, Any],
             epsilon: float, delta: float, seed: int
             ) -> "NonPrivateCTGANGenerator":
        import torch, random
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        from ctgan import CTGAN

        self._all_cols = list(df_train.columns)
        label_col = str(meta.get("label_col") or meta.get("target_col") or "target")
        cat_cols = _pick_categorical_cols(df_train, meta, label_col)
        # Ensure batch_size divides 10 (ctgan's pac constraint) and <= n.
        eff_batch = min(self.batch_size, max(10, (len(df_train) // 4)))
        eff_batch = (eff_batch // 10) * 10
        eff_batch = max(10, eff_batch)
        print(f"[NP-CTGAN] cat={len(cat_cols)}/{len(self._all_cols)} "
              f"epochs={self.epochs} batch={eff_batch} n={len(df_train)}")

        self._synth = CTGAN(epochs=self.epochs, batch_size=eff_batch, verbose=False)
        self._synth.fit(df_train, discrete_columns=cat_cols)
        self._actual_epsilon = float("inf")
        self._delta = float(delta) if delta is not None else 0.0
        return self

    def sample(self, n: int) -> pd.DataFrame:
        out = self._synth.sample(int(n))
        # Preserve column order
        return out[self._all_cols].reset_index(drop=True)

    def privacy_spent(self) -> Dict[str, float]:
        return {"epsilon": float("inf"), "delta": float(self._delta or 0.0)}
