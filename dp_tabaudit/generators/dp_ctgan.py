"""DP-CTGAN wrapper around smartnoise-synth's snsynth.

Library: snsynth (smartnoise-synth) >= 1.0.8. The wrapper:
  1. Reads meta to classify columns as categorical vs continuous.
  2. Calls Synthesizer.create('dpctgan', epsilon=ε, epochs=K, batch_size=B)
     and .fit(df_train, categorical_columns=..., continuous_columns=...).
  3. .sample(n) returns a DataFrame matching the train schema.

Notes:
  * Our processed CSVs are already post-OHE for OULAD/UCI Adult etc. Each OHE
    binary column is declared as `categorical_columns` so smartnoise treats it
    as a 2-class discrete feature rather than continuous-in-[0,1].
  * smartnoise's DP accountant consumes the full epsilon during .fit(); we
    report the configured ε back via privacy_spent() (no per-epoch accounting
    is surfaced by the library).
"""
from __future__ import annotations
from typing import Any, ClassVar, Dict, List, Optional

import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator


def _classify_columns(
    df: pd.DataFrame, meta: Dict[str, Any], label_col: str,
) -> tuple[List[str], List[str]]:
    """Return (categorical_columns, continuous_columns) for snsynth.

    Trust meta when present; otherwise heuristic: a column is continuous if it
    has >10 distinct values AND its dtype is floating.
    """
    declared_num = list(meta.get("num_cols") or [])
    declared_cat = list(meta.get("cat_cols") or [])
    # Restrict to columns actually in df (post-OHE may rename categorical names
    # to prefix-joined columns; those are *not* in declared_cat).
    declared_num = [c for c in declared_num if c in df.columns]
    cat_explicit = [c for c in declared_cat if c in df.columns]

    cat_cols: List[str] = list(cat_explicit)
    cont_cols: List[str] = []
    # Honour meta["num_cols"] only when the column truly looks continuous in
    # the data. Binary-valued columns (e.g. sex, fbs, exang in heart disease)
    # are nominally numeric in meta but must be treated as categorical so the
    # snsynth MinMaxTransformer doesn't burn budget on bounds it can't find.
    for c in declared_num:
        n_uniq = df[c].nunique(dropna=True)
        if n_uniq <= 2:
            cat_cols.append(c)
        else:
            cont_cols.append(c)
    classified = set(cat_cols) | set(cont_cols) | {label_col}
    for c in df.columns:
        if c in classified:
            continue
        ser = df[c]
        n_uniq = ser.nunique(dropna=True)
        if n_uniq <= 2:
            cat_cols.append(c)  # OHE binary columns
        elif ser.dtype.kind in "iuf" and n_uniq > 10:
            cont_cols.append(c)
        else:
            cat_cols.append(c)
    # Label is categorical for classification tasks.
    if label_col not in cat_cols:
        cat_cols.append(label_col)
    cat_cols = sorted(set(cat_cols))
    cont_cols = sorted(set(cont_cols) - set(cat_cols))
    return cat_cols, cont_cols


@register_generator("dp_ctgan")
class DPCTGANGenerator(BaseGenerator):
    name: ClassVar[str] = "dp_ctgan"
    method_family: ClassVar[str] = "gan"

    def __init__(
        self,
        *,
        epochs: int = 100,
        batch_size: int = 500,
        iterations: Optional[int] = None,
        device: Optional[str] = None,
        **_: Any,
    ):
        super().__init__()
        self.epochs = int(iterations if iterations is not None else epochs)
        self.batch_size = batch_size
        self.device = device  # snsynth manages its own device internally
        # set in fit()
        self._synth = None
        self._label_col: str = ""
        self._all_cols: List[str] = []
        self._cat_cols: List[str] = []
        self._cont_cols: List[str] = []
        self._epsilon_target: float = float("nan")

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "DPCTGANGenerator":
        import torch
        import random
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        from snsynth import Synthesizer
        from snsynth.transform import (
            TableTransformer, MinMaxTransformer, ChainTransformer,
            LabelTransformer, OneHotEncoder,
        )

        self._label_col = str(meta.get("label_col") or meta.get("target_col") or "target")
        self._epsilon_target = float(epsilon)
        self._delta = float(delta)
        self._all_cols = list(df_train.columns)
        self._cat_cols, self._cont_cols = _classify_columns(
            df_train, meta, self._label_col,
        )
        # snsynth's opacus 0.14 needs batch_size <= n / 2 to keep sample_rate <= 0.5.
        # Cap it at min(configured, n//4) and round to an even number (DPCTGAN
        # asserts batch_size % 2 == 0).
        max_batch = max(2, (len(df_train) // 4) & ~1)
        effective_batch = min(self.batch_size, max_batch)
        if effective_batch % 2 != 0:
            effective_batch -= 1
        effective_batch = max(2, effective_batch)
        print(
            f"[DP-CTGAN] cat={len(self._cat_cols)} cont={len(self._cont_cols)} "
            f"epochs={self.epochs} batch={effective_batch} (cfg={self.batch_size}) "
            f"n={len(df_train)} eps={epsilon}"
        )

        # Build a TableTransformer with explicit per-column bounds for the
        # continuous features (computed from train_df) so the preprocessor
        # spends zero epsilon. This is a benchmark compromise — bounds are
        # technically training-set-derived — documented in privacy_spent().
        col_transformers: List[Any] = []
        for col in self._all_cols:
            if col in self._cont_cols:
                lo = float(df_train[col].min())
                hi = float(df_train[col].max())
                # Inflate by 1% to avoid clipping during sampling.
                pad = max(1e-6, 0.01 * max(abs(lo), abs(hi), 1.0))
                col_transformers.append(
                    MinMaxTransformer(lower=lo - pad, upper=hi + pad, epsilon=0.0)
                )
            else:
                # Categorical / OHE binary. ChainTransformer(LabelTransformer
                # + OneHotEncoder) is the smartnoise idiom for discrete cols.
                col_transformers.append(
                    ChainTransformer([LabelTransformer(nullable=False), OneHotEncoder()])
                )
        tt = TableTransformer(col_transformers)

        self._synth = Synthesizer.create(
            "dpctgan",
            epsilon=float(epsilon),
            epochs=self.epochs,
            batch_size=effective_batch,
        )
        self._synth.fit(
            df_train,
            transformer=tt,
            preprocessor_eps=0.0,
        )
        # snsynth dpctgan consumes the configured epsilon at fit time.
        self._actual_epsilon = float(epsilon)
        return self

    def sample(self, n: int) -> pd.DataFrame:
        if self._synth is None:
            raise RuntimeError("fit() must be called before sample().")
        out = self._synth.sample(n)
        if not isinstance(out, pd.DataFrame):
            out = pd.DataFrame(out, columns=self._all_cols)
        # Reorder + restrict to train schema so downstream attacks see the
        # same columns as in train.csv.
        missing = [c for c in self._all_cols if c not in out.columns]
        if missing:
            # smartnoise occasionally renames columns to plain strings — try
            # ordering by position rather than name.
            if len(out.columns) == len(self._all_cols):
                out = out.copy()
                out.columns = self._all_cols
            else:
                raise RuntimeError(
                    f"DP-CTGAN sample missing columns: {missing[:5]} (cols={list(out.columns)[:5]})"
                )
        # Coerce numerics to float to match the train.csv dtype layout.
        out = out[self._all_cols].copy()
        for c in self._cont_cols:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        for c in self._cat_cols:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        # Defensive CUDA release (opacus 0.14 has known CUDA-state quirks on
        # long fits; mirrors the Phase 5.6 dp_diffusion cleanup).
        try:
            import gc as _gc
            import torch as _torch
            for attr in ("_synth", "model", "_model", "engine", "_engine",
                         "optimizer", "_optimizer"):
                if hasattr(self, attr):
                    try:
                        delattr(self, attr)
                    except Exception:
                        pass
            if _torch.cuda.is_available():
                _torch.cuda.empty_cache()
            _gc.collect()
        except Exception as cleanup_err:
            print(f"[dp_ctgan] cleanup warning: {cleanup_err}")
        return out

    def privacy_spent(self) -> Dict[str, float]:
        return {
            "epsilon": float(self._actual_epsilon) if self._actual_epsilon is not None else float("nan"),
            "delta": float(self._delta) if self._delta is not None else float("nan"),
            "mechanism": "DP-SGD (Opacus via smartnoise-synth)",
            # Bounds for continuous columns were fixed at training-set min/max
            # with eps=0 inside MinMaxTransformer to keep the full ε for the GAN.
            # This is a benchmark compromise — the bounds technically leak.
            "bounds_source": "train_min_max (epsilon=0; documented compromise)",
        }
