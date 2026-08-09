"""PATE-GAN wrapper around smartnoise-synth's snsynth.

Library: snsynth (smartnoise-synth) >= 1.0.8. PATE-GAN trains an ensemble of
teacher discriminators on disjoint partitions of the private data; a student
generator is trained against PATE-aggregated teacher votes with the privacy
budget consumed by the PATE mechanism (RDP-accounted by snsynth).

Hyperparameters of interest (snsynth defaults shown in parentheses):
  - teacher_iters (5): epochs per teacher per round.
  - student_iters (5): epochs of the student generator per round.
  - latent_dim (64): generator latent dim.
  - batch_size (64): per-teacher minibatch.

Privacy semantics: same opacus 0.x compatibility caveat as DP-CTGAN — both
share the same env constraint (cannot coexist with opacus 1.x dp_diffusion in
one Python interpreter; Phase 5 grid driver must subprocess-isolate).
"""
from __future__ import annotations
from typing import Any, ClassVar, Dict, List, Optional

import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator
from dp_tabaudit.generators.dp_ctgan import _classify_columns


@register_generator("pate_gan")
class PATEGANGenerator(BaseGenerator):
    name: ClassVar[str] = "pate_gan"
    method_family: ClassVar[str] = "gan_pate"

    def __init__(
        self,
        *,
        iterations: int = 100,
        epochs: Optional[int] = None,
        teacher_iters: int = 5,
        student_iters: int = 5,
        latent_dim: int = 64,
        batch_size: int = 64,
        device: Optional[str] = None,
        **_: Any,
    ):
        super().__init__()
        # PATE-GAN doesn't take an "epochs" arg directly; the iteration count
        # is teacher_iters * student_iters * outer_rounds, but snsynth does
        # bookkeeping internally. Accept iterations for symmetry with the
        # smoke harness — used here only for logging.
        self._iters_for_log = int(iterations if epochs is None else epochs)
        self.teacher_iters = int(teacher_iters)
        self.student_iters = int(student_iters)
        self.latent_dim = int(latent_dim)
        self.batch_size = int(batch_size)
        self.device = device  # snsynth manages device internally
        # set in fit()
        self._synth = None
        self._label_col: str = ""
        self._all_cols: List[str] = []
        self._cat_cols: List[str] = []
        self._cont_cols: List[str] = []

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "PATEGANGenerator":
        import torch
        import random
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        from snsynth import Synthesizer
        from snsynth.transform import (
            TableTransformer, MinMaxTransformer,
            ChainTransformer, LabelTransformer, OneHotEncoder,
        )

        self._label_col = str(meta.get("label_col") or meta.get("target_col") or "target")
        self._delta = float(delta)
        self._all_cols = list(df_train.columns)
        self._cat_cols, self._cont_cols = _classify_columns(
            df_train, meta, self._label_col,
        )
        # PATE-GAN partitions data across teachers; small effective batch.
        max_batch = max(2, (len(df_train) // 8) & ~1)
        effective_batch = min(self.batch_size, max_batch)
        if effective_batch % 2 != 0:
            effective_batch -= 1
        effective_batch = max(2, effective_batch)
        print(
            f"[PATE-GAN] cat={len(self._cat_cols)} cont={len(self._cont_cols)} "
            f"teacher_iters={self.teacher_iters} student_iters={self.student_iters} "
            f"batch={effective_batch} n={len(df_train)} eps={epsilon}"
        )

        col_transformers: List[Any] = []
        for col in self._all_cols:
            if col in self._cont_cols:
                lo = float(df_train[col].min())
                hi = float(df_train[col].max())
                pad = max(1e-6, 0.01 * max(abs(lo), abs(hi), 1.0))
                col_transformers.append(
                    MinMaxTransformer(lower=lo - pad, upper=hi + pad, epsilon=0.0)
                )
            else:
                col_transformers.append(
                    ChainTransformer([LabelTransformer(nullable=False), OneHotEncoder()])
                )
        tt = TableTransformer(col_transformers)

        self._synth = Synthesizer.create(
            "pategan",
            epsilon=float(epsilon),
            delta=float(delta),
            teacher_iters=self.teacher_iters,
            student_iters=self.student_iters,
            latent_dim=self.latent_dim,
            batch_size=effective_batch,
        )
        self._synth.fit(
            df_train,
            transformer=tt,
            preprocessor_eps=0.0,
        )
        self._actual_epsilon = float(epsilon)
        return self

    def sample(self, n: int) -> pd.DataFrame:
        if self._synth is None:
            raise RuntimeError("fit() must be called before sample().")
        out = self._synth.sample(n)
        if not isinstance(out, pd.DataFrame):
            out = pd.DataFrame(out, columns=self._all_cols)
        if list(out.columns) != self._all_cols and len(out.columns) == len(self._all_cols):
            out = out.copy()
            out.columns = self._all_cols
        out = out[self._all_cols].copy()
        for c in self._cont_cols + self._cat_cols:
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
            print(f"[pate_gan] cleanup warning: {cleanup_err}")
        return out

    def privacy_spent(self) -> Dict[str, float]:
        return {
            "epsilon": float(self._actual_epsilon) if self._actual_epsilon is not None else float("nan"),
            "delta": float(self._delta) if self._delta is not None else float("nan"),
            "mechanism": "PATE (teacher ensemble with noisy aggregation via smartnoise-synth)",
            "bounds_source": "train_min_max (epsilon=0; documented compromise)",
            "mechanism_params": {
                "teacher_iters": self.teacher_iters,
                "student_iters": self.student_iters,
                "latent_dim": self.latent_dim,
                "batch_size": self.batch_size,
            },
        }
