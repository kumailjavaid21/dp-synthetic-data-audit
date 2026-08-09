"""DPDiffusionGenerator — wraps the existing DPTabularDDPM + train_dp_loop +
ddim_sample stack behind the Generator interface.

Delegates training to `run_train_dp_diffusion.train_dp_loop` and model
construction to `src.dp_diffusion.DPTabularDDPM`. Does NOT reimplement DP-SGD.

Supports two conditioning modes (driven by `meta['cond_mode']`):
    - 'per_class': train one DPTabularDDPM per class (used for OULAD)
    - 'joint':     train one DPTabularDDPM on X augmented with y as the last
                   feature, then round to recover labels at sample time
                   (used for UCI Dropout)

The mode and label column come from meta — there are no dataset-letter
branches.
"""
from __future__ import annotations
import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.utils.data as data_utils

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator

# Bring the existing DP-Diffusion code into scope. The orchestrator uses
# sys.path.insert for src/ so we mirror that.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dp_diffusion import DPTabularDDPM  # noqa: E402 (path adjusted above)
# train_dp_loop + compute_stats + normalize + denormalize + resolve_dp_batch_size
# + _allocate_counts live in the orchestrator module.
import run_train_dp_diffusion as _orch  # noqa: E402


@register_generator("dp_diffusion")
class DPDiffusionGenerator(BaseGenerator):
    name: ClassVar[str] = "dp_diffusion"
    method_family: ClassVar[str] = "diffusion"

    def __init__(
        self,
        *,
        hidden: int = 512,
        n_layers: int = 3,
        T: int = 1000,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 512,
        q_max: float = 0.10,
        sampling_steps: int = 50,
        device: Optional[str] = None,
        **_: Any,
    ):
        super().__init__()
        self.hidden = hidden
        self.n_layers = n_layers
        self.T = T
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.q_max = q_max
        self.sampling_steps = sampling_steps
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Set in fit()
        self._cond_mode: str = ""
        self._label_col: str = ""
        self._feature_cols: List[str] = []
        self._n_classes: int = 0
        self._class_counts: Optional[np.ndarray] = None
        # per_class storage
        self._per_class_models: Dict[int, torch.nn.Module] = {}
        self._per_class_stats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        # joint storage
        self._joint_model: Optional[torch.nn.Module] = None
        self._joint_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._joint_has_label: bool = False
        # privacy bookkeeping
        self._eps_per_class: List[float] = []

    # ---------- internal helpers ----------

    def _seed_everything(self, seed: int) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _split_xy(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        feature_cols = [c for c in df.columns if c != self._label_col]
        X = df[feature_cols].astype(np.float32).to_numpy()
        y = df[self._label_col].astype(np.int64).to_numpy()
        return X, y, feature_cols

    def _train_one_block(
        self,
        X_block: np.ndarray,
        epsilon: float,
        delta: float,
    ) -> Tuple[torch.nn.Module, Tuple[np.ndarray, np.ndarray], float]:
        """Normalize, build loader+model, run train_dp_loop, return (model, (mu,std), eps_spent)."""
        mu, std = _orch.compute_stats(X_block)
        Xn = _orch.normalize(X_block, mu, std).astype(np.float32)

        requested_bsz = (
            min(self.batch_size, 256) if epsilon < 0.5 else self.batch_size
        )
        batch_size, q_used = _orch.resolve_dp_batch_size(
            requested_bsz, Xn.shape[0], q_max=self.q_max
        )
        print(
            f"[DP-Diff] N={Xn.shape[0]} batch={batch_size} q={q_used:.4f} "
            f"epochs={self.epochs} eps_target={epsilon}"
        )

        dataset = data_utils.TensorDataset(torch.from_numpy(Xn))
        loader = data_utils.DataLoader(
            dataset, batch_size=batch_size, shuffle=True, drop_last=True
        )

        model = DPTabularDDPM(
            dim=Xn.shape[1],
            T=self.T,
            hidden=self.hidden,
            n_layers=self.n_layers,
            epsilon=epsilon,
            delta=delta,
            max_grad_norm=1.0,
            cond_dim=0,
            cfg_dropout_prob=0.0,
        ).to(self.device)

        eps_spent = _orch.train_dp_loop(
            model,
            loader,
            self.epochs,
            self.lr,
            self.device,
            public_loader=None,
            dp_adaptive_clip="off",
            class_cond=False,
            n_classes=0,
            clip_state={},
            enable_dp=True,
        )
        return model, (mu, std), float(eps_spent if eps_spent is not None else float("nan"))

    @staticmethod
    def _unwrap(model: torch.nn.Module) -> torch.nn.Module:
        return model._module if hasattr(model, "_module") else model

    # ---------- public API ----------

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "DPDiffusionGenerator":
        self._seed_everything(seed)

        self._cond_mode = str(meta.get("cond_mode", "per_class"))
        self._label_col = str(meta.get("label_col") or meta.get("target_col") or "target")
        self._n_classes = int(meta.get("n_classes", 0) or 0)
        self._delta = float(delta)

        if self._label_col not in df_train.columns:
            raise ValueError(
                f"label_col {self._label_col!r} not in df_train (cols: {list(df_train.columns)[:5]}...)"
            )

        X, y, self._feature_cols = self._split_xy(df_train)
        if self._n_classes <= 0:
            self._n_classes = int(len(np.unique(y)))
        self._class_counts = np.bincount(y, minlength=self._n_classes)

        t0 = time.time()
        if self._cond_mode == "per_class":
            for c in range(self._n_classes):
                X_c = X[y == c]
                if X_c.shape[0] < 2:
                    print(f"[DP-Diff] class={c} skipped (n={X_c.shape[0]})")
                    continue
                print(f"[DP-Diff] training class={c} n={X_c.shape[0]}")
                model_c, stats_c, eps_c = self._train_one_block(X_c, epsilon, delta)
                self._per_class_models[c] = model_c
                self._per_class_stats[c] = stats_c
                self._eps_per_class.append(eps_c)
            self._actual_epsilon = max(self._eps_per_class) if self._eps_per_class else float("nan")
        elif self._cond_mode == "joint":
            # Joint label injection: augment X with y as final column.
            X_aug = np.column_stack([X, y.astype(np.float32)]).astype(np.float32)
            self._joint_has_label = True
            model_j, stats_j, eps_j = self._train_one_block(X_aug, epsilon, delta)
            self._joint_model = model_j
            self._joint_stats = stats_j
            self._actual_epsilon = eps_j
        else:
            raise ValueError(
                f"Unsupported cond_mode {self._cond_mode!r}; expected 'per_class' or 'joint'."
            )

        elapsed = time.time() - t0
        print(f"[DP-Diff] fit done in {elapsed:.1f}s eps_spent={self._actual_epsilon:.4f}")
        return self

    def sample(self, n: int) -> pd.DataFrame:
        if self._cond_mode == "per_class":
            df = self._sample_per_class(n)
        elif self._cond_mode == "joint":
            df = self._sample_joint(n)
        else:
            raise RuntimeError("fit() must be called before sample().")
        # Explicit CUDA release at cell exit — without this, per-class models
        # (one DPTabularDDPM + opacus state per class) can leak GPU memory into
        # the next grid cell and cause a silent CUDA-OOM crash.
        try:
            import gc
            if self._joint_model is not None:
                del self._joint_model
                self._joint_model = None
            if self._per_class_models:
                self._per_class_models.clear()
            torch.cuda.empty_cache()
            gc.collect()
        except Exception as e:
            print(f"[dp_diffusion] cleanup warning: {e}")
        return df

    def _sample_per_class(self, n: int) -> pd.DataFrame:
        if not self._per_class_models:
            raise RuntimeError("No per-class models — fit() must run first.")
        synth_counts = _orch._allocate_counts(n, self._class_counts.astype(int))
        blocks = []
        labels = []
        for c, model in self._per_class_models.items():
            n_c = int(synth_counts[c])
            if n_c <= 0:
                continue
            mu, std = self._per_class_stats[c]
            sample_model = self._unwrap(model)
            sample_model.eval()
            with torch.no_grad():
                z = sample_model.ddim_sample(
                    n=n_c, device=self.device, steps=self.sampling_steps, eta=0.0
                ).cpu().numpy()
            Xs_c = _orch.denormalize(z, mu, std).astype(np.float32)
            blocks.append(Xs_c)
            labels.append(np.full(n_c, c, dtype=np.int64))
        Xs = np.vstack(blocks)
        ys = np.concatenate(labels)
        df = pd.DataFrame(Xs, columns=self._feature_cols)
        df[self._label_col] = ys
        return df

    def _sample_joint(self, n: int) -> pd.DataFrame:
        if self._joint_model is None or self._joint_stats is None:
            raise RuntimeError("No joint model — fit() must run first.")
        mu, std = self._joint_stats
        sample_model = self._unwrap(self._joint_model)
        sample_model.eval()
        with torch.no_grad():
            z = sample_model.ddim_sample(
                n=n, device=self.device, steps=self.sampling_steps, eta=0.0
            ).cpu().numpy()
        Xs_aug = _orch.denormalize(z, mu, std).astype(np.float32)
        if self._joint_has_label:
            Xs_feat = Xs_aug[:, : len(self._feature_cols)]
            y_raw = Xs_aug[:, -1]
            ys = np.clip(np.round(y_raw), 0, self._n_classes - 1).astype(np.int64)
        else:
            Xs_feat = Xs_aug
            ys = np.zeros(n, dtype=np.int64)
        df = pd.DataFrame(Xs_feat, columns=self._feature_cols)
        df[self._label_col] = ys
        return df

    def privacy_spent(self) -> Dict[str, float]:
        return {
            "epsilon": float(self._actual_epsilon) if self._actual_epsilon is not None else float("nan"),
            "delta": float(self._delta) if self._delta is not None else float("nan"),
        }


# ---------- CLI smoke entry point ----------

def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="oulad")
    ap.add_argument("--epsilon", type=float, default=3.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n", type=int, default=None, help="Number of synth rows (default: len(train))")
    args = ap.parse_args()

    from dp_tabaudit.datasets import get_dataset

    ds = get_dataset(args.dataset)
    df_tr = ds.load_train()
    meta = dict(ds.meta())
    meta.setdefault("label_col", ds.label_col)
    gen = DPDiffusionGenerator(epochs=args.epochs)
    gen.fit(df_tr, meta=meta, epsilon=args.epsilon, delta=args.delta, seed=args.seed)
    n = args.n or len(df_tr)
    synth = gen.sample(n)
    print(f"[smoke] synth shape: {synth.shape}")
    print(f"[smoke] privacy_spent: {gen.privacy_spent()}")
    print(f"[smoke] label value_counts:\n{synth[ds.label_col].value_counts().to_dict()}")


if __name__ == "__main__":
    _cli()
