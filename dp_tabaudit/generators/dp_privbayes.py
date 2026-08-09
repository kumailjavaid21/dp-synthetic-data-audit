"""DP-PrivBayes wrapper around DataSynthesizer.

Library: DataSynthesizer (PrivBayes implementation, pure-epsilon DP via the
Laplace mechanism). No opacus dependency, so this module loads in any env.

Pipeline:
  1. Classify columns (categorical vs continuous) via the same _classify_columns
     helper used by DP-CTGAN.
  2. Write train_df to a temp CSV; describer reads it and learns a Bayesian
     network of degree k under (epsilon, delta=0) DP.
  3. DataGenerator samples n rows from the network description.

Phase 4f layers feature selection on top to handle high-dim datasets (>50 OHE
features) gracefully.
"""
from __future__ import annotations
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional

import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator
from dp_tabaudit.generators.dp_ctgan import _classify_columns


@register_generator("dp_privbayes")
class DPPrivBayesGenerator(BaseGenerator):
    name: ClassVar[str] = "dp_privbayes"
    method_family: ClassVar[str] = "bayesian"

    # Phase 4f: feature-selection guard. Tunable via meta["dp_privbayes_max_features"].
    DEFAULT_MAX_FEATURES: ClassVar[int] = 50

    @property
    def max_supported_features(self) -> int:
        """PrivBayes BN structure learning is O(d^2) in mutual information;
        empirically ~36 min at d=49. Default cap 50; override per-dataset via
        meta['dp_privbayes_max_features'] or the constructor.
        """
        return int(getattr(self, "_max_features_override", None) or self.DEFAULT_MAX_FEATURES)

    def __init__(
        self,
        *,
        k: int = 2,
        histogram_bins: int = 20,
        max_features: Optional[int] = None,
        iterations: Optional[int] = None,
        epochs: Optional[int] = None,
        **_: Any,
    ):
        super().__init__()
        self.k = int(k)
        self.histogram_bins = int(histogram_bins)
        self._max_features_override = max_features
        # PrivBayes is not iterative; iterations/epochs args are ignored.
        self._iters_for_log = int(iterations or epochs or 0)
        # set in fit()
        self._description_path: Optional[Path] = None
        self._tempdir: Optional[tempfile.TemporaryDirectory] = None
        self._label_col: str = ""
        self._all_cols: List[str] = []
        self._cat_cols: List[str] = []
        self._cont_cols: List[str] = []
        self._kept_cols: List[str] = []
        self._dropped_cols: List[str] = []
        self._marginal_cache: Dict[str, np.ndarray] = {}
        # sanitized->original column-name map (DataSynthesizer eval()s filter
        # strings built from column names, so they must be Python-safe).
        self._col_mapping: Dict[str, str] = {}

    # ---- column-name sanitization ----

    @staticmethod
    def _sanitize_columns(df: pd.DataFrame):
        """Return (sanitized_df, mapping) where mapping[sanitized]=original.

        DataSynthesizer.generate_encoded_dataset builds a filter string and
        eval()s it; raw names with apostrophes/parens/leading-digit-words
        (e.g. uci_dropout's "Father's occupation",
        "Curricular units 2nd sem (grade)") break Python parsing. We rename to
        Python-identifier-safe columns for the round-trip and restore after.
        """
        new_cols: List[str] = []
        mapping: Dict[str, str] = {}
        seen: set = set()
        for c in df.columns:
            s = re.sub(r"['()\[\]/\\{}]", "_", str(c))
            s = re.sub(r"[^A-Za-z0-9_]", "_", s)
            if s and s[0].isdigit():
                s = "f_" + s
            if not s:
                s = "col"
            base = s
            i = 1
            while s in seen:
                s = f"{base}_{i}"
                i += 1
            seen.add(s)
            new_cols.append(s)
            mapping[s] = c
        sanitized = df.copy()
        sanitized.columns = new_cols
        return sanitized, mapping

    # ---- feature-selection helper ----

    def _select_features(
        self,
        df: pd.DataFrame,
        meta: Dict[str, Any],
        rng: np.random.Generator,
    ) -> List[str]:
        # Precedence: constructor override > meta key > class default.
        if self._max_features_override is not None:
            max_features = int(self._max_features_override)
        else:
            max_features = int(
                meta.get("dp_privbayes_max_features", self.DEFAULT_MAX_FEATURES)
            )
        candidate_cols = [c for c in df.columns if c != self._label_col]
        if len(candidate_cols) <= max_features:
            return candidate_cols + [self._label_col]
        # Rank by marginal entropy (label always kept). Computed from training
        # data — flagged in privacy_spent() as a documented compromise. A
        # privacy-clean version would use exponential mechanism on entropy.
        entropies = []
        for c in candidate_cols:
            v = df[c].to_numpy()
            if df[c].dtype.kind in "iu":
                vals, counts = np.unique(v, return_counts=True)
            else:
                # bin to 20 buckets for entropy estimation only
                vals, counts = np.unique(
                    np.digitize(v, np.linspace(v.min(), v.max(), 20)),
                    return_counts=True,
                )
            p = counts / counts.sum()
            h = float(-np.sum(p * np.log(p + 1e-12)))
            entropies.append((c, h))
        entropies.sort(key=lambda kv: -kv[1])
        kept = [c for c, _ in entropies[:max_features]] + [self._label_col]
        return kept

    def _build_marginal_cache(self, df: pd.DataFrame, dropped: List[str]) -> None:
        """Store per-column distributions so we can sample dropped columns
        independently when generating synth rows.
        """
        for c in dropped:
            vals = df[c].to_numpy()
            self._marginal_cache[c] = vals

    # ---- public API ----

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "DPPrivBayesGenerator":
        from DataSynthesizer.DataDescriber import DataDescriber

        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        # Preserve the ORIGINAL schema for the user-facing output, then run the
        # whole DataSynthesizer round-trip on sanitized column names.
        self._all_cols = list(df_train.columns)
        orig_label = str(meta.get("label_col") or meta.get("target_col") or "target")
        df_train, mapping = self._sanitize_columns(df_train)
        self._col_mapping = mapping  # sanitized -> original
        inv = {v: k for k, v in mapping.items()}  # original -> sanitized
        # Translate meta column references into sanitized space so the
        # classification / feature-selection helpers match.
        meta = dict(meta)
        for key in ("num_cols", "cat_cols", "sensitive_cols",
                    "feature_names", "ohe_feature_names"):
            if isinstance(meta.get(key), list):
                meta[key] = [inv.get(c, c) for c in meta[key]]
        for key in ("label_col", "target_col"):
            if meta.get(key) is not None:
                meta[key] = inv.get(meta[key], meta[key])
        self._label_col = inv.get(orig_label, orig_label)

        self._delta = 0.0  # PrivBayes is pure-eps DP; report delta=0
        self._cat_cols, self._cont_cols = _classify_columns(
            df_train, meta, self._label_col,
        )

        # ---- Phase 4f: feature selection ----
        self._kept_cols = self._select_features(df_train, meta, rng)
        self._dropped_cols = [c for c in df_train.columns if c not in self._kept_cols]
        if self._dropped_cols:
            self._build_marginal_cache(df_train, self._dropped_cols)
        print(
            f"[DP-PrivBayes] k={self.k}  bins={self.histogram_bins}  "
            f"kept={len(self._kept_cols)}/{len(df_train.columns)}  "
            f"dropped={len(self._dropped_cols)}  eps={epsilon}"
        )

        df_fit = df_train[self._kept_cols].copy()
        # DataDescriber wants a CSV path.
        self._tempdir = tempfile.TemporaryDirectory(prefix="dp_privbayes_")
        td = Path(self._tempdir.name)
        train_csv = td / "train.csv"
        self._description_path = td / "description.json"
        df_fit.to_csv(train_csv, index=False)

        # categorical hints: anything not in kept-continuous is categorical.
        kept_cont = [c for c in self._cont_cols if c in self._kept_cols]
        attribute_to_is_categorical = {c: (c not in kept_cont) for c in self._kept_cols}

        describer = DataDescriber(
            histogram_bins=self.histogram_bins,
            category_threshold=20,
        )
        describer.describe_dataset_in_correlated_attribute_mode(
            dataset_file=str(train_csv),
            k=self.k,
            epsilon=float(epsilon),
            attribute_to_is_categorical=attribute_to_is_categorical,
            seed=seed,
        )
        describer.save_dataset_description_to_file(str(self._description_path))
        self._actual_epsilon = float(epsilon)
        return self

    def sample(self, n: int) -> pd.DataFrame:
        from DataSynthesizer.DataGenerator import DataGenerator

        if self._description_path is None:
            raise RuntimeError("fit() must be called before sample().")
        gen = DataGenerator()
        gen.generate_dataset_in_correlated_attribute_mode(
            n=n, description_file=str(self._description_path),
        )
        out = gen.synthetic_dataset.copy()
        # Force kept-column dtypes to numeric for downstream attacks.
        for c in self._kept_cols:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
        # Fill dropped columns from marginal cache (Phase 4f baseline). Build
        # them all at once to avoid DataFrame fragmentation.
        if self._dropped_cols:
            rng = np.random.default_rng(0)  # deterministic given the seed-set fit
            dropped_data = {}
            for c in self._dropped_cols:
                cache = self._marginal_cache.get(c)
                if cache is None:
                    dropped_data[c] = np.zeros(len(out))
                else:
                    idx = rng.integers(0, len(cache), size=len(out))
                    dropped_data[c] = cache[idx]
            out = pd.concat(
                [out.reset_index(drop=True), pd.DataFrame(dropped_data)], axis=1
            )
        # Restore original (non-sanitized) column names, then reorder to the
        # original train schema for a user-facing output that matches exactly.
        if self._col_mapping:
            out = out.rename(columns=self._col_mapping)
        return out[self._all_cols].copy()

    def privacy_spent(self) -> Dict[str, Any]:
        ps: Dict[str, Any] = {
            "epsilon": float(self._actual_epsilon) if self._actual_epsilon is not None else float("nan"),
            "delta": 0.0,
            "mechanism": "Laplace (pure-epsilon DP via DataSynthesizer PrivBayes)",
        }
        if self._dropped_cols:
            ps["dimension_reduced"] = True
            ps["kept_features"] = list(self._kept_cols)
            ps["dropped_features"] = list(self._dropped_cols)
            ps["dropped_strategy"] = "marginal_sampling_from_train (non-DP baseline)"
        return ps
