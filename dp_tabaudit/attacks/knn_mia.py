"""KNN-MIA attack: members closer to synth than non-members → AUC > 0.5.

Adapted from scripts/run_knn_mia_eval.py:_knn_scores + compute_knn_mia_for_one.
RNG threading is fixed (per-call rng, no module-scope), B-only raise is removed.
"""
from __future__ import annotations
from typing import Any, ClassVar, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from dp_tabaudit.attacks.base import BaseAttack, worst_case_auc, empty_result
from dp_tabaudit.attacks.registry import register_attack, AttackResult
from dp_tabaudit.attacks._common import prepare_features, count_nonfinite
from dp_tabaudit.attacks._score_dump import dump as _dump_scores

MAX_SYNTH = 5000


def _knn_score_per_query(reference: np.ndarray, synth: np.ndarray, k: int) -> np.ndarray:
    """For each row in `reference`, mean distance to its k nearest neighbours in `synth`.

    Returns negated distance (higher score = closer to synth).
    """
    if reference.size == 0 or synth.size == 0:
        return np.empty((0,), dtype=np.float32)
    nn = NearestNeighbors(n_neighbors=min(k, synth.shape[0]), metric="euclidean")
    nn.fit(synth)
    dists, _ = nn.kneighbors(reference, return_distance=True)
    return -dists.mean(axis=1).astype(np.float32)


@register_attack("knn_mia")
class KNNMIAAttack(BaseAttack):
    name: ClassVar[str] = "knn_mia"

    def __init__(self, k: int = 5):
        self.k = k

    def run(
        self,
        *,
        synth_df: pd.DataFrame,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        meta: Dict[str, Any],
        seed: int,
    ) -> AttackResult:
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
        rng = np.random.default_rng(seed)
        label_col = meta.get("label_col") or meta.get("target_col") or "target"

        # Match population sizes — sample non-members down to members count.
        real_train = train_df.drop(columns=[label_col], errors="ignore")
        real_test = test_df.drop(columns=[label_col], errors="ignore")
        synth_features = synth_df.drop(columns=[label_col], errors="ignore")
        if len(real_test) == 0 or len(real_train) == 0:
            return empty_result("empty_train_or_test")

        n_members = len(real_train)
        n_nonmembers = min(len(real_test), n_members)
        non_idx = rng.choice(len(real_test), size=n_nonmembers, replace=False)
        real_test = real_test.iloc[non_idx]

        enc_train, enc_test, enc_synth = prepare_features(real_train, real_test, synth_features)
        if enc_train.shape[1] < 5:
            return empty_result("insufficient_feature_dim")
        if enc_synth.shape[0] > MAX_SYNTH:
            idx = rng.choice(enc_synth.shape[0], size=MAX_SYNTH, replace=False)
            enc_synth = enc_synth[idx]

        k = min(self.k, enc_synth.shape[0])
        scores_mem = _knn_score_per_query(enc_train, enc_synth, k=k)
        scores_non = _knn_score_per_query(enc_test, enc_synth, k=k)
        scores = np.concatenate([scores_mem, scores_non])
        labels = np.concatenate([np.ones_like(scores_mem), np.zeros_like(scores_non)])
        # Opt-in per-record dump (Phase 7). No-op unless AUDIT_DUMP_SCORES_DIR is set.
        _dump_scores("knn_mia", scores=scores, labels=labels,
                     k=int(k),
                     n_members=int(len(enc_train)),
                     n_nonmembers=int(len(enc_test)),
                     n_synth=int(enc_synth.shape[0]))
        auc = float(roc_auc_score(labels, scores))

        return {
            "advantage": abs(auc - 0.5),
            "auc": auc,
            "worst_case_auc": worst_case_auc(auc),
            "extra": {
                "k": int(k),
                "n_members": int(len(enc_train)),
                "n_nonmembers": int(len(enc_test)),
                "n_synth": int(enc_synth.shape[0]),
            },
        }
