"""Learning-MIA: extract 7 attack features per query (nn1, nn5_mean, nn10_mean,
log_KDE, Mahalanobis, centroid_dist, radius_density) and train a gradient
boosted classifier to discriminate members from non-members.

Adapted from scripts/run_learning_mia_eval.py. Threads seed into PCA/KMeans.
"""
from __future__ import annotations
import warnings
from typing import Any, ClassVar, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from dp_tabaudit.attacks.base import BaseAttack, worst_case_auc, empty_result
from dp_tabaudit.attacks.registry import register_attack, AttackResult
from dp_tabaudit.attacks._common import prepare_features, count_nonfinite
from dp_tabaudit.attacks._score_dump import dump as _dump_scores

MAX_SYNTH = 5000
MAX_QUERIES_PER_CLASS = 5000

FEATURE_NAMES = [
    "nn1_dist", "nn5_mean_dist", "nn10_mean_dist", "log_kde_density",
    "mahalanobis", "centroid_dist", "radius_density",
]


def _compute_attack_features(
    X_query: np.ndarray,
    X_synth: np.ndarray,
    *,
    seed: int,
    radius: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    n_q, d = X_query.shape
    n_s = X_synth.shape[0]
    k_max = min(10, n_s)
    nn = NearestNeighbors(n_neighbors=k_max, algorithm="auto", metric="euclidean").fit(X_synth)
    dists, _ = nn.kneighbors(X_query)
    f1 = dists[:, 0]
    f2 = dists[:, : min(5, k_max)].mean(axis=1)
    f3 = dists[:, : min(10, k_max)].mean(axis=1)

    kde_input_synth = X_synth
    kde_input_query = X_query
    if d > 50:
        n_pca = min(50, X_synth.shape[1] - 1, X_synth.shape[0] - 1)
        pca = PCA(n_components=n_pca, random_state=seed).fit(X_synth)
        kde_input_synth = pca.transform(X_synth)
        kde_input_query = pca.transform(X_query)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kde = gaussian_kde(kde_input_synth.T)
            f4 = kde.logpdf(kde_input_query.T).astype(np.float32)
    except (np.linalg.LinAlgError, ValueError):
        f4 = np.full(n_q, np.nan, dtype=np.float32)

    mu = X_synth.mean(axis=0)
    cov = np.cov(X_synth, rowvar=False) + 1e-3 * np.eye(d)
    try:
        cov_inv = np.linalg.inv(cov)
        diff = X_query - mu
        f5 = np.sqrt(np.einsum("ij,jk,ik->i", diff, cov_inv, diff)).astype(np.float32)
    except np.linalg.LinAlgError:
        f5 = np.full(n_q, np.nan, dtype=np.float32)

    n_clusters = min(10, n_s)
    km = KMeans(n_clusters=n_clusters, n_init=5, random_state=seed).fit(X_synth)
    f6 = cdist(X_query, km.cluster_centers_).min(axis=1).astype(np.float32)

    if radius is None:
        radius = float(np.median(f1))
    if radius <= 0:
        radius = float(np.percentile(f1[f1 > 0], 50)) if np.any(f1 > 0) else 1e-6
    nn_r = NearestNeighbors(radius=radius, algorithm="auto", metric="euclidean").fit(X_synth)
    counts = nn_r.radius_neighbors(X_query, return_distance=False)
    f7 = np.array([len(c) for c in counts], dtype=np.float32) / float(n_s)

    feats = np.column_stack([f1, f2, f3, f4, f5, f6, f7]).astype(np.float32)
    return feats, float(radius)


def _impute_nan(arr: np.ndarray) -> np.ndarray:
    if not np.any(np.isnan(arr)):
        return arr
    out = arr.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        if np.any(np.isnan(col)):
            mu = np.nanmean(col)
            if np.isnan(mu):
                mu = 0.0
            col[np.isnan(col)] = mu
            out[:, j] = col
    return out


@register_attack("learning_mia")
class LearningMIAAttack(BaseAttack):
    name: ClassVar[str] = "learning_mia"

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
        real_train = train_df.drop(columns=[label_col], errors="ignore")
        real_test = test_df.drop(columns=[label_col], errors="ignore")
        synth_features = synth_df.drop(columns=[label_col], errors="ignore")

        n_mem = min(len(real_train), MAX_QUERIES_PER_CLASS)
        n_non = min(len(real_test), MAX_QUERIES_PER_CLASS, n_mem)
        n_mem = min(n_mem, n_non)
        if n_mem == 0 or n_non == 0:
            return empty_result("empty member or non-member set")
        mem_idx = rng.choice(len(real_train), size=n_mem, replace=False)
        non_idx = rng.choice(len(real_test), size=n_non, replace=False)
        real_train = real_train.iloc[mem_idx].reset_index(drop=True)
        real_test = real_test.iloc[non_idx].reset_index(drop=True)

        enc_train, enc_test, enc_synth = prepare_features(real_train, real_test, synth_features)
        if enc_train.shape[1] < 5:
            return empty_result("insufficient_feature_dim")
        if enc_synth.shape[0] > MAX_SYNTH:
            sub = rng.choice(enc_synth.shape[0], size=MAX_SYNTH, replace=False)
            enc_synth = enc_synth[sub]

        feat_mem, radius = _compute_attack_features(enc_train, enc_synth, seed=seed)
        feat_non, _ = _compute_attack_features(enc_test, enc_synth, seed=seed, radius=radius)
        X_attack = np.vstack([feat_mem, feat_non])
        y_attack = np.concatenate([np.ones(len(feat_mem)), np.zeros(len(feat_non))])
        X_attack = _impute_nan(X_attack)

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_attack, y_attack, test_size=0.5, stratify=y_attack, random_state=seed
        )
        clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)
        clf.fit(X_tr, y_tr)
        y_score = clf.predict_proba(X_te)[:, 1]
        # Opt-in per-record dump (Phase 7). No-op unless AUDIT_DUMP_SCORES_DIR is set.
        # The scores/labels here are on the classifier's TEST fold (the one the
        # reported AUC is computed on), not the raw (feat_mem, feat_non) pair.
        _dump_scores("learning_mia", scores=y_score, labels=y_te.astype(np.int64),
                     n_members=int(len(feat_mem)),
                     n_nonmembers=int(len(feat_non)),
                     attack_train_size=int(len(X_tr)),
                     attack_test_size=int(len(X_te)))
        auc = float(roc_auc_score(y_te, y_score))

        importances = clf.feature_importances_.tolist()
        order = sorted(range(len(FEATURE_NAMES)), key=lambda i: importances[i], reverse=True)
        top1 = FEATURE_NAMES[order[0]] if order else None
        top2 = FEATURE_NAMES[order[1]] if len(order) > 1 else None

        return {
            "advantage": abs(auc - 0.5),
            "auc": auc,
            "worst_case_auc": worst_case_auc(auc),
            "extra": {
                "n_members": int(len(feat_mem)),
                "n_non_members": int(len(feat_non)),
                "attack_train_size": int(len(X_tr)),
                "attack_test_size": int(len(X_te)),
                "top_feature_1": top1,
                "top_feature_2": top2,
                "feature_importances": dict(zip(FEATURE_NAMES, importances)),
            },
        }
