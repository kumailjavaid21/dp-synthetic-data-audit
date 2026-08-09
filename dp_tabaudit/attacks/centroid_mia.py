"""Centroid-MIA attack: score each synth point by -distance to its class centroid;
discriminate synth points whose nearest real neighbour is a member vs a non-member.

Extracted from archive/legacy_orchestrators/run_dataset_c_improved_pipeline.py:315
compute_centroid_mia_adv. Dataset-agnostic: takes the label column from meta and
uses train_df as members, test_df as non-members.
"""
from __future__ import annotations
from typing import Any, ClassVar, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from dp_tabaudit.attacks.base import BaseAttack, worst_case_auc, empty_result
from dp_tabaudit.attacks.registry import register_attack, AttackResult
from dp_tabaudit.attacks._common import drop_leaky_cols, count_nonfinite
from dp_tabaudit.attacks._score_dump import dump as _dump_scores


@register_attack("centroid_mia")
class CentroidMIAAttack(BaseAttack):
    name: ClassVar[str] = "centroid_mia"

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
        label_col = meta.get("label_col") or meta.get("target_col") or "target"
        if label_col not in synth_df.columns:
            return empty_result(f"synth missing label_col {label_col!r}")

        y_train = train_df[label_col].astype(np.int64).to_numpy()
        y_test = test_df[label_col].astype(np.int64).to_numpy()
        y_synth = synth_df[label_col].astype(np.int64).to_numpy()

        # Joint OHE + scale fit on train only.
        rt = drop_leaky_cols(train_df.drop(columns=[label_col], errors="ignore"))
        rtest = drop_leaky_cols(test_df.drop(columns=[label_col], errors="ignore"), ref_df=rt)
        syn = drop_leaky_cols(synth_df.drop(columns=[label_col], errors="ignore"), ref_df=rt)
        common = sorted(set(rt.columns) & set(rtest.columns) & set(syn.columns))
        if not common:
            return empty_result("no common feature columns")
        rt = rt[common]; rtest = rtest[common]; syn = syn[common]

        combined = pd.concat([rt, rtest, syn], axis=0, ignore_index=True)
        combined = pd.get_dummies(combined, drop_first=False).astype(np.float32)
        n_tr, n_te = len(rt), len(rtest)
        x_members = combined.iloc[:n_tr].to_numpy()
        x_nonmembers = combined.iloc[n_tr : n_tr + n_te].to_numpy()
        x_syn = combined.iloc[n_tr + n_te :].to_numpy()

        scaler = StandardScaler()
        x_members = scaler.fit_transform(x_members)
        x_nonmembers = scaler.transform(x_nonmembers)
        x_syn = scaler.transform(x_syn)

        # Class centroids from members; score each synth row by -dist to its-class centroid.
        centroids: Dict[int, np.ndarray] = {}
        for c in sorted(np.unique(y_train)):
            sel = y_train == c
            if np.any(sel):
                centroids[int(c)] = x_members[sel].mean(axis=0)
        global_centroid = x_members.mean(axis=0)
        scores = np.zeros(len(x_syn), dtype=np.float64)
        for i in range(len(x_syn)):
            c = int(y_synth[i])
            centroid = centroids.get(c, global_centroid)
            scores[i] = -float(np.linalg.norm(x_syn[i] - centroid))

        # Per-synth label: which side (member=1 / non-member=0) is the nearest real point?
        x_ref = np.vstack([x_members, x_nonmembers])
        y_ref = np.concatenate(
            [np.ones(len(x_members), dtype=np.int64), np.zeros(len(x_nonmembers), dtype=np.int64)]
        )
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nn.fit(x_ref)
        _, idx = nn.kneighbors(x_syn, return_distance=True)
        member_like = y_ref[idx[:, 0]]

        if len(np.unique(member_like)) < 2:
            return empty_result("only one class in nearest-real labels")
        # Opt-in per-record dump (Phase 7). No-op unless AUDIT_DUMP_SCORES_DIR is set.
        _dump_scores("centroid_mia", scores=scores, labels=member_like,
                     n_members=int(len(x_members)),
                     n_nonmembers=int(len(x_nonmembers)),
                     n_synth=int(len(x_syn)),
                     n_centroids=int(len(centroids)))
        auc = float(roc_auc_score(member_like, scores))
        return {
            "advantage": abs(auc - 0.5),
            "auc": auc,
            "worst_case_auc": worst_case_auc(auc),
            "extra": {
                "n_members": int(len(x_members)),
                "n_nonmembers": int(len(x_nonmembers)),
                "n_synth": int(len(x_syn)),
                "n_centroids": int(len(centroids)),
                # When AUC < 0.5 the score direction is inverted relative to
                # member-likeness — synth points whose nearest real neighbour
                # is a non-member are *closer* to their class centroid than
                # member-side synth points. Worth flagging because it indicates
                # the centroid signal is unstable on this dataset (the
                # advantage |AUC-0.5| stays valid).
                "auc_flipped": bool(auc < 0.5),
            },
        }
