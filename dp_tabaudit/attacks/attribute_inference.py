"""Attribute-Inference attack: train a classifier on D_synth to predict a
sensitive attribute given the rest of the row; measure the gap to a real-data
attacker.

Adapted from scripts/run_attribute_inference_eval.py. The B-only gate is
removed; sensitive columns come from `meta["sensitive_cols"]`. If meta has no
sensitive columns the attack returns an empty result.

Sensitive cols can be:
  * Direct column names (e.g. "Gender") for non-OHE datasets.
  * OHE prefixes (e.g. "disability") that match a one-hot group whose member
    columns start with that prefix + "_".

Aggregates results across all sensitive attributes by averaging the
attacker_balacc_gap (real - synth) and reporting the max attacker_balacc
on the synth side as a representative leakage signal.
"""
from __future__ import annotations
from typing import Any, ClassVar, Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from dp_tabaudit.attacks.base import BaseAttack, worst_case_auc, empty_result
from dp_tabaudit.attacks._common import count_nonfinite
from dp_tabaudit.attacks.registry import register_attack, AttackResult
from dp_tabaudit.attacks._score_dump import dump as _dump_scores

_DEGENERATE_SIGNALS = (
    "single class",
    "1 class",
    "one class",
    "minimum of 2 classes",
    "at least 2 classes",
    "must have at least 2 classes",
    "number of classes has to be greater",
    "constant",
    "degenerate",
    "needs samples of at least 2 classes",
    "zero weights",
)


def _is_degenerate_clf_error(ve: Exception) -> bool:
    """True when a sklearn ValueError indicates the synth target collapsed to
    a single/constant class (degenerate classifier fit), as opposed to a
    genuine bug we should propagate.
    """
    msg = str(ve).lower()
    return any(sig in msg for sig in _DEGENERATE_SIGNALS)


def _resolve_sensitive_group(df: pd.DataFrame, spec: str) -> Optional[List[str]]:
    """Return the list of column names for a sensitive attribute.

    Handles three cases:
      1. spec is a direct column → ["spec"]
      2. spec is an OHE prefix; we find all "spec_*" columns
      3. nothing matches → None
    """
    if spec in df.columns:
        return [spec]
    matches = [c for c in df.columns if str(c).startswith(spec + "_")]
    return matches or None


def _bucket_numeric(
    df: pd.DataFrame, col: str, edges: List[float]
) -> Optional[np.ndarray]:
    """Bin a numeric column using `edges` (right-exclusive). Returns int labels
    in [0, len(edges)-2], or None if column missing.
    """
    if col not in df.columns:
        return None
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy()
    # np.digitize with right=False puts values in [edges[i], edges[i+1]).
    bins = np.clip(np.digitize(arr, edges, right=False) - 1, 0, len(edges) - 2)
    return bins.astype(np.int64)


def _bucket_categorical(
    df: pd.DataFrame, col: str, categories: List[str], other_label: str = "Other"
) -> Optional[np.ndarray]:
    """Map a string-valued categorical column to a small label set defined by
    `categories`; everything not in the list goes to `other_label`.
    """
    if col not in df.columns:
        return None
    vals = df[col].astype(str)
    mapped = vals.where(vals.isin(categories), other_label)
    label_space = list(categories) + [other_label]
    return pd.Categorical(mapped, categories=label_space).codes.astype(np.int64)


def _ohe_group_to_label(df: pd.DataFrame, group_cols: List[str]) -> Optional[np.ndarray]:
    if len(group_cols) == 1:
        # direct categorical column
        col = df[group_cols[0]]
        return pd.Categorical(col).codes.astype(np.int64)
    present = [c for c in group_cols if c in df.columns]
    if not present:
        return None
    sub = df[present].astype(np.float32).to_numpy()
    return sub.argmax(axis=1).astype(np.int64)


def _attack_bucketed_attribute(
    synth_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: str,
    bucket_spec: Any,
    seed: int,
    *,
    max_classes: int = 10,
) -> Dict[str, Any]:
    """Bucket a continuous-or-categorical sensitive attribute, then fit
    real- and synth-side attackers as in _attack_one_attribute.

    bucket_spec forms:
      * list of edges  → numeric binning
      * {"edges": [...]} → numeric binning
      * {"categories": [...], "other_label": "..."} → categorical consolidation
    """
    # Resolve the bucket spec.
    edges: Optional[List[float]] = None
    categories: Optional[List[str]] = None
    other_label = "Other"
    if isinstance(bucket_spec, list):
        edges = list(bucket_spec)
    elif isinstance(bucket_spec, dict):
        if "edges" in bucket_spec:
            edges = list(bucket_spec["edges"])
        if "categories" in bucket_spec:
            categories = list(bucket_spec["categories"])
            other_label = bucket_spec.get("other_label", "Other")

    # Find the column to bucket. For numeric edges, spec must be a direct
    # column. For categorical consolidation, spec must also be a direct column
    # (the *pre-OHE* name) — but our processed CSVs are post-OHE, so the
    # categorical path requires that the raw column survived in the dataset
    # (rare). Fall back to resolving the OHE prefix and assuming the highest-
    # frequency category is implied by which OHE column is 1.
    if edges is not None:
        y_train = _bucket_numeric(train_df, spec, edges)
        y_test = _bucket_numeric(test_df, spec, edges)
        y_synth = _bucket_numeric(synth_df, spec, edges)
        if y_train is None or y_test is None or y_synth is None:
            return {"skipped": "column missing for numeric bucketing"}
        feature_cols = [c for c in train_df.columns if c != spec]
    elif categories is not None:
        if spec in train_df.columns and train_df[spec].dtype == object:
            # raw categorical column available
            y_train = _bucket_categorical(train_df, spec, categories, other_label)
            y_test = _bucket_categorical(test_df, spec, categories, other_label)
            y_synth = _bucket_categorical(synth_df, spec, categories, other_label)
            feature_cols = [c for c in train_df.columns if c != spec]
        else:
            # OHE prefix path: pick the OHE column with the largest 1-share as
            # the row's label, then map to bucketed categories.
            ohe_cols = _resolve_sensitive_group(train_df, spec)
            if not ohe_cols:
                return {"skipped": f"OHE prefix {spec!r} not found"}

            def _row_label(df_: pd.DataFrame) -> np.ndarray:
                sub = df_[ohe_cols].astype(np.float32).to_numpy()
                idx = sub.argmax(axis=1)
                names = np.array(ohe_cols)
                row_names = names[idx]
                # Strip the spec_ prefix so we get the raw category name.
                prefix = spec + "_"
                row_cats = np.array([
                    s[len(prefix):] if isinstance(s, str) and s.startswith(prefix) else s
                    for s in row_names
                ])
                label_space = list(categories) + [other_label]
                mapped = np.where(
                    np.isin(row_cats, np.array(categories)),
                    row_cats, other_label,
                )
                return pd.Categorical(mapped, categories=label_space).codes.astype(np.int64)

            y_train = _row_label(train_df)
            y_test = _row_label(test_df)
            y_synth = _row_label(synth_df)
            feature_cols = [c for c in train_df.columns if c not in ohe_cols]
    else:
        return {"skipped": "bucket_spec lacks edges or categories"}

    n_classes_seen = len(np.unique(np.concatenate([y_train, y_test, y_synth])))
    if n_classes_seen > max_classes:
        return {
            "skipped": f"bucketed n_classes={n_classes_seen} > max_classes={max_classes}",
            "n_classes": int(n_classes_seen),
        }

    # Keep only feature columns present in all three frames; drop other label
    # columns to avoid leakage.
    feature_cols = [c for c in feature_cols if c in synth_df.columns and c in test_df.columns]
    feature_cols = [c for c in feature_cols if str(c).lower() not in {"target", "target_bin", "label", "y"}]

    X_train = train_df[feature_cols].astype(np.float32).to_numpy()
    X_test = test_df[feature_cols].astype(np.float32).to_numpy()
    X_synth = synth_df[feature_cols].astype(np.float32).to_numpy()

    real_clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)
    try:
        real_clf.fit(X_train, y_train)
        real_balacc = float(balanced_accuracy_score(y_test, real_clf.predict(X_test)))
    except ValueError as ve:
        if _is_degenerate_clf_error(ve):
            return {"error": "degenerate_synth_for_classifier",
                    "skipped": "degenerate_synth_for_classifier",
                    "detail": "real-attacker fit degenerate: " + str(ve)[:160]}
        raise

    if X_synth.shape[0] > 20000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X_synth.shape[0], size=20000, replace=False)
        X_synth = X_synth[idx]
        y_synth = y_synth[idx]

    synth_clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)
    try:
        synth_clf.fit(X_synth, y_synth)
        synth_balacc = float(balanced_accuracy_score(y_test, synth_clf.predict(X_test)))
    except ValueError as ve:
        if _is_degenerate_clf_error(ve):
            return {"skipped": "degenerate_synth_for_classifier",
                    "error": str(ve)[:200]}
        raise

    out: Dict[str, Any] = {
        "n_test": int(len(y_test)),
        "n_classes": int(n_classes_seen),
        "bucketed": True,
        "real_attacker_balacc": real_balacc,
        "synth_attacker_balacc": synth_balacc,
        "attacker_balacc_gap": real_balacc - synth_balacc,
        "_y_test_arr": y_test.astype(np.int64),
        "_y_synth_pred_arr": synth_clf.predict(X_test).astype(np.int64),
    }
    if n_classes_seen == 2:
        try:
            score_synth = synth_clf.predict_proba(X_test)[:, 1]
            out["synth_attacker_auc"] = float(roc_auc_score(y_test, score_synth))
            out["_synth_attacker_score_arr"] = score_synth.astype(np.float32)
        except Exception:
            pass
    return out


def _attack_one_attribute(
    synth_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_cols: List[str],
    seed: int,
) -> Dict[str, Any]:
    feature_cols = [c for c in train_df.columns if c not in group_cols]
    feature_cols = [c for c in feature_cols if c in synth_df.columns and c in test_df.columns]
    # Drop labels too (target/target_bin) — they're a free signal otherwise.
    feature_cols = [c for c in feature_cols if str(c).lower() not in {"target", "target_bin", "label", "y"}]

    y_train = _ohe_group_to_label(train_df, group_cols)
    y_test = _ohe_group_to_label(test_df, group_cols)
    y_synth = _ohe_group_to_label(synth_df, group_cols)
    if y_train is None or y_test is None or y_synth is None:
        return {"error": "could_not_form_label"}

    X_train = train_df[feature_cols].astype(np.float32).to_numpy()
    X_test = test_df[feature_cols].astype(np.float32).to_numpy()
    X_synth = synth_df[feature_cols].astype(np.float32).to_numpy()

    real_clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)
    try:
        real_clf.fit(X_train, y_train)
        real_balacc = float(balanced_accuracy_score(y_test, real_clf.predict(X_test)))
    except ValueError as ve:
        if _is_degenerate_clf_error(ve):
            return {"error": "degenerate_synth_for_classifier",
                    "skipped": "degenerate_synth_for_classifier",
                    "detail": "real-attacker fit degenerate: " + str(ve)[:160]}
        raise

    if X_synth.shape[0] > 20000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X_synth.shape[0], size=20000, replace=False)
        X_synth = X_synth[idx]
        y_synth = y_synth[idx]

    synth_clf = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=seed)
    try:
        synth_clf.fit(X_synth, y_synth)
        synth_balacc = float(balanced_accuracy_score(y_test, synth_clf.predict(X_test)))
    except ValueError as ve:
        if _is_degenerate_clf_error(ve):
            return {"error": "degenerate_synth_for_classifier",
                    "skipped": "degenerate_synth_for_classifier",
                    "detail": str(ve)[:200]}
        raise

    classes = np.unique(np.concatenate([y_train, y_test, y_synth]))
    is_binary = len(classes) == 2

    out = {
        "n_test": int(len(y_test)),
        "n_classes": int(len(classes)),
        "real_attacker_balacc": real_balacc,
        "synth_attacker_balacc": synth_balacc,
        "attacker_balacc_gap": real_balacc - synth_balacc,
        # Per-record arrays for Phase-7 score-dump path (stripped from the
        # final attack_results extra_json before return; used only when
        # AUDIT_DUMP_SCORES_DIR is set).
        "_y_test_arr": y_test.astype(np.int64),
        "_y_synth_pred_arr": synth_clf.predict(X_test).astype(np.int64),
    }
    if is_binary:
        try:
            score_synth = synth_clf.predict_proba(X_test)[:, 1]
            out["synth_attacker_auc"] = float(roc_auc_score(y_test, score_synth))
            out["_synth_attacker_score_arr"] = score_synth.astype(np.float32)
        except Exception:
            pass
    return out


@register_attack("attribute_inference")
class AttributeInferenceAttack(BaseAttack):
    name: ClassVar[str] = "attribute_inference"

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
        sensitive: List[str] = list(meta.get("sensitive_cols") or [])
        if not sensitive:
            return empty_result("no sensitive_cols in meta")

        per_attribute: Dict[str, Any] = {}
        gaps: List[float] = []
        synth_balaccs: List[float] = []
        synth_aucs: List[float] = []
        max_classes = int(meta.get("attribute_inference_max_classes", 10))
        buckets: Dict[str, Any] = meta.get("sensitive_buckets") or {}
        for spec in sensitive:
            bucket_spec = buckets.get(spec) if isinstance(buckets, dict) else None
            if bucket_spec is not None:
                # Bucketed path: build (y_train, y_test, y_synth) from the
                # bucket spec without touching the OHE group. The bucketed
                # attribute becomes a temporary column on each DataFrame.
                bres = _attack_bucketed_attribute(
                    synth_df, train_df, test_df, spec, bucket_spec, seed,
                    max_classes=max_classes,
                )
                if "skipped" in bres or "error" in bres:
                    per_attribute[spec] = bres
                    continue
                per_attribute[spec] = bres
                gaps.append(bres["attacker_balacc_gap"])
                synth_balaccs.append(bres["synth_attacker_balacc"])
                if "synth_attacker_auc" in bres:
                    synth_aucs.append(bres["synth_attacker_auc"])
                continue
            group_cols = _resolve_sensitive_group(train_df, spec)
            if not group_cols:
                per_attribute[spec] = {"skipped": "column not found in train_df"}
                continue
            # Bound prediction cost: a "sensitive" group with too many distinct
            # values (e.g. a numeric age column) blows up GBM training cost
            # without yielding interpretable advantage. Skip those.
            y_probe = _ohe_group_to_label(train_df, group_cols)
            if y_probe is not None and len(np.unique(y_probe)) > max_classes:
                per_attribute[spec] = {
                    "skipped": f"too_many_classes ({len(np.unique(y_probe))} > {max_classes})",
                    "n_classes": int(len(np.unique(y_probe))),
                }
                continue
            try:
                res = _attack_one_attribute(synth_df, train_df, test_df, group_cols, seed)
            except Exception as exc:
                per_attribute[spec] = {"error": str(exc)[:200]}
                continue
            if "error" in res:
                per_attribute[spec] = res
                continue
            per_attribute[spec] = res
            gaps.append(res["attacker_balacc_gap"])
            synth_balaccs.append(res["synth_attacker_balacc"])
            if "synth_attacker_auc" in res:
                synth_aucs.append(res["synth_attacker_auc"])

        if not synth_balaccs:
            n_attempted = len(per_attribute)
            n_degenerate = sum(
                1 for v in per_attribute.values()
                if isinstance(v, dict)
                and v.get("skipped") == "degenerate_synth_for_classifier"
            )
            if n_degenerate > 0 and n_degenerate == n_attempted:
                return {
                    "advantage": None, "auc": None, "worst_case_auc": None,
                    "extra": {
                        "skipped": "degenerate_synth_for_classifier",
                        "n_attributes_attempted": int(n_attempted),
                        "n_attributes_failed": int(n_degenerate),
                        "per_attribute": per_attribute,
                    },
                }
            return empty_result("no usable sensitive attributes")
        mean_gap = float(np.mean(gaps))
        mean_synth_balacc = float(np.mean(synth_balaccs))
        synth_auc = float(np.mean(synth_aucs)) if synth_aucs else None
        # Primary advantage (paper definition): how much above chance the
        # synth-only attacker scores in balanced accuracy.
        advantage = float(max(0.0, mean_synth_balacc - 0.5))
        # MIA-style advantage for comparability with KNN-MIA / Learning-MIA.
        mia_style_advantage = (
            float(abs(synth_auc - 0.5)) if synth_auc is not None else None
        )
        # Phase 7 dump path: strip per-record arrays from per_attribute before
        # they enter extra_json, and dump them via _dump_scores (no-op unless
        # AUDIT_DUMP_SCORES_DIR is set). Each attribute gets its own npz keyed
        # by "attribute_inference__<spec>" so the outer aggregate remains
        # clean.
        for spec, per_attr in list(per_attribute.items()):
            if not isinstance(per_attr, dict):
                continue
            dump_kwargs = {}
            for k in list(per_attr.keys()):
                if k.startswith("_"):
                    dump_kwargs[k.lstrip("_")] = per_attr.pop(k)
            if dump_kwargs:
                dump_kwargs["n_classes"] = per_attr.get("n_classes", 0)
                dump_kwargs["n_test"] = per_attr.get("n_test", 0)
                safe_spec = str(spec).replace("/", "_").replace(" ", "_")[:80]
                _dump_scores(f"attribute_inference__{safe_spec}", **dump_kwargs)
        return {
            "advantage": advantage,
            "auc": synth_auc,
            "worst_case_auc": worst_case_auc(synth_auc) if synth_auc is not None else None,
            "extra": {
                "mean_attacker_balacc_gap": mean_gap,
                "mean_synth_attacker_balacc": mean_synth_balacc,
                "mia_style_advantage": mia_style_advantage,
                "per_attribute": per_attribute,
                "sensitive_specs": sensitive,
                "paper_definition": (
                    "advantage = max(0, mean_synth_attacker_balacc - 0.5); "
                    "mia_style_advantage = |synth_attacker_auc - 0.5| for binary attrs only."
                ),
            },
        }
