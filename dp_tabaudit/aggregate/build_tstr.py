"""Phase 5.10 TSTR utility builder — additive, no grid re-run.

For each DONE cell in outputs_v2/grid_state.csv:
  1. Load the cell's synth.csv (TSTR training data).
  2. Load the dataset's real test.csv via the registry (held-out evaluation).
  3. Fit 3 classifiers on synth, evaluate on real test:
       - LogisticRegression(max_iter=1000)
       - RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
       - GradientBoostingClassifier(n_estimators=100, random_state=42)
  4. Compute 3 metrics per classifier:
       - balanced_accuracy_score
       - roc_auc_score  (binary only — NaN for multi-class)
       - f1_score(average='macro')

Also computes the TRTR baseline once per dataset × classifier (18 rows).

Outputs:
  outputs_v2/tstr_long.csv      one row per (cell, classifier, metric)
  outputs_v2/trtr_baseline.csv  one row per (dataset, classifier, metric)
  outputs_v2/tstr_summary.csv   per-(dataset, generator, eps) mean + 95% CI
                                across the 3 seeds, for each (clf, metric)

Idempotent: re-running rebuilds outputs from scratch. NaN handling: synth rows
with NaN/Inf features are dropped before fitting; if <30 rows remain or only
one class is present, the cell's metrics are NaN with a note in extra.

Usage:
    python -m dp_tabaudit.aggregate.build_tstr [--limit N] [--start-from K]
"""
from __future__ import annotations
import argparse
import datetime as _dt
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, roc_auc_score)

# Suppress sklearn convergence warnings (LR sometimes complains on small synth;
# we still report the metric — the user can read tstr_long.csv).
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")
warnings.filterwarnings("ignore", message=".*ConvergenceWarning.*")

import sys
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_tabaudit.datasets import get_dataset  # noqa: E402

STATE_CSV = REPO_ROOT / "outputs_v2" / "grid_state.csv"
TSTR_LONG = REPO_ROOT / "outputs_v2" / "tstr_long.csv"
TRTR_BASE = REPO_ROOT / "outputs_v2" / "trtr_baseline.csv"
TSTR_SUMMARY = REPO_ROOT / "outputs_v2" / "tstr_summary.csv"
GRID_ROOT = REPO_ROOT / "outputs_v2" / "grid"

CLASSIFIERS = ["logreg", "rf", "gbm"]
METRICS = ["balacc", "auc", "f1macro"]


def _make_clf(name: str):
    if name == "logreg":
        return LogisticRegression(max_iter=1000, random_state=42)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    if name == "gbm":
        return GradientBoostingClassifier(n_estimators=100, random_state=42)
    raise ValueError(f"unknown clf {name!r}")


def _clean_features(X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Coerce to float32, return (X_np, finite_row_mask)."""
    Xn = X.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    mask = np.isfinite(Xn).all(axis=1)
    return Xn, mask


def _fit_and_score(
    clf_name: str,
    X_train: np.ndarray, y_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    is_binary: bool,
) -> Dict[str, float]:
    clf = _make_clf(clf_name)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    out = {
        "balacc": float(balanced_accuracy_score(y_test, y_pred)),
        "f1macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }
    if is_binary:
        try:
            scores = clf.predict_proba(X_test)
            # use prob of class==1 (or the second class index)
            classes = list(getattr(clf, "classes_", []))
            if 1 in classes:
                col = classes.index(1)
            else:
                col = 1 if scores.shape[1] >= 2 else 0
            out["auc"] = float(roc_auc_score(y_test, scores[:, col]))
        except Exception:
            out["auc"] = float("nan")
    else:
        out["auc"] = float("nan")
    return out


def _prep_real(dataset: str) -> Dict[str, Any]:
    ds = get_dataset(dataset)
    tr = ds.load_train()
    te = ds.load_test()
    meta = ds.meta()
    label_col = meta.get("label_col") or meta.get("target_col") or "target"
    feature_cols = [c for c in tr.columns if c != label_col]
    y_train = tr[label_col].to_numpy()
    y_test = te[label_col].to_numpy()
    classes = np.unique(np.concatenate([y_train, y_test]))
    is_binary = len(classes) == 2
    X_tr_full, m_tr = _clean_features(tr[feature_cols])
    X_te_full, m_te = _clean_features(te[feature_cols])
    return {
        "dataset": dataset,
        "label_col": label_col,
        "feature_cols": feature_cols,
        "is_binary": is_binary,
        "n_classes": int(len(classes)),
        "X_train": X_tr_full[m_tr], "y_train": y_train[m_tr],
        "X_test":  X_te_full[m_te], "y_test":  y_test[m_te],
    }


def _evaluate_synth(real_cache: Dict[str, Any], synth_df: pd.DataFrame, seed: int) -> Dict[str, Any]:
    label_col = real_cache["label_col"]
    feature_cols = real_cache["feature_cols"]
    is_binary = real_cache["is_binary"]
    X_test, y_test = real_cache["X_test"], real_cache["y_test"]
    out: Dict[str, Any] = {"skipped": None, "n_train_eff": 0, "n_classes_train": 0}
    if label_col not in synth_df.columns:
        out["skipped"] = f"label_col {label_col!r} missing from synth"
        return out
    sub = synth_df[[*feature_cols, label_col]].copy()
    X_syn, m = _clean_features(sub[feature_cols])
    y_syn = sub[label_col].to_numpy()[m]
    X_syn = X_syn[m]
    # Drop rows whose label coerces to NaN.
    y_num = pd.to_numeric(pd.Series(y_syn), errors="coerce")
    y_mask = y_num.notna().to_numpy()
    X_syn = X_syn[y_mask]; y_syn = y_num[y_mask].astype(np.int64).to_numpy()
    n = len(X_syn)
    out["n_train_eff"] = int(n)
    if n < 30 or len(np.unique(y_syn)) < 2:
        out["skipped"] = f"degenerate_synth (n={n} classes={len(np.unique(y_syn))})"
        return out
    out["n_classes_train"] = int(len(np.unique(y_syn)))
    out["scores"] = {}
    for clf_name in CLASSIFIERS:
        t0 = time.time()
        try:
            scores = _fit_and_score(clf_name, X_syn, y_syn, X_test, y_test, is_binary)
            scores["err"] = None
        except Exception as exc:
            scores = {"balacc": float("nan"), "auc": float("nan"),
                      "f1macro": float("nan"),
                      "err": f"{type(exc).__name__}: {str(exc)[:160]}"}
        scores["wall_s"] = round(time.time() - t0, 2)
        out["scores"][clf_name] = scores
    return out


def _evaluate_real(real_cache: Dict[str, Any]) -> Dict[str, Any]:
    """TRTR: train on real train, evaluate on real test."""
    X_tr, y_tr = real_cache["X_train"], real_cache["y_train"]
    y_tr_num = pd.to_numeric(pd.Series(y_tr), errors="coerce")
    m = y_tr_num.notna().to_numpy()
    X_tr = X_tr[m]; y_tr = y_tr_num[m].astype(np.int64).to_numpy()
    X_te, y_te = real_cache["X_test"], real_cache["y_test"]
    y_te = pd.to_numeric(pd.Series(y_te), errors="coerce").astype(np.int64).to_numpy()
    out: Dict[str, Any] = {"scores": {}, "n_train": int(len(X_tr)),
                            "is_binary": bool(real_cache["is_binary"])}
    for clf_name in CLASSIFIERS:
        t0 = time.time()
        try:
            scores = _fit_and_score(clf_name, X_tr, y_tr, X_te, y_te, real_cache["is_binary"])
            scores["err"] = None
        except Exception as exc:
            scores = {"balacc": float("nan"), "auc": float("nan"),
                      "f1macro": float("nan"),
                      "err": f"{type(exc).__name__}: {str(exc)[:160]}"}
        scores["wall_s"] = round(time.time() - t0, 2)
        out["scores"][clf_name] = scores
    return out


def _flatten_cell_rows(
    *,
    dataset: str, generator: str, epsilon: float, seed: int,
    synth_path: Path,
    eval_result: Dict[str, Any],
    ts: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n_train_eff = int(eval_result.get("n_train_eff") or 0)
    skipped = eval_result.get("skipped")
    if skipped:
        for clf in CLASSIFIERS:
            for metric in METRICS:
                rows.append({
                    "dataset": dataset, "generator": generator,
                    "epsilon": epsilon, "seed": seed,
                    "classifier": clf, "metric": metric,
                    "value": float("nan"),
                    "n_train_eff": n_train_eff,
                    "wall_s": float("nan"),
                    "error": None,
                    "skipped": skipped,
                    "synth_path": str(synth_path),
                    "timestamp": ts,
                })
        return rows
    for clf in CLASSIFIERS:
        sc = eval_result["scores"][clf]
        for metric in METRICS:
            rows.append({
                "dataset": dataset, "generator": generator,
                "epsilon": epsilon, "seed": seed,
                "classifier": clf, "metric": metric,
                "value": float(sc[metric]),
                "n_train_eff": n_train_eff,
                "wall_s": float(sc["wall_s"]),
                "error": sc.get("err"),
                "skipped": None,
                "synth_path": str(synth_path),
                "timestamp": ts,
            })
    return rows


def _ci95(vals: np.ndarray) -> Tuple[float, float, float]:
    finite = vals[np.isfinite(vals)]
    n = len(finite)
    if n == 0:
        return (math.nan, math.nan, math.nan)
    m = float(np.mean(finite))
    if n == 1:
        return (m, m, m)
    se = float(np.std(finite, ddof=1) / math.sqrt(n))
    return (m, m - 1.96 * se, m + 1.96 * se)


def build_tstr_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["dataset", "generator", "epsilon"]
    for (ds, gen, eps), grp in long_df.groupby(keys, sort=True):
        row: Dict[str, Any] = {
            "dataset": ds, "generator": gen, "epsilon": float(eps),
            "n_seeds_present": int(grp["seed"].nunique()),
        }
        for clf in CLASSIFIERS:
            for metric in METRICS:
                sub = grp[(grp["classifier"] == clf) & (grp["metric"] == metric)]
                vals = pd.to_numeric(sub["value"], errors="coerce").to_numpy(dtype=float)
                m, lo, hi = _ci95(vals)
                row[f"tstr__{clf}__{metric}_mean"] = m
                row[f"tstr__{clf}__{metric}_ci_lo"] = lo
                row[f"tstr__{clf}__{metric}_ci_hi"] = hi
                row[f"tstr__{clf}__{metric}_n_obs"] = int(np.isfinite(vals).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N DONE cells (smoke aid).")
    ap.add_argument("--start-from", type=int, default=0, dest="start_from",
                    help="Skip the first K DONE cells (resume aid).")
    args = ap.parse_args()

    state = pd.read_csv(STATE_CSV)
    done = state[state["status"] == "DONE"].sort_values(
        ["dataset", "generator", "epsilon", "seed"]
    ).reset_index(drop=True)
    done = done.iloc[args.start_from:]
    if args.limit is not None:
        done = done.iloc[: args.limit]
    print(f"[tstr] processing {len(done)} DONE cells "
          f"(start_from={args.start_from} limit={args.limit})")

    # Cache real data per dataset, compute TRTR.
    datasets = sorted(done["dataset"].unique())
    real_cache: Dict[str, Dict[str, Any]] = {}
    trtr_rows: List[Dict[str, Any]] = []
    print(f"[tstr] caching real data + computing TRTR for {len(datasets)} datasets")
    for ds in datasets:
        t0 = time.time()
        rc = _prep_real(ds)
        real_cache[ds] = rc
        trtr = _evaluate_real(rc)
        for clf in CLASSIFIERS:
            sc = trtr["scores"][clf]
            for metric in METRICS:
                trtr_rows.append({
                    "dataset": ds, "classifier": clf, "metric": metric,
                    "value": float(sc[metric]),
                    "n_train": trtr["n_train"], "wall_s": float(sc["wall_s"]),
                    "is_binary": bool(trtr["is_binary"]),
                    "error": sc.get("err"),
                    "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
                })
        print(f"  [trtr] {ds:<22s} n_train={trtr['n_train']:>6d}  "
              f"binary={trtr['is_binary']}  "
              f"balacc(lr/rf/gbm)="
              f"{trtr['scores']['logreg']['balacc']:.3f}/"
              f"{trtr['scores']['rf']['balacc']:.3f}/"
              f"{trtr['scores']['gbm']['balacc']:.3f}  "
              f"wall={time.time()-t0:.1f}s")
    pd.DataFrame(trtr_rows).to_csv(TRTR_BASE, index=False)
    print(f"[tstr] wrote {TRTR_BASE}  ({len(trtr_rows)} rows)")

    # TSTR per cell.
    all_rows: List[Dict[str, Any]] = []
    n_cells = len(done)
    t_global = time.time()
    for i, (_, c) in enumerate(done.iterrows(), 1):
        ds = c["dataset"]; gen = c["generator"]
        eps = float(c["epsilon"]); seed = int(c["seed"])
        synth_path = GRID_ROOT / ds / gen / f"eps{eps}" / f"seed{seed}" / "synth.csv"
        ts = _dt.datetime.now().isoformat(timespec="seconds")
        if not synth_path.exists():
            print(f"  ({i}/{n_cells}) MISSING {synth_path}")
            for clf in CLASSIFIERS:
                for metric in METRICS:
                    all_rows.append({
                        "dataset": ds, "generator": gen,
                        "epsilon": eps, "seed": seed,
                        "classifier": clf, "metric": metric,
                        "value": float("nan"), "n_train_eff": 0,
                        "wall_s": float("nan"), "error": "synth_missing",
                        "skipped": "synth_missing",
                        "synth_path": str(synth_path), "timestamp": ts,
                    })
            continue
        t_cell = time.time()
        synth_df = pd.read_csv(synth_path)
        eval_result = _evaluate_synth(real_cache[ds], synth_df, seed)
        rows = _flatten_cell_rows(
            dataset=ds, generator=gen, epsilon=eps, seed=seed,
            synth_path=synth_path, eval_result=eval_result, ts=ts,
        )
        all_rows.extend(rows)
        dt = time.time() - t_cell
        elapsed = time.time() - t_global
        eta = (elapsed / i) * (n_cells - i)
        # Headline status line per cell.
        if eval_result.get("skipped"):
            print(f"  ({i}/{n_cells}) {ds}/{gen}/eps{eps}/seed{seed}  "
                  f"SKIPPED: {eval_result['skipped']}  ({dt:.1f}s, ETA {eta/3600:.1f}h)")
        else:
            scores = eval_result["scores"]
            print(f"  ({i}/{n_cells}) {ds}/{gen}/eps{eps}/seed{seed}  "
                  f"balacc(lr/rf/gbm)="
                  f"{scores['logreg']['balacc']:.3f}/"
                  f"{scores['rf']['balacc']:.3f}/"
                  f"{scores['gbm']['balacc']:.3f}  "
                  f"({dt:.1f}s, ETA {eta/3600:.1f}h)")
        # Incremental save every 25 cells so we don't lose progress on crash.
        if i % 25 == 0 or i == n_cells:
            pd.DataFrame(all_rows).to_csv(TSTR_LONG, index=False)

    pd.DataFrame(all_rows).to_csv(TSTR_LONG, index=False)
    print(f"[tstr] wrote {TSTR_LONG}  ({len(all_rows)} rows)")

    # Aggregate.
    long_df = pd.DataFrame(all_rows)
    summary = build_tstr_summary(long_df)
    summary.to_csv(TSTR_SUMMARY, index=False)
    print(f"[tstr] wrote {TSTR_SUMMARY}  ({len(summary)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
