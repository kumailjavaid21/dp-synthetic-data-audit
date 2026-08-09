"""Phase 5.10c: extend outputs_v2/grid_complete_summary.csv with TSTR columns.

Reads:
  outputs_v2/grid_complete_summary.csv   (existing MIA + nn_sep cols)
  outputs_v2/tstr_summary.csv            (per-(ds, gen, eps) tstr stats)
  outputs_v2/trtr_baseline.csv           (per-(ds, classifier, metric) TRTR)

Writes back to outputs_v2/grid_complete_summary.csv (additive — all existing
columns preserved). Adds:

  tstr__{classifier}__{metric}_{mean,ci_lo,ci_hi,n_obs}  (36 cols)
  tstr_relative__{classifier}__{metric}_mean             (9 cols)

A snapshot of the pre-merge file is saved to
outputs_v2/grid_complete_summary_PRE_TSTR.csv for traceability.

Idempotent — safe to re-run; replaces any prior tstr_* / tstr_relative_*
columns.
"""
from __future__ import annotations
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY = REPO_ROOT / "outputs_v2" / "grid_complete_summary.csv"
SNAPSHOT = REPO_ROOT / "outputs_v2" / "grid_complete_summary_PRE_TSTR.csv"
TSTR_SUMMARY = REPO_ROOT / "outputs_v2" / "tstr_summary.csv"
TRTR_BASE = REPO_ROOT / "outputs_v2" / "trtr_baseline.csv"

CLASSIFIERS = ["logreg", "rf", "gbm"]
METRICS = ["balacc", "auc", "f1macro"]


def main() -> int:
    summary = pd.read_csv(SUMMARY)
    tstr = pd.read_csv(TSTR_SUMMARY)
    trtr = pd.read_csv(TRTR_BASE)

    # Snapshot pre-merge file once (don't overwrite on later re-runs so
    # the original is preserved).
    if not SNAPSHOT.exists():
        summary.to_csv(SNAPSHOT, index=False)
        print(f"[merge] snapshot -> {SNAPSHOT}")

    # Drop any prior tstr_* / tstr_relative_* columns so the merge is idempotent.
    drop = [c for c in summary.columns if c.startswith("tstr__") or c.startswith("tstr_relative__")]
    if drop:
        summary = summary.drop(columns=drop)
        print(f"[merge] dropped {len(drop)} prior tstr_* columns")

    # Left-merge on (dataset, generator, epsilon).
    merged = summary.merge(
        tstr.drop(columns=["n_seeds_present"], errors="ignore"),
        on=["dataset", "generator", "epsilon"],
        how="left",
        validate="one_to_one",
    )

    # Build TRTR lookup: (dataset, classifier, metric) -> value.
    trtr_lookup = {
        (r.dataset, r.classifier, r.metric): r.value
        for r in trtr.itertuples()
    }

    # Add tstr_relative__{clf}__{metric}_mean = tstr_mean / TRTR for the
    # same (dataset, classifier, metric). NaN-safe: if TRTR is NaN or 0,
    # relative is NaN.
    for clf in CLASSIFIERS:
        for metric in METRICS:
            tstr_col = f"tstr__{clf}__{metric}_mean"
            if tstr_col not in merged.columns:
                continue
            rel_col = f"tstr_relative__{clf}__{metric}_mean"

            def _rel(row, _clf=clf, _metric=metric, _src=tstr_col):
                v = row[_src]
                t = trtr_lookup.get((row["dataset"], _clf, _metric))
                if pd.isna(v) or t is None or pd.isna(t) or t == 0:
                    return float("nan")
                return float(v) / float(t)

            merged[rel_col] = merged.apply(_rel, axis=1)

    merged.to_csv(SUMMARY, index=False)
    print(f"[merge] wrote {SUMMARY}  shape={merged.shape}  "
          f"(was 60 cols, now {merged.shape[1]})")
    new_cols = [c for c in merged.columns if c.startswith("tstr__") or c.startswith("tstr_relative__")]
    print(f"[merge] added {len(new_cols)} tstr columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
