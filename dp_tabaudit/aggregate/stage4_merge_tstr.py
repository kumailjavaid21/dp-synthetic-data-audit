"""Stage 4 TSTR pipeline:
  - tstr_long_ALL.csv     all 5 generators (no filter)
  - tstr_long.csv         4-generator subset (dp_privbayes explicitly excluded)
  - tstr_summary.csv      aggregated 4-gen (rebuilt from filtered long)
  - grid_complete_summary.csv extended with tstr__* + tstr_relative__*_mean cols

Snapshot the 4-gen tstr_summary.csv into tstr_summary_4G.csv too for clarity.
"""
from __future__ import annotations
import shutil
from pathlib import Path
import pandas as pd

from dp_tabaudit.aggregate.build_tstr import (
    build_tstr_summary, CLASSIFIERS, METRICS,
)
from dp_tabaudit.aggregate.build_stage4_summary import MAIN_GENERATORS, EXCLUDED_GENERATORS

REPO_ROOT = Path(__file__).resolve().parents[2]
TSTR_LONG = REPO_ROOT / "outputs_v2" / "tstr_long.csv"
TSTR_LONG_ALL = REPO_ROOT / "outputs_v2" / "tstr_long_ALL.csv"
TSTR_SUMMARY = REPO_ROOT / "outputs_v2" / "tstr_summary.csv"
TRTR_BASE = REPO_ROOT / "outputs_v2" / "trtr_baseline.csv"
SUMMARY_CSV = REPO_ROOT / "outputs_v2" / "grid_complete_summary.csv"


def main() -> int:
    # Step 1: build_tstr.py wrote tstr_long.csv with ALL 435 cells; preserve it.
    long_all = pd.read_csv(TSTR_LONG)
    long_all.to_csv(TSTR_LONG_ALL, index=False)
    cells_all = long_all.groupby(["dataset","generator","epsilon","seed"]).ngroups
    print(f"[stage4-tstr] tstr_long_ALL.csv: rows={len(long_all)} cells={cells_all} "
          f"per-gen={long_all.groupby('generator').apply(lambda x: x.groupby(['dataset','epsilon','seed']).ngroups, include_groups=False).to_dict()}")

    # Step 2: 4-gen filter (explicit named)
    long_4g = long_all[long_all["generator"].isin(MAIN_GENERATORS)].reset_index(drop=True)
    long_4g.to_csv(TSTR_LONG, index=False)
    cells_4g = long_4g.groupby(["dataset","generator","epsilon","seed"]).ngroups
    excluded = long_all[long_all["generator"].isin(EXCLUDED_GENERATORS)]
    print(f"[stage4-tstr] tstr_long.csv (4-gen): rows={len(long_4g)} cells={cells_4g}  "
          f"EXCLUDED {len(excluded)} rows ({excluded.groupby(['dataset','generator','epsilon','seed']).ngroups} cells = dp_privbayes)")

    # Step 3: re-aggregate 4-gen tstr_summary
    summ = build_tstr_summary(long_4g)
    summ.to_csv(TSTR_SUMMARY, index=False)
    n_privbayes = int((summ["generator"] == "dp_privbayes").sum())
    print(f"[stage4-tstr] tstr_summary.csv: rows={len(summ)}  dp_privbayes rows={n_privbayes} (must=0)")
    assert n_privbayes == 0

    # Step 4: merge into grid_complete_summary.csv
    summary = pd.read_csv(SUMMARY_CSV)
    drop = [c for c in summary.columns if c.startswith("tstr__") or c.startswith("tstr_relative__")]
    if drop:
        summary = summary.drop(columns=drop)
    merged = summary.merge(
        summ.drop(columns=["n_seeds_present"], errors="ignore"),
        on=["dataset", "generator", "epsilon"],
        how="left",
        validate="one_to_one",
    )
    # TSTR-as-fraction-of-TRTR
    trtr = pd.read_csv(TRTR_BASE)
    trtr_lookup = {(r.dataset, r.classifier, r.metric): r.value for r in trtr.itertuples()}
    for clf in CLASSIFIERS:
        for metric in METRICS:
            src = f"tstr__{clf}__{metric}_mean"
            if src not in merged.columns:
                continue
            tgt = f"tstr_relative__{clf}__{metric}_mean"
            def _rel(row, _c=clf, _m=metric, _s=src):
                v = row[_s]
                t = trtr_lookup.get((row["dataset"], _c, _m))
                if pd.isna(v) or t is None or pd.isna(t) or t == 0:
                    return float("nan")
                return float(v) / float(t)
            merged[tgt] = merged.apply(_rel, axis=1)
    merged.to_csv(SUMMARY_CSV, index=False)
    n_privbayes_summary = int((merged["generator"] == "dp_privbayes").sum())
    assert n_privbayes_summary == 0
    print(f"[stage4-tstr] grid_complete_summary.csv: shape={merged.shape}  dp_privbayes rows={n_privbayes_summary} (must=0)")
    n_tstr_cols = sum(c.startswith("tstr__") for c in merged.columns)
    n_rel_cols = sum(c.startswith("tstr_relative__") for c in merged.columns)
    print(f"[stage4-tstr]   tstr__* cols added: {n_tstr_cols}  tstr_relative__* cols added: {n_rel_cols}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
