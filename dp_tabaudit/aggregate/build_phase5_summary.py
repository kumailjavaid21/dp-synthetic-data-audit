"""Phase 5 subphase G — final aggregation.

Reads:
  outputs_v2/long_format_results.csv  (1 row per (cell, attack))
  outputs_v2/grid_state.csv           (cell timing + status)

Writes:
  outputs_v2/master_long.csv          (deduped long form; same schema as input)
  outputs_v2/grid_complete_summary.csv (per-(dataset, generator, eps) mean +
                                        95% CI across the 3 seeds per metric)

Constraints honoured:
  * No fillna(0). Null attack results (e.g. nn_sep advantage) stay NaN.
  * 95% CI uses normal approx: mean +- 1.96 * std(ddof=1) / sqrt(n_obs);
    when n_obs < 2 or all values are NaN, CI bounds + mean are NaN.
"""
from __future__ import annotations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
LONG_CSV = REPO_ROOT / "outputs_v2" / "long_format_results.csv"
STATE_CSV = REPO_ROOT / "outputs_v2" / "grid_state.csv"
MASTER_LONG = REPO_ROOT / "outputs_v2" / "master_long.csv"
SUMMARY_CSV = REPO_ROOT / "outputs_v2" / "grid_complete_summary.csv"

ATTACKS = ["attribute_inference", "centroid_mia",
           "knn_mia", "learning_mia", "nn_sep"]
# Four labelled-query MIAs that produce score-vs-label AUCs.
MIA_ATTACKS = ["attribute_inference", "centroid_mia", "knn_mia", "learning_mia"]
MIA_METRICS = ["advantage", "auc", "worst_case_auc"]
# nn_sep is a fidelity / proximity diagnostic (median k-NN distance from synth
# points to their nearest real points, in normalised space). It does NOT
# produce a member/non-member AUC, so we surface the two log10 medians from
# extra_json instead of the empty advantage/auc/worst_case_auc columns.
NNSEP_FIDELITY_FIELDS = ["nnsep_k1_log10", "nnsep_k5mean_log10"]
CELL_KEYS = ["dataset", "generator", "epsilon", "seed"]


def _ci95(vals: np.ndarray) -> tuple[float, float, float]:
    """(mean, ci_lo, ci_hi) via normal approx. NaN-aware. Returns (nan,nan,nan)
    when n<1; (mean,mean,mean) when n=1.
    """
    finite = vals[np.isfinite(vals)]
    n = len(finite)
    if n == 0:
        return (math.nan, math.nan, math.nan)
    m = float(np.mean(finite))
    if n == 1:
        return (m, m, m)
    se = float(np.std(finite, ddof=1) / math.sqrt(n))
    return (m, m - 1.96 * se, m + 1.96 * se)


def build_master_long(long_df: pd.DataFrame) -> pd.DataFrame:
    # Dedupe defensively (idempotent: keep last occurrence per (cell, attack)).
    keys = CELL_KEYS + ["attack_name"]
    deduped = long_df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    return deduped.sort_values(keys).reset_index(drop=True)


def _extract_extra_field(extra_json_series: pd.Series, field: str) -> np.ndarray:
    """Pull `field` (numeric) from each row's extra_json. Non-finite/missing -> NaN."""
    out = np.full(len(extra_json_series), np.nan, dtype=float)
    for i, ej in enumerate(extra_json_series.to_numpy()):
        if not isinstance(ej, str) or not ej:
            continue
        try:
            obj = json.loads(ej)
        except Exception:
            continue
        v = obj.get(field) if isinstance(obj, dict) else None
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out[i] = f
    return out


def build_grid_summary(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, gen, eps), grp in master.groupby(
        ["dataset", "generator", "epsilon"], sort=True,
    ):
        n_seeds_present = grp["seed"].nunique()
        row = {
            "dataset": ds, "generator": gen, "epsilon": float(eps),
            "n_seeds_present": int(n_seeds_present),
        }
        # --- 4 MIAs: advantage/auc/worst_case_auc as before ---
        for atk in MIA_ATTACKS:
            atk_rows = grp[grp["attack_name"] == atk]
            for metric in MIA_METRICS:
                vals = pd.to_numeric(atk_rows[metric], errors="coerce").to_numpy(dtype=float)
                m, lo, hi = _ci95(vals)
                row[f"{atk}__{metric}_mean"] = m
                row[f"{atk}__{metric}_ci_lo"] = lo
                row[f"{atk}__{metric}_ci_hi"] = hi
                row[f"{atk}__{metric}_n_obs"] = int(np.isfinite(vals).sum())
        # --- nn_sep fidelity diagnostic: surface log10 medians from extra_json ---
        nn_rows = grp[grp["attack_name"] == "nn_sep"]
        for field in NNSEP_FIDELITY_FIELDS:
            vals = _extract_extra_field(nn_rows["extra_json"], field)
            m, lo, hi = _ci95(vals)
            # Drop the redundant `nnsep_` prefix in the column name — the
            # `nn_sep__` namespace already identifies the source attack.
            short = field[len("nnsep_"):] if field.startswith("nnsep_") else field
            row[f"nn_sep__{short}_mean"] = m
            row[f"nn_sep__{short}_ci_lo"] = lo
            row[f"nn_sep__{short}_ci_hi"] = hi
            row[f"nn_sep__{short}_n_obs"] = int(np.isfinite(vals).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["dataset", "generator", "epsilon"]
    ).reset_index(drop=True)


def _cell_walltime_seconds(state: pd.DataFrame) -> pd.DataFrame:
    """Return state rows augmented with cell_seconds (NaN if timestamps missing)."""
    s = state.copy()
    sa = pd.to_datetime(s["started_at"], errors="coerce")
    fa = pd.to_datetime(s["finished_at"], errors="coerce")
    s["cell_seconds"] = (fa - sa).dt.total_seconds()
    return s


def print_final_stats(state: pd.DataFrame, master: pd.DataFrame) -> None:
    counts = state["status"].value_counts().to_dict()
    print(f"[stats] grid_state counts: {counts}  total={len(state)}")
    done = state[state["status"] == "DONE"]
    s = _cell_walltime_seconds(done)
    total_s = float(np.nansum(s["cell_seconds"].to_numpy()))
    print(f"[stats] total cell-CPU wall on DONE cells: "
          f"{total_s:.0f}s  = {total_s/3600:.1f}h  = {total_s/86400:.2f}d")
    print("[stats] avg cell wall per generator (DONE):")
    by_gen = (
        s.groupby("generator")["cell_seconds"]
         .agg(["mean", "median", "min", "max", "count"])
         .sort_values("mean", ascending=False)
    )
    for gen, r in by_gen.iterrows():
        print(f"  {gen:14s} n={int(r['count']):3d} "
              f"mean={r['mean']:8.1f}s  median={r['median']:8.1f}s  "
              f"min={r['min']:7.1f}  max={r['max']:8.1f}")

    # NaN map per (cell, attack) on the MIA score columns. nn_sep's 345 are
    # NaN by design (it's a fidelity diagnostic — values live in extra_json).
    nan_count = master[MIA_METRICS].isna().sum(axis=1)
    print(f"[stats] (cell,attack) rows with ANY MIA-score-column NaN: "
          f"{int((nan_count > 0).sum())} / {len(master)}")
    print(f"[stats] (cell,attack) rows with ALL 3 MIA-score-columns NaN: "
          f"{int((nan_count == 3).sum())} / {len(master)}  "
          f"(nn_sep's 345 rows expected here by design)")
    print("[stats] NaN per (attack, MIA-score-column) across the 345 cells:")
    for atk in ATTACKS:
        sub = master[master["attack_name"] == atk]
        bits = []
        for m in MIA_METRICS:
            n_nan = int(pd.to_numeric(sub[m], errors="coerce").isna().sum())
            bits.append(f"{m}={n_nan}")
        tag = " [fidelity diagnostic]" if atk == "nn_sep" else ""
        print(f"  {atk:22s}  {'  '.join(bits)}{tag}")

    # Sanity probe (1) — confirm we didn't touch the underlying attack: the
    # long-format MIA columns for nn_sep stay NaN as they always have.
    probe = master[
        (master["dataset"] == "acs_pums")
        & (master["generator"] == "dp_diffusion")
        & (master["epsilon"] == 5.0)
        & (master["attack_name"] == "nn_sep")
    ].sort_values("seed")
    print("[stats] nn_sep MIA-column probe acs_pums/dp_diffusion/eps=5.0 "
          "(should be NaN — nn_sep is not an MIA):")
    for _, r in probe.iterrows():
        adv_repr = "NaN" if pd.isna(r["advantage"]) else r["advantage"]
        print(f"  seed={int(r['seed']):3d}  advantage={adv_repr}  auc={r['auc']}")

    # Sanity probe (2) — fidelity values surfaced from extra_json across all
    # eps for acs_pums/dp_diffusion (the user-requested trend probe).
    print("[stats] nn_sep fidelity probe acs_pums/dp_diffusion across eps "
          "(nnsep_k1_log10 per seed, mean):")
    sub = master[
        (master["dataset"] == "acs_pums")
        & (master["generator"] == "dp_diffusion")
        & (master["attack_name"] == "nn_sep")
    ]
    for eps in sorted(sub["epsilon"].unique()):
        rows = sub[sub["epsilon"] == eps].sort_values("seed")
        vals = _extract_extra_field(rows["extra_json"], "nnsep_k1_log10")
        finite = vals[np.isfinite(vals)]
        m = float(np.mean(finite)) if len(finite) else float("nan")
        per_seed = ", ".join(
            f"s{int(s)}={v:.4f}" if math.isfinite(v) else f"s{int(s)}=NaN"
            for s, v in zip(rows["seed"], vals)
        )
        print(f"  eps={eps:>4}  mean={m:+.4f}  [{per_seed}]")


def main() -> int:
    long_df = pd.read_csv(LONG_CSV)
    state_df = pd.read_csv(STATE_CSV)
    master = build_master_long(long_df)
    master.to_csv(MASTER_LONG, index=False)
    print(f"[write] {MASTER_LONG}  rows={len(master)}")
    summary = build_grid_summary(master)
    summary.to_csv(SUMMARY_CSV, index=False)
    print(f"[write] {SUMMARY_CSV}  rows={len(summary)}")
    print_final_stats(state_df, master)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
