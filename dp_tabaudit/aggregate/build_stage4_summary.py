"""Stage 4 aggregator — 4-generator roster {dp_ctgan, dp_diffusion, pate_gan, mst}.

Writes:
  outputs_v2/master_long_ALL.csv         all 5 generators, deduped (= 435 cells * 5 attacks)
  outputs_v2/master_long.csv             4-generator subset (dp_privbayes filtered OUT)
  outputs_v2/grid_complete_summary.csv   per-(dataset, generator, eps) mean + 95% CI
                                          across the 3 seeds for each (attack, metric);
                                          + MST_NN_SEP_COMPARABILITY flag column

Reuses _ci95 + _extract_extra_field from build_phase5_summary; adds an explicit
named filter `MAIN_GENERATORS` (and the inverse for transparency).
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd

from dp_tabaudit.aggregate.build_phase5_summary import (
    _ci95, _extract_extra_field, MIA_ATTACKS, MIA_METRICS, NNSEP_FIDELITY_FIELDS,
    CELL_KEYS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LONG_CSV = REPO_ROOT / "outputs_v2" / "long_format_results.csv"
MASTER_ALL = REPO_ROOT / "outputs_v2" / "master_long_ALL.csv"
MASTER_4G = REPO_ROOT / "outputs_v2" / "master_long.csv"
SUMMARY_CSV = REPO_ROOT / "outputs_v2" / "grid_complete_summary.csv"

# Explicit named filter — the four-generator paper roster.
MAIN_GENERATORS = ["dp_ctgan", "dp_diffusion", "pate_gan", "mst"]
EXCLUDED_GENERATORS = ["dp_privbayes"]

# MST's nn_sep numbers come from binned synth (within-bin uniform decode),
# not comparable absolute-scale to the continuous-output generators.
MST_BINNED_GENERATORS = {"mst"}


def build_master(long_df: pd.DataFrame) -> pd.DataFrame:
    keys = CELL_KEYS + ["attack_name"]
    return (long_df.drop_duplicates(subset=keys, keep="last")
                   .sort_values(keys)
                   .reset_index(drop=True))


def build_grid_summary(master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, gen, eps), grp in master.groupby(
        ["dataset", "generator", "epsilon"], sort=True,
    ):
        row = {
            "dataset": ds,
            "generator": gen,
            "epsilon": float(eps),
            "n_seeds_present": int(grp["seed"].nunique()),
        }
        # 4 MIAs - advantage/auc/worst_case_auc * mean/ci_lo/ci_hi/n_obs
        for atk in MIA_ATTACKS:
            atk_rows = grp[grp["attack_name"] == atk]
            for metric in MIA_METRICS:
                vals = pd.to_numeric(atk_rows[metric], errors="coerce").to_numpy(dtype=float)
                m, lo, hi = _ci95(vals)
                row[f"{atk}__{metric}_mean"] = m
                row[f"{atk}__{metric}_ci_lo"] = lo
                row[f"{atk}__{metric}_ci_hi"] = hi
                row[f"{atk}__{metric}_n_obs"] = int(np.isfinite(vals).sum())
        # nn_sep fidelity from extra_json
        nn_rows = grp[grp["attack_name"] == "nn_sep"]
        for field in NNSEP_FIDELITY_FIELDS:
            vals = _extract_extra_field(nn_rows["extra_json"], field)
            m, lo, hi = _ci95(vals)
            short = field[len("nnsep_"):] if field.startswith("nnsep_") else field
            row[f"nn_sep__{short}_mean"] = m
            row[f"nn_sep__{short}_ci_lo"] = lo
            row[f"nn_sep__{short}_ci_hi"] = hi
            row[f"nn_sep__{short}_n_obs"] = int(np.isfinite(vals).sum())
        # Comparability flag for nn_sep: True if generator's synth is binned
        # (currently only mst). Phase 6 fidelity figures should respect this.
        row["mst_nn_sep_comparability_flag"] = (
            "binned_synth_within_bin_uniform_decode" if gen in MST_BINNED_GENERATORS
            else "continuous_synth_comparable"
        )
        rows.append(row)
    return (pd.DataFrame(rows)
              .sort_values(["dataset", "generator", "epsilon"])
              .reset_index(drop=True))


def main() -> int:
    long_df = pd.read_csv(LONG_CSV)
    print(f"[stage4] loaded {LONG_CSV.name}: {len(long_df)} rows, "
          f"{long_df.groupby(CELL_KEYS).ngroups} cells, "
          f"generators={sorted(long_df.generator.unique())}")

    # --- 1) master_long_ALL.csv (all 5 generators, deduped) ---
    master_all = build_master(long_df)
    master_all.to_csv(MASTER_ALL, index=False)
    cells_all = master_all.groupby(CELL_KEYS).ngroups
    print(f"[stage4] wrote {MASTER_ALL.name}: rows={len(master_all)} cells={cells_all} "
          f"per-gen={master_all.groupby('generator').apply(lambda x: x.groupby(['dataset','epsilon','seed']).ngroups, include_groups=False).to_dict()}")

    # --- 2) master_long.csv (4-gen filtered; dp_privbayes excluded) ---
    main_mask = master_all["generator"].isin(MAIN_GENERATORS)
    excluded_mask = master_all["generator"].isin(EXCLUDED_GENERATORS)
    master_4g = master_all[main_mask].reset_index(drop=True).copy()
    master_4g.to_csv(MASTER_4G, index=False)
    cells_4g = master_4g.groupby(CELL_KEYS).ngroups
    print(f"[stage4] wrote {MASTER_4G.name}: rows={len(master_4g)} cells={cells_4g}")
    print(f"[stage4]   EXPLICIT filter: included={MAIN_GENERATORS}")
    print(f"[stage4]   EXPLICIT filter: excluded={EXCLUDED_GENERATORS} "
          f"({int(excluded_mask.sum())} rows = {master_all[excluded_mask].groupby(CELL_KEYS).ngroups} cells dropped)")

    # --- 3) grid_complete_summary.csv (4-gen only) ---
    summary = build_grid_summary(master_4g)
    summary.to_csv(SUMMARY_CSV, index=False)
    n_privbayes_in_summary = int((summary["generator"] == "dp_privbayes").sum())
    print(f"[stage4] wrote {SUMMARY_CSV.name}: shape={summary.shape}")
    print(f"[stage4]   dp_privbayes rows in summary: {n_privbayes_in_summary} "
          f"(MUST be 0 — assertion)")
    assert n_privbayes_in_summary == 0, "dp_privbayes leaked into the 4-gen summary"
    print(f"[stage4]   per-gen rows: {summary.generator.value_counts().to_dict()}")
    print(f"[stage4]   mst_nn_sep_comparability_flag values: "
          f"{summary.mst_nn_sep_comparability_flag.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
