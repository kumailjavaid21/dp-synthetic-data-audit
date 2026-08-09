"""Initialize outputs_v2/grid_state.csv from grid_spec.

Idempotent: if grid_state.csv already exists, only ADD missing cells (never
overwrite an existing cell's status — that would clobber DONE/FAILED).

Scoping (Phase 6E onwards): the central SEEDS list in grid_spec was expanded
from [11,22,33] to [11,22,33,44,55], but we do NOT want a bare invocation to
retroactively add seed-44/55 PENDING rows for the four legacy generators until
we explicitly re-run them at 5 seeds. Use --generator to scope the add-set to
a single generator (e.g. `--generator dp_aim`).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

from dp_tabaudit.runners.grid_spec import enumerate_cells, cell_id, GENERATORS

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_CSV = REPO_ROOT / "outputs_v2" / "grid_state.csv"

COLUMNS = [
    "cell_id", "dataset", "generator", "epsilon", "seed",
    "status", "started_at", "finished_at", "eps_spent",
    "error_msg", "log_path",
]


def build_rows():
    rows = []
    for ds, gen, eps, seed, status, reason in enumerate_cells():
        cid = cell_id(ds, gen, eps, seed)
        rows.append({
            "cell_id": cid,
            "dataset": ds,
            "generator": gen,
            "epsilon": eps,
            "seed": seed,
            "status": status,
            "started_at": "",
            "finished_at": "",
            "eps_spent": "",
            "error_msg": reason or "",
            "log_path": f"outputs_v2/cell_logs/{cid}.log",
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default=None,
                    help="scope cell add-set to a single generator; unscoped runs "
                         "would auto-expand all generators to the current 5-seed "
                         "grid, which we do not want in Phase 6.")
    args = ap.parse_args()

    if args.generator is not None and args.generator not in GENERATORS:
        raise SystemExit(f"[init_grid_state] unknown --generator {args.generator!r}; "
                          f"known: {GENERATORS}")

    STATE_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(build_rows(), columns=COLUMNS)
    if args.generator:
        new_df = new_df[new_df["generator"] == args.generator].reset_index(drop=True)
        print(f"[init_grid_state] SCOPE: --generator={args.generator!r} "
              f"({len(new_df)} candidate rows from grid_spec)")
    if STATE_CSV.exists():
        existing = pd.read_csv(STATE_CSV)
        known = set(existing["cell_id"])
        add = new_df[~new_df["cell_id"].isin(known)]
        merged = pd.concat([existing, add], ignore_index=True)
        merged.to_csv(STATE_CSV, index=False)
        vc_add = add["status"].value_counts().to_dict() if len(add) else {}
        print(f"[init_grid_state] {len(existing)} existing, "
              f"{len(add)} added -> {len(merged)} total")
        print(f"[init_grid_state] added-cell status breakdown: {vc_add}")
    else:
        new_df.to_csv(STATE_CSV, index=False)
        vc = new_df["status"].value_counts().to_dict()
        print(f"[init_grid_state] wrote {len(new_df)} cells -> {STATE_CSV}")
        print(f"[init_grid_state] status breakdown: {vc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
