"""Grid reliability utilities — run between/around run_grid.py invocations.

  reap-stale     : RUNNING cells whose started_at is older than --hours (default
                   4) are marked FAILED with error_msg=STALE_RUNNING so the
                   next run_grid pass retries them.
  integrity      : cross-check grid_state DONE cells against the distinct cells
                   present in long_format_results.csv. Mismatch -> non-zero exit
                   (caller should halt and investigate).

Usage:
    python -m dp_tabaudit.runners.grid_maintenance reap-stale [--hours 4]
    python -m dp_tabaudit.runners.grid_maintenance integrity
"""
from __future__ import annotations
import argparse
import datetime as _dt
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_CSV = REPO_ROOT / "outputs_v2" / "grid_state.csv"
LONG_CSV = REPO_ROOT / "outputs_v2" / "long_format_results.csv"
LOCK_PATH = REPO_ROOT / "outputs_v2" / "grid_state.csv.lock"

try:
    from filelock import FileLock  # type: ignore
except Exception:
    class FileLock:  # type: ignore
        def __init__(self, *_a, **_k): ...
        def __enter__(self): return self
        def __exit__(self, *_a): return False


def reap_stale(hours: float) -> int:
    with FileLock(str(LOCK_PATH)):
        df = pd.read_csv(STATE_CSV)
        now = _dt.datetime.now()
        cutoff = now - _dt.timedelta(hours=hours)
        running = df[df["status"] == "RUNNING"]
        reaped = 0
        for idx, row in running.iterrows():
            sa = str(row.get("started_at") or "")
            try:
                started = _dt.datetime.fromisoformat(sa)
            except Exception:
                started = None
            if started is None or started < cutoff:
                df.loc[idx, "status"] = "FAILED"
                df.loc[idx, "error_msg"] = "STALE_RUNNING"
                df.loc[idx, "finished_at"] = now.isoformat(timespec="seconds")
                reaped += 1
        if reaped:
            df.to_csv(STATE_CSV, index=False)
    print(f"[reap-stale] reaped {reaped} stale RUNNING cell(s) (>{hours}h)")
    return reaped


def integrity_check() -> int:
    df = pd.read_csv(STATE_CSV)
    done = df[df["status"] == "DONE"]
    n_done = len(done)
    if not LONG_CSV.exists():
        print("[integrity] long_format_results.csv missing")
        return 1
    long = pd.read_csv(LONG_CSV)
    long_cells = long.groupby(
        ["dataset", "generator", "epsilon", "seed"]
    ).ngroups
    # Every DONE cell should have 5 attack rows -> a distinct cell key in long.
    done_keys = set(
        f"{r.dataset}|{r.generator}|{float(r.epsilon)}|{int(r.seed)}"
        for r in done.itertuples()
    )
    long_keys = set(
        f"{r.dataset}|{r.generator}|{float(r.epsilon)}|{int(r.seed)}"
        for r in long.drop_duplicates(
            ["dataset", "generator", "epsilon", "seed"]
        ).itertuples()
    )
    missing = done_keys - long_keys
    print(f"[integrity] grid_state DONE={n_done}  "
          f"long distinct cells={long_cells}")
    if missing:
        print(f"[integrity] MISMATCH — {len(missing)} DONE cells with no "
              f"long-format rows. First 5: {sorted(missing)[:5]}")
        return 2
    print("[integrity] OK — every DONE cell has long-format rows")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    rs = sub.add_parser("reap-stale")
    rs.add_argument("--hours", type=float, default=4.0)
    sub.add_parser("integrity")
    args = ap.parse_args()
    if args.cmd == "reap-stale":
        reap_stale(args.hours)
        return 0
    if args.cmd == "integrity":
        return integrity_check()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
