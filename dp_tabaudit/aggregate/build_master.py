"""Concatenate all long_format_results.csv files under outputs_v2/ into
outputs_v2/master_long.csv. No plots, no winners tables — those become
separate scripts in Phase 6.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs_v2")
    ap.add_argument("--out", default=None,
                    help="Destination CSV (default: <root>/master_long.csv)")
    args = ap.parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"[build_master] {root} does not exist; nothing to do.")
        return

    # Primary source: the running long_format_results.csv. Fallback: any
    # attack_results.csv per run.
    primary = root / "long_format_results.csv"
    frames = []
    if primary.exists():
        frames.append(pd.read_csv(primary))
    for f in root.rglob("attack_results.csv"):
        try:
            frames.append(pd.read_csv(f))
        except Exception as e:
            print(f"[build_master] skipping {f}: {e}")

    if not frames:
        print(f"[build_master] no result files found under {root}")
        return

    df = pd.concat(frames, ignore_index=True)
    if {"dataset", "generator", "seed", "epsilon", "attack_name", "timestamp"}.issubset(df.columns):
        df = df.sort_values(["timestamp"]).drop_duplicates(
            subset=["dataset", "generator", "seed", "epsilon", "attack_name"],
            keep="last",
        )

    out = Path(args.out) if args.out else (root / "master_long.csv")
    df.to_csv(out, index=False)
    print(f"[build_master] wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
