"""Single-run driver:
    python -m dp_tabaudit.runners.run_one --dataset oulad --generator dp_diffusion \
        --epsilon 3.0 --delta 1e-5 --seed 11 [--output-dir outputs_v2/] [--epochs N]

Steps:
    1. Load dataset via registry.
    2. Load generator class via registry, instantiate, .fit(), .sample(len(train)).
    3. Save synth.csv to <output-dir>/<dataset>/<generator>/seed<seed>/eps<eps>/synth.csv
    4. Run every registered attack with .run(...); collect AttackResult.
    5. Append one row per attack to <output-dir>/long_format_results.csv.

The long-format CSV has columns:
    dataset, generator, method_family, epsilon, delta, seed,
    attack_name, advantage, auc, worst_case_auc, extra_json, timestamp

Use --attack-eval-subsample N to cap the test-set rows fed to attribute_inference
and learning_mia. For datasets larger than ~20000 rows, pass
--attack-eval-subsample 5000 (Phase 5 budget — keeps attribute_inference under a
few minutes per run).
"""
from __future__ import annotations
import argparse
import datetime as _dt
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.generators import get_generator
from dp_tabaudit.attacks import get_attack, list_attacks


LONG_FORMAT_COLS = [
    "dataset", "generator", "method_family",
    "epsilon", "delta", "seed",
    "attack_name", "advantage", "auc", "worst_case_auc",
    "extra_json", "timestamp",
]


def _append_long_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(rows, columns=LONG_FORMAT_COLS)
    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(csv_path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--epsilon", type=float, required=True)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output-dir", default="outputs_v2")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--n-synth", type=int, default=None,
                    help="Synth row count (default: len(train))")
    ap.add_argument("--attacks", default="",
                    help="Comma-separated list of attacks to run; empty = all")
    ap.add_argument(
        "--attack-eval-subsample", type=int, default=None,
        dest="attack_eval_subsample",
        help=(
            "If set, subsample train_df and test_df to this many rows for "
            "attribute_inference and learning_mia. Recommended: 5000 for "
            "datasets with n_train > 20000."
        ),
    )
    args = ap.parse_args()

    output_root = Path(args.output_dir)
    run_dir = (output_root / args.dataset / args.generator
               / f"seed{args.seed}" / f"eps{args.epsilon}")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[run_one] run_dir = {run_dir}")

    # ---- 1. Dataset ----
    ds = get_dataset(args.dataset)
    train_df = ds.load_train()
    test_df = ds.load_test()
    meta = dict(ds.meta())
    meta.setdefault("label_col", ds.label_col)
    meta.setdefault("sensitive_cols", list(ds.sensitive_cols))

    # ---- 2. Generator ----
    GenCls = get_generator(args.generator)
    gen = GenCls(epochs=args.epochs)
    print(f"[run_one] fit {args.generator} on {args.dataset} eps={args.epsilon} seed={args.seed}")
    t_fit = time.time()
    gen.fit(train_df, meta=meta, epsilon=args.epsilon, delta=args.delta, seed=args.seed)
    fit_secs = time.time() - t_fit
    print(f"[run_one] fit done in {fit_secs:.1f}s; privacy_spent={gen.privacy_spent()}")

    # ---- 3. Sample + save synth ----
    n = args.n_synth or len(train_df)
    synth_df = gen.sample(n)
    synth_path = run_dir / "synth.csv"
    synth_df.to_csv(synth_path, index=False)
    print(f"[run_one] synth saved -> {synth_path}  shape={synth_df.shape}")

    # Privacy spent metadata
    (run_dir / "privacy_spent.json").write_text(
        json.dumps(gen.privacy_spent(), indent=2), encoding="utf-8",
    )

    # ---- 4. Attacks ----
    attack_names = (
        [s.strip() for s in args.attacks.split(",") if s.strip()]
        if args.attacks else list_attacks()
    )
    print(f"[run_one] running {len(attack_names)} attacks: {attack_names}")

    rows: List[Dict[str, Any]] = []
    ts = _dt.datetime.now().isoformat(timespec="seconds")
    method_family = getattr(GenCls, "method_family", args.generator)
    SUBSAMPLED_ATTACKS = {"attribute_inference", "learning_mia"}
    for atk_name in attack_names:
        AttackCls = get_attack(atk_name)
        atk = AttackCls()
        # Optional subsampling for expensive attacks on large datasets.
        atk_train, atk_test = train_df, test_df
        if (
            args.attack_eval_subsample is not None
            and atk_name in SUBSAMPLED_ATTACKS
        ):
            sub_n = int(args.attack_eval_subsample)
            sub_rng = pd.Series(range(len(train_df))).sample(
                n=min(sub_n, len(train_df)), random_state=args.seed
            ).index
            atk_train = train_df.iloc[sub_rng].reset_index(drop=True)
            sub_rng = pd.Series(range(len(test_df))).sample(
                n=min(sub_n, len(test_df)), random_state=args.seed
            ).index
            atk_test = test_df.iloc[sub_rng].reset_index(drop=True)
            print(f"  [{atk_name}] subsampled train={len(atk_train)} test={len(atk_test)}")
        t_atk = time.time()
        try:
            res = atk.run(synth_df=synth_df, train_df=atk_train, test_df=atk_test,
                          meta=meta, seed=args.seed)
            err = None
        except Exception as exc:
            res = {"advantage": None, "auc": None, "worst_case_auc": None,
                   "extra": {"error": str(exc)[:300]}}
            err = type(exc).__name__
        dt = time.time() - t_atk
        print(f"  [{atk_name}] {dt:.1f}s  adv={res.get('advantage')}  auc={res.get('auc')}"
              + (f"  ERROR={err}" if err else ""))
        rows.append({
            "dataset": args.dataset,
            "generator": args.generator,
            "method_family": method_family,
            "epsilon": float(args.epsilon),
            "delta": float(args.delta),
            "seed": int(args.seed),
            "attack_name": atk_name,
            "advantage": res.get("advantage"),
            "auc": res.get("auc"),
            "worst_case_auc": res.get("worst_case_auc"),
            "extra_json": json.dumps(res.get("extra") or {}, default=str),
            "timestamp": ts,
        })

    # Per-run results too (handy for partial reruns).
    (run_dir / "attack_results.csv").write_text(
        pd.DataFrame(rows, columns=LONG_FORMAT_COLS).to_csv(index=False),
        encoding="utf-8",
    )

    # ---- 5. Append to long-format master ----
    long_csv = output_root / "long_format_results.csv"
    _append_long_rows(long_csv, rows)
    print(f"[run_one] appended {len(rows)} rows to {long_csv}")


if __name__ == "__main__":
    main()
