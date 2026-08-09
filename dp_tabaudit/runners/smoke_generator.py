"""Fast smoke harness for a single generator across a couple of datasets.

Usage:
    python -m dp_tabaudit.runners.smoke_generator --generator dp_ctgan \
        [--datasets oulad,uci_heart_disease] [--epsilon 3.0] [--seed 11]
        [--iters 100] [--n-synth N] [--skip-attacks]

For each (generator, dataset) combo it prints fit time, sample time, eps_spent,
and (unless --skip-attacks) every Attack's advantage. Writes one CSV row per
combo to outputs_v2/<generator>_smoke.csv.
"""
from __future__ import annotations
import argparse
import datetime as _dt
import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.generators import get_generator
from dp_tabaudit.attacks import get_attack, list_attacks


def _coerce_attack_advantage(name: str, res: Dict[str, Any]) -> float | None:
    adv = res.get("advantage")
    return None if adv is None else float(adv)


def smoke_one(
    *,
    generator: str,
    dataset: str,
    epsilon: float,
    delta: float,
    seed: int,
    iters: int,
    n_synth: int | None,
    skip_attacks: bool,
    gen_kwargs: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "generator": generator,
        "dataset": dataset,
        "epsilon_target": epsilon,
        "delta": delta,
        "seed": seed,
        "iters": iters,
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    try:
        ds = get_dataset(dataset)
        train_df = ds.load_train()
        test_df = ds.load_test()
        meta = dict(ds.meta())
        meta.setdefault("label_col", ds.label_col)
        meta.setdefault("sensitive_cols", list(ds.sensitive_cols))

        GenCls = get_generator(generator)
        # Per-family naming: dp_diffusion takes epochs, smartnoise/PrivBayes
        # take iterations. We accept either via **kwargs in the generator ctor.
        gen = GenCls(epochs=iters, iterations=iters, **(gen_kwargs or {}))

        t0 = time.time()
        gen.fit(train_df, meta=meta, epsilon=epsilon, delta=delta, seed=seed)
        fit_s = time.time() - t0
        record["fit_time_s"] = round(fit_s, 2)

        t1 = time.time()
        n = n_synth if n_synth is not None else len(train_df)
        synth_df = gen.sample(n)
        record["sample_time_s"] = round(time.time() - t1, 2)
        record["sample_rows"] = int(len(synth_df))
        record["sample_cols"] = int(synth_df.shape[1])
        ps = gen.privacy_spent()
        record["eps_spent"] = ps.get("epsilon")
        record["delta_spent"] = ps.get("delta")

        if not skip_attacks:
            for atk_name in list_attacks():
                AttackCls = get_attack(atk_name)
                atk = AttackCls()
                try:
                    res = atk.run(synth_df=synth_df, train_df=train_df,
                                  test_df=test_df, meta=meta, seed=seed)
                    record[f"adv_{atk_name}"] = _coerce_attack_advantage(atk_name, res)
                    record[f"auc_{atk_name}"] = res.get("auc")
                except Exception as exc:
                    record[f"adv_{atk_name}"] = None
                    record[f"auc_{atk_name}"] = None
                    record[f"err_{atk_name}"] = type(exc).__name__

        record["status"] = "ok"
    except Exception as exc:
        record["status"] = "fail"
        record["error_type"] = type(exc).__name__
        record["error_msg"] = str(exc)[:300]
        record["traceback"] = traceback.format_exc()[:1500]
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", required=True)
    ap.add_argument(
        "--datasets", default="oulad,uci_heart_disease",
        help="Comma-separated dataset names",
    )
    ap.add_argument("--epsilon", type=float, default=3.0)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--n-synth", type=int, default=None, dest="n_synth")
    ap.add_argument("--skip-attacks", action="store_true", dest="skip_attacks")
    ap.add_argument("--output-dir", default="outputs_v2", dest="output_dir")
    ap.add_argument(
        "--gen-kwargs", default="", dest="gen_kwargs",
        help='JSON dict of extra generator constructor kwargs, e.g. \'{"max_features": 20}\'',
    )
    args = ap.parse_args()
    gen_kwargs = json.loads(args.gen_kwargs) if args.gen_kwargs else {}

    datasets: List[str] = [s.strip() for s in args.datasets.split(",") if s.strip()]
    rows: List[Dict[str, Any]] = []
    for ds in datasets:
        print(f"\n=== smoke: {args.generator} on {ds} ===")
        rec = smoke_one(
            generator=args.generator,
            dataset=ds,
            epsilon=args.epsilon,
            delta=args.delta,
            seed=args.seed,
            iters=args.iters,
            n_synth=args.n_synth,
            skip_attacks=args.skip_attacks,
            gen_kwargs=gen_kwargs,
        )
        rows.append(rec)
        keys = ("status", "fit_time_s", "sample_time_s", "eps_spent",
                "adv_attribute_inference", "adv_centroid_mia",
                "adv_knn_mia", "adv_learning_mia", "adv_nn_sep",
                "error_type", "error_msg")
        for k in keys:
            if k in rec:
                print(f"  {k}: {rec[k]}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{args.generator}_smoke.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"\n[smoke] wrote {len(rows)} rows -> {out_csv}")


if __name__ == "__main__":
    main()
