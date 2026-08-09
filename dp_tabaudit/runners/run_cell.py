"""Single grid cell: one (dataset, generator, epsilon, seed) → 5 attacks.

Env-agnostic: run_grid.py invokes this with the correct venv's python. All
stdout/stderr is also captured by run_grid into the per-cell log; this script
additionally tees a copy to outputs_v2/cell_logs/<cell_id>.log so a cell run
directly (not via the grid) is still logged.

Exit code 0 = all 5 attacks produced a result row. Exit 1 = generator or any
attack failed.

Reproducibility: private-pgm/aim.py's compile_workload -> downward_closure uses
sorted(set,key=len) whose tie-break depends on hash iteration order. Python
randomizes hash seeds per interpreter start unless PYTHONHASHSEED is set, so
outputs of AIM differ across subprocesses. The orchestrator (run_grid.py)
passes PYTHONHASHSEED=0 in the subprocess env; direct CLI invocations should
prefix the command with `PYTHONHASHSEED=0` for reproducible AIM output.
"""
from __future__ import annotations
import os as _os
import sys as _sys
if _os.environ.get("PYTHONHASHSEED") != "0":
    print("[run_cell] WARNING: PYTHONHASHSEED != 0; AIM output will NOT be "
          "reproducible across subprocess runs. Prefix with 'PYTHONHASHSEED=0'.",
          file=_sys.stderr)

import argparse
import datetime as _dt
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_tabaudit.datasets import get_dataset
from dp_tabaudit.generators import get_generator
from dp_tabaudit.attacks import get_attack, list_attacks
from dp_tabaudit.runners.grid_spec import (
    cell_id, SUBSAMPLE_DATASETS, ATTACK_EVAL_SUBSAMPLE,
)

LONG_FORMAT_COLS = [
    "dataset", "generator", "method_family",
    "epsilon", "delta", "seed",
    "attack_name", "advantage", "auc", "worst_case_auc",
    "extra_json", "timestamp",
]
DP_DIFFUSION_MAX_EPOCHS = 50
DP_DIFFUSION_EPS_FRACTION = 0.99  # stop when eps_spent >= target * this


class _Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()


def _fit_dp_diffusion_adaptive(GenCls, train_df, meta, epsilon, delta, seed):
    """Adaptive epoch stopping: train in increments, stop once the Opacus
    accountant reports eps_spent >= target*0.99 (cap DP_DIFFUSION_MAX_EPOCHS).
    """
    target = epsilon * DP_DIFFUSION_EPS_FRACTION
    # Coarse doubling schedule capped at the max.
    schedule = [5, 10, 20, 35, DP_DIFFUSION_MAX_EPOCHS]
    schedule = sorted({min(e, DP_DIFFUSION_MAX_EPOCHS) for e in schedule})
    gen = None
    for epochs in schedule:
        gen = GenCls(epochs=epochs)
        gen.fit(train_df, meta=meta, epsilon=epsilon, delta=delta, seed=seed)
        spent = gen.privacy_spent().get("epsilon", float("nan"))
        print(f"[run_cell] dp_diffusion epochs={epochs} eps_spent={spent:.4f} "
              f"(target*{DP_DIFFUSION_EPS_FRACTION}={target:.4f})")
        if spent >= target or epochs >= DP_DIFFUSION_MAX_EPOCHS:
            return gen
    return gen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--epsilon", type=float, required=True)
    ap.add_argument("--delta", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output-dir", default="outputs_v2", dest="output_dir")
    args = ap.parse_args()

    cid = cell_id(args.dataset, args.generator, args.epsilon, args.seed)
    out_root = REPO_ROOT / args.output_dir
    log_dir = out_root / "cell_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{cid}.log"

    log_fh = open(log_path, "w", encoding="utf-8")
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(real_out, log_fh)
    sys.stderr = _Tee(real_err, log_fh)

    rc = 0
    try:
        print(f"[run_cell] === {cid} === start {_dt.datetime.now().isoformat(timespec='seconds')}")
        ds = get_dataset(args.dataset)
        train_df = ds.load_train()
        test_df = ds.load_test()
        meta = dict(ds.meta())
        meta.setdefault("label_col", ds.label_col)
        meta.setdefault("sensitive_cols", list(ds.sensitive_cols))

        GenCls = get_generator(args.generator)
        method_family = getattr(GenCls, "method_family", args.generator)

        t_fit = time.time()
        if args.generator == "dp_diffusion":
            gen = _fit_dp_diffusion_adaptive(
                GenCls, train_df, meta, args.epsilon, args.delta, args.seed
            )
        else:
            gen = GenCls()
            gen.fit(train_df, meta=meta, epsilon=args.epsilon,
                    delta=args.delta, seed=args.seed)
        fit_s = time.time() - t_fit
        ps = gen.privacy_spent()
        eps_spent = ps.get("epsilon")
        print(f"[run_cell] fit done in {fit_s:.1f}s eps_spent={eps_spent}")

        n = len(train_df)
        synth_df = gen.sample(n)
        synth_dir = (out_root / "grid" / args.dataset / args.generator
                     / f"eps{args.epsilon}" / f"seed{args.seed}")
        synth_dir.mkdir(parents=True, exist_ok=True)
        synth_path = synth_dir / "synth.csv"
        synth_df.to_csv(synth_path, index=False)
        print(f"[run_cell] synth saved {synth_df.shape} -> {synth_path}")

        # Attack-eval subsampling for large datasets.
        atk_train, atk_test = train_df, test_df
        if args.dataset in SUBSAMPLE_DATASETS:
            k = min(ATTACK_EVAL_SUBSAMPLE, len(train_df))
            atk_train = train_df.sample(n=k, random_state=args.seed).reset_index(drop=True)
            k2 = min(ATTACK_EVAL_SUBSAMPLE, len(test_df))
            atk_test = test_df.sample(n=k2, random_state=args.seed).reset_index(drop=True)
            print(f"[run_cell] attack subsample train={len(atk_train)} test={len(atk_test)}")

        ts = _dt.datetime.now().isoformat(timespec="seconds")
        rows: List[Dict[str, Any]] = []
        n_attack_fail = 0
        for atk_name in list_attacks():
            atk = get_attack(atk_name)()
            t0 = time.time()
            try:
                res = atk.run(synth_df=synth_df, train_df=atk_train,
                              test_df=atk_test, meta=meta, seed=args.seed)
                err = None
            except Exception as exc:
                res = {"advantage": None, "auc": None, "worst_case_auc": None,
                       "extra": {"error": str(exc)[:300]}}
                err = type(exc).__name__
                n_attack_fail += 1
            dt = time.time() - t0
            print(f"[run_cell]   [{atk_name}] {dt:.1f}s adv={res.get('advantage')} "
                  f"auc={res.get('auc')}" + (f" ERR={err}" if err else ""))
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

        # Per-cell results file (idempotent re-write for this cell).
        (synth_dir / "attack_results.csv").write_text(
            pd.DataFrame(rows, columns=LONG_FORMAT_COLS).to_csv(index=False),
            encoding="utf-8",
        )

        # Append to the global long-format CSV, de-duplicating this cell's
        # prior rows so a re-run is idempotent.
        long_csv = out_root / "long_format_results.csv"
        new_df = pd.DataFrame(rows, columns=LONG_FORMAT_COLS)
        if long_csv.exists():
            prev = pd.read_csv(long_csv)
            mask = ~(
                (prev["dataset"] == args.dataset)
                & (prev["generator"] == args.generator)
                & (prev["epsilon"] == float(args.epsilon))
                & (prev["seed"] == int(args.seed))
            )
            combined = pd.concat([prev[mask], new_df], ignore_index=True)
        else:
            combined = new_df
        combined.to_csv(long_csv, index=False)

        # Emit a machine-readable summary line the grid driver greps for.
        print(f"[run_cell] RESULT eps_spent={eps_spent} "
              f"attacks_failed={n_attack_fail}")
        print(f"[run_cell] === {cid} === done")
        rc = 1 if n_attack_fail else 0
    except Exception:
        print("[run_cell] FATAL\n" + traceback.format_exc())
        rc = 1
    finally:
        sys.stdout = real_out
        sys.stderr = real_err
        log_fh.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
