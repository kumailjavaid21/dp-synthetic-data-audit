"""Cross-generator smoke harness: (generators × datasets) grid.

Each (generator, dataset) cell is run as an isolated subprocess invoking
`python -m dp_tabaudit.runners.smoke_generator`, so a crash or a library
incompatibility in one cell does not abort the rest. Results are merged into
outputs_v2/cross_smoke_results.csv.

Environment note: dp_diffusion needs opacus>=1.4 while the smartnoise
generators (dp_ctgan, pate_gan) need opacus 0.14 — these cannot coexist in
one interpreter. cross_smoke.py does NOT switch environments; it records an
ENV_INCOMPATIBLE row when a generator's module failed to import in the active
env (see dp_tabaudit.generators._FAILED_IMPORTS). Run the harness once per
opacus env and concat the CSVs.

Usage:
    python -m dp_tabaudit.runners.cross_smoke \
        [--generators dp_ctgan,pate_gan,dp_privbayes,dp_diffusion] \
        [--datasets oulad,uci_heart_disease] [--epsilon 3.0] [--seed 11] \
        [--iters 20]
"""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ATTACKS = ["attribute_inference", "centroid_mia", "knn_mia", "learning_mia", "nn_sep"]

# Datasets where a generator structurally cannot run (documented constraints).
SKIP_CELLS = {
    # PATE-GAN: snsynth hardcodes num_teachers = floor(n/1000) -> 0 for n<1000.
    ("pate_gan", "uci_heart_disease"): "pate_gan requires n>=1000 (num_teachers)",
}

# Per-generator low-iteration settings for a fast structural smoke.
GEN_ITERS = {
    "dp_diffusion": 5,
    "dp_ctgan": 20,
    "pate_gan": 3,
    "dp_privbayes": 0,
}
# Keep PrivBayes fast in the cross-smoke (BN learning is O(d^2)).
GEN_KWARGS = {
    "dp_privbayes": {"max_features": 20},
}
# Small synth counts keep the attack stage quick.
N_SYNTH = {"oulad": 3000, "uci_heart_disease": 207}


def _generator_importable(generator: str) -> tuple[bool, str]:
    code = (
        "import json,sys;"
        "import dp_tabaudit.generators as g;"
        "fail=g._FAILED_IMPORTS;"
        f"reg=g.list_generators();"
        f"print(json.dumps({{'reg': reg, 'fail': fail}}))"
    )
    try:
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
        )
        line = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if not line:
            return False, f"probe_failed: {out.stderr[:200]}"
        info = json.loads(line[-1])
        if generator in info["reg"]:
            return True, ""
        return False, info["fail"].get(generator, "not registered")
    except Exception as exc:
        return False, f"probe_error: {exc}"


def _run_cell(
    generator: str, dataset: str, epsilon: float, seed: int,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"generator": generator, "dataset": dataset}
    skip_reason = SKIP_CELLS.get((generator, dataset))
    if skip_reason:
        row["status"] = "SKIP"
        row["error_msg"] = skip_reason
        return row

    ok, why = _generator_importable(generator)
    if not ok:
        row["status"] = "ENV_INCOMPATIBLE"
        row["error_msg"] = why[:300]
        return row

    iters = GEN_ITERS.get(generator, 10)
    n_synth = N_SYNTH.get(dataset)
    smoke_csv = REPO_ROOT / "outputs_v2" / f"{generator}_smoke.csv"
    cmd = [
        sys.executable, "-m", "dp_tabaudit.runners.smoke_generator",
        "--generator", generator,
        "--datasets", dataset,
        "--epsilon", str(epsilon),
        "--seed", str(seed),
        "--iters", str(iters),
    ]
    if n_synth is not None:
        cmd += ["--n-synth", str(n_synth)]
    if generator in GEN_KWARGS:
        cmd += ["--gen-kwargs", json.dumps(GEN_KWARGS[generator])]

    t0 = time.time()
    proc = subprocess.run(
        cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=5400,
    )
    row["wall_s"] = round(time.time() - t0, 1)
    if proc.returncode != 0:
        row["status"] = "FAIL"
        row["error_msg"] = (proc.stderr or proc.stdout)[-300:]
        return row

    # smoke_generator writes <generator>_smoke.csv with one row per dataset.
    if not smoke_csv.exists():
        row["status"] = "FAIL"
        row["error_msg"] = "smoke csv not produced"
        return row
    df = pd.read_csv(smoke_csv)
    df = df[df["dataset"] == dataset]
    if df.empty:
        row["status"] = "FAIL"
        row["error_msg"] = "no row for dataset in smoke csv"
        return row
    r = df.iloc[-1].to_dict()
    row["status"] = r.get("status", "?")
    row["fit_time_s"] = r.get("fit_time_s")
    row["sample_time_s"] = r.get("sample_time_s")
    row["eps_spent"] = r.get("eps_spent")
    row["delta_spent"] = r.get("delta_spent")
    for atk in ATTACKS:
        row[f"adv_{atk}"] = r.get(f"adv_{atk}")
    if r.get("status") == "fail":
        row["error_msg"] = str(r.get("error_msg", ""))[:300]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--generators",
        default="dp_diffusion,dp_ctgan,pate_gan,dp_privbayes",
    )
    ap.add_argument("--datasets", default="oulad,uci_heart_disease")
    ap.add_argument("--epsilon", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    gens = [g.strip() for g in args.generators.split(",") if g.strip()]
    dsets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    rows: List[Dict[str, Any]] = []
    for g in gens:
        for d in dsets:
            print(f"\n=== cross_smoke: {g} × {d} ===")
            rec = _run_cell(g, d, args.epsilon, args.seed)
            print(f"  -> {rec.get('status')} "
                  f"fit={rec.get('fit_time_s')} eps={rec.get('eps_spent')} "
                  f"{rec.get('error_msg','')}")
            rows.append(rec)

    out = REPO_ROOT / "outputs_v2" / "cross_smoke_results.csv"
    new_df = pd.DataFrame(rows)
    # Upsert into any existing CSV so a per-env run (opacus 0.x vs 1.x) does
    # not clobber the other env's rows. Key = (generator, dataset), keep last.
    if out.exists():
        prev = pd.read_csv(out)
        merged = pd.concat([prev, new_df], ignore_index=True)
        merged = merged.drop_duplicates(
            subset=["generator", "dataset"], keep="last"
        ).reset_index(drop=True)
    else:
        merged = new_df
    merged.to_csv(out, index=False)
    print(f"\n[cross_smoke] wrote {len(new_df)} new rows; "
          f"{len(merged)} total -> {out}")
    # Pretty console table (full merged grid).
    cols = ["generator", "dataset", "status", "fit_time_s", "sample_time_s",
            "eps_spent", "adv_attribute_inference", "adv_centroid_mia",
            "adv_knn_mia", "adv_learning_mia", "adv_nn_sep"]
    present = [c for c in cols if c in merged.columns]
    print(merged[present].to_string(index=False))


if __name__ == "__main__":
    main()
