"""Phase 5 grid orchestrator — resumable, idempotent, dual-venv dispatch.

Reads outputs_v2/grid_state.csv. For each actionable cell (PENDING or FAILED)
it dispatches run_cell.py via the generator's venv python, captures the result,
and updates the state CSV under a file lock.

Re-running is safe: DONE and SKIP cells are never re-executed. FAILED cells are
retried (subject to a per-cell retry budget in subphase F).
"""
from __future__ import annotations
import argparse
import datetime as _dt
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dp_tabaudit.runners.grid_spec import GENERATOR_TO_VENV

STATE_CSV = REPO_ROOT / "outputs_v2" / "grid_state.csv"
LOCK_PATH = REPO_ROOT / "outputs_v2" / "grid_state.csv.lock"
TIMEOUT_PER_GENERATOR = {
    "dp_diffusion": 4 * 3600,
    "dp_ctgan": 4 * 3600,
    "pate_gan": 4 * 3600,
    "dp_privbayes": 6 * 3600,  # O(d^2) BN structure learning
    "dp_aim": 6 * 3600,        # provisional (privbayes tier); tuned from 6C smoke
}
# Task 1: per-(generator, dataset) override for large high-dim slow cells.
# uci_bank_marketing eps=5 and acs_pums eps=5 were observed hitting the 1h
# probe timeout in 6I-2 without crashing (slow, not TYPE B). Bumped to 8h;
# a genuine hang on small/medium datasets is still caught quickly by the
# generator-default timeout.
TIMEOUT_PER_GENERATOR_DATASET = {
    ("dp_aim", "uci_bank_marketing"): 8 * 3600,
    ("dp_aim", "acs_pums"):            8 * 3600,
    # 9B: privbayes big-dataset seed 44/55 cells timed out at 6h under
    # concurrent-worker CPU contention; median for these was 3.6h in serial.
    # Bump to 8h to give headroom while the sharded launch runs.
    ("dp_privbayes", "acs_pums"):           8 * 3600,
    ("dp_privbayes", "uci_adult"):          8 * 3600,
    ("dp_privbayes", "uci_bank_marketing"): 8 * 3600,
}
DEFAULT_CELL_TIMEOUT_S = 4 * 3600
ACTIONABLE = {"PENDING", "FAILED"}
MAX_RETRIES = 2  # a cell may be attempted at most 1 + MAX_RETRIES times

try:
    from filelock import FileLock  # type: ignore
except Exception:  # filelock optional — degrade to a no-op CM
    class FileLock:  # type: ignore
        def __init__(self, *_a, **_k): ...
        def __enter__(self): return self
        def __exit__(self, *_a): return False


def _venv_python(generator: str) -> Path:
    venv = GENERATOR_TO_VENV.get(generator, "venv_opacus_new")
    return REPO_ROOT / venv / "Scripts" / "python.exe"


def _read_state() -> pd.DataFrame:
    return pd.read_csv(STATE_CSV, dtype={"started_at": str, "finished_at": str,
                                         "eps_spent": str, "error_msg": str})


def _update_cell(cell_id: str, **fields) -> None:
    with FileLock(str(LOCK_PATH)):
        df = _read_state()
        idx = df.index[df["cell_id"] == cell_id]
        if len(idx) == 0:
            return
        for k, v in fields.items():
            df.loc[idx, k] = v
        df.to_csv(STATE_CSV, index=False)


def _parse_eps_spent(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    m = re.findall(r"RESULT eps_spent=([0-9.eE+-]+|None)", txt)
    return m[-1] if m else ""


def _tail(log_path: Path, n_chars: int = 400) -> str:
    if not log_path.exists():
        return ""
    return log_path.read_text(encoding="utf-8", errors="ignore")[-n_chars:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-from", type=int, default=0, dest="start_from",
                    help="Skip the first N actionable cells (resume aid).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Run at most N cells this invocation.")
    ap.add_argument("--priority-mode", choices=["default", "validation_first"],
                    default="default", dest="priority_mode",
                    help="validation_first: run the eps=3.0/seed=11 cell of "
                         "every (dataset,generator) combo before the rest.")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="Print the cells that WOULD run, then exit.")
    ap.add_argument("--generators", default=None,
                    help="Comma-separated list of generators to include in the "
                         "actionable set (e.g. 'dp_privbayes,mst'). Phase 9B "
                         "shard filter; enforces disjoint slices across parallel "
                         "workers when combined with --datasets.")
    ap.add_argument("--datasets", default=None,
                    help="Comma-separated list of datasets to include. Combined "
                         "with --generators to define this worker's disjoint slice.")
    args = ap.parse_args()

    df = _read_state()
    # Lazily add a retries column for older state CSVs.
    if "retries" not in df.columns:
        df["retries"] = 0
        df.to_csv(STATE_CSV, index=False)
    df["retries"] = pd.to_numeric(df["retries"], errors="coerce").fillna(0).astype(int)
    # 6J-2: clamp_recovered column (TYPE B automatic recovery flag). Default False.
    if "clamp_recovered" not in df.columns:
        df["clamp_recovered"] = False
        df.to_csv(STATE_CSV, index=False)
    # FAILED cells that exhausted the retry budget are demoted to
    # FAILED_PERMANENT so they stop being actionable.
    exhausted = df[(df["status"] == "FAILED") & (df["retries"] >= MAX_RETRIES)]
    if len(exhausted):
        df.loc[exhausted.index, "status"] = "FAILED_PERMANENT"
        df.to_csv(STATE_CSV, index=False)
        print(f"[run_grid] {len(exhausted)} cell(s) demoted to "
              f"FAILED_PERMANENT (retry budget {MAX_RETRIES} exhausted)")
    actionable = df[df["status"].isin(ACTIONABLE)].reset_index(drop=True)

    # 9B shard filter: restrict to a subset of (generators, datasets) so
    # multiple orchestrators can run disjoint cell slices concurrently.
    if args.generators:
        gens = {g.strip() for g in args.generators.split(",") if g.strip()}
        actionable = actionable[actionable["generator"].isin(gens)].reset_index(drop=True)
        print(f"[run_grid] shard: --generators={sorted(gens)} -> {len(actionable)} actionable")
    if args.datasets:
        dss = {d.strip() for d in args.datasets.split(",") if d.strip()}
        actionable = actionable[actionable["dataset"].isin(dss)].reset_index(drop=True)
        print(f"[run_grid] shard: --datasets={sorted(dss)} -> {len(actionable)} actionable")

    if args.priority_mode == "validation_first":
        # Validation cell = (dataset, generator) at eps=3.0, seed=11. Bring all
        # such cells to the front (stable order) so 24 cells give full
        # (dataset x generator) coverage before the grid fills in.
        is_val = (
            (actionable["epsilon"].astype(float) == 3.0)
            & (actionable["seed"].astype(int) == 11)
        )
        val = actionable[is_val]
        rest = actionable[~is_val]
        actionable = pd.concat([val, rest], ignore_index=True)
        print(f"[run_grid] validation_first: {len(val)} validation cells "
              f"front-loaded, {len(rest)} cells after")

    actionable = actionable.iloc[args.start_from:]
    if args.limit is not None:
        actionable = actionable.iloc[: args.limit]

    if args.dry_run:
        print(f"[run_grid] DRY-RUN — {len(actionable)} cell(s) would run "
              f"(priority_mode={args.priority_mode}):")
        for j, (_, c) in enumerate(actionable.iterrows(), 1):
            print(f"  {j:3d}. {c['cell_id']}  "
                  f"[venv={_venv_python(c['generator']).parent.parent.name}]")
        return 0

    total_grid = len(df)
    n_to_run = len(actionable)
    print(f"[run_grid] {total_grid} cells total; {n_to_run} actionable this run "
          f"(start_from={args.start_from} limit={args.limit})")

    cell_times = []
    done = failed = 0
    for i, (_, cell) in enumerate(actionable.iterrows(), 1):
        cid = cell["cell_id"]
        gen = cell["generator"]
        venv_py = _venv_python(gen)
        log_path = REPO_ROOT / cell["log_path"]
        if not venv_py.exists():
            _update_cell(cid, status="FAILED",
                         error_msg=f"venv python missing: {venv_py}")
            failed += 1
            print(f"[run_grid] ({i}/{n_to_run}) {cid} FAILED (no venv)")
            continue

        _update_cell(cid, status="RUNNING",
                     started_at=_dt.datetime.now().isoformat(timespec="seconds"),
                     error_msg="")
        cmd = [
            str(venv_py),
            str(REPO_ROOT / "dp_tabaudit" / "runners" / "run_cell.py"),
            "--dataset", str(cell["dataset"]),
            "--generator", str(gen),
            "--epsilon", str(cell["epsilon"]),
            "--seed", str(int(cell["seed"])),
        ]
        cell_timeout = TIMEOUT_PER_GENERATOR_DATASET.get(
            (gen, str(cell["dataset"])),
            TIMEOUT_PER_GENERATOR.get(gen, DEFAULT_CELL_TIMEOUT_S),
        )
        print(f"[run_grid] ({i}/{n_to_run}) {cid} dispatch "
              f"[venv={venv_py.parent.parent.name}] "
              f"timeout={cell_timeout / 3600:.0f}h")
        t0 = time.time()
        # PYTHONHASHSEED=0 pins dict/set iteration order across subprocesses.
        # AIM's compile_workload -> downward_closure uses sorted(set,key=len) which
        # ties broken by hash order -> different clique enumeration per subprocess
        # under default random hash seed. See patch-evidence/6h1_hash_seed_diagnosis.
        # 8A-FIX (env-only): jaxlib 0.10.1's CPU backend crashes on certain tensor
        # shapes/dtypes with "XNNPACK operation failed: unsupported parameter".
        # The stand-alone --xla_cpu_use_xnnpack=false flag was insufficient; the
        # XNNPACK code is also reached via the fusion-emitter path, so BOTH have
        # to be disabled. Environment-only fix — no code path changed, so this is
        # numerics-neutral by construction (verified byte-identical on healthy
        # regression cells).
        import os as _os
        _cell_env = dict(_os.environ)
        _cell_env["PYTHONHASHSEED"] = "0"
        _prev_flags = _cell_env.get("XLA_FLAGS", "")
        _need_flags = "--xla_cpu_use_xnnpack=false --xla_cpu_use_fusion_emitters=false"
        _cell_env["XLA_FLAGS"] = (_prev_flags + " " + _need_flags).strip()
        try:
            proc = subprocess.run(
                cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                timeout=cell_timeout, env=_cell_env,
            )
            rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc = -1
            timed_out = True
        dt = time.time() - t0
        cell_times.append(dt)
        fin = _dt.datetime.now().isoformat(timespec="seconds")
        eps_spent = _parse_eps_spent(log_path)

        prev_retries = int(cell.get("retries", 0) or 0)
        if timed_out:
            _update_cell(cid, status="FAILED", finished_at=fin,
                         error_msg="TIMEOUT", eps_spent=eps_spent,
                         retries=prev_retries + 1)
            failed += 1
            status = f"FAILED(TIMEOUT, try {prev_retries + 1})"
        elif rc == 0:
            _update_cell(cid, status="DONE", finished_at=fin,
                         eps_spent=eps_spent, error_msg="")
            done += 1
            status = "DONE"
        else:
            # 6J-2: TYPE B automatic recovery retry for dp_aim cells.
            # Detection: rc != 0 AND generator == "dp_aim" AND the failure log
            # contains an "AIM_DIAG:" line (mid-run model NaN signature from
            # the instrumented aim.py). One recovery attempt with the tight
            # clamp (AIM_MU_CLAMP=1, AIM_MU_CLAMP_ABS=50; 6J-1 final).
            # Preserves the failure log as <cell>.log.typeb_fail so BOTH
            # the failure and recovery outcomes are on disk.
            log_txt = log_path.read_text(encoding="utf-8", errors="ignore") \
                if log_path.exists() else ""
            is_dp_aim = gen == "dp_aim"
            is_typeb_signature = "AIM_DIAG:" in log_txt and (
                "worst_approximated non-finite errors" in log_txt
                or "nonfinite_xest_cells" in log_txt
            )
            if is_dp_aim and is_typeb_signature:
                fail_log = log_path.with_suffix(log_path.suffix + ".typeb_fail")
                try:
                    if fail_log.exists():
                        fail_log.unlink()
                    log_path.replace(fail_log)
                except Exception as _exc:
                    print(f"[run_grid] {cid} could not archive typeb_fail log: {_exc}")
                # Recovery run: clamp env on top of the deterministic env.
                rec_env = dict(_cell_env)
                rec_env["AIM_MU_CLAMP"] = "1"
                rec_env["AIM_MU_CLAMP_ABS"] = "50"
                print(f"[run_grid] ({i}/{n_to_run}) {cid} TYPE B detected -> "
                      f"clamp-on recovery retry (A=50)")
                t0r = time.time()
                try:
                    proc_r = subprocess.run(
                        cmd, cwd=str(REPO_ROOT), capture_output=True, text=True,
                        timeout=cell_timeout, env=rec_env,
                    )
                    rc_r = proc_r.returncode
                    rec_timed_out = False
                except subprocess.TimeoutExpired:
                    rc_r = -1
                    rec_timed_out = True
                dt_r = time.time() - t0r
                fin_r = _dt.datetime.now().isoformat(timespec="seconds")
                eps_r = _parse_eps_spent(log_path)
                if not rec_timed_out and rc_r == 0:
                    _update_cell(cid, status="DONE", finished_at=fin_r,
                                 eps_spent=eps_r, error_msg="",
                                 clamp_recovered=True)
                    done += 1
                    status = f"DONE(clamp_recovered, {dt_r:.0f}s)"
                    print(f"[run_grid] ({i}/{n_to_run}) {cid} recovered "
                          f"under clamp A=50 (fail log preserved at {fail_log.name})")
                    # Skip the fall-through FAILED update.
                    print(f"[run_grid] ({i}/{n_to_run}) {cid} -> {status} "
                          f"({dt:.0f}s+{dt_r:.0f}s eps_spent={eps_r})")
                    continue
                else:
                    # Recovery ALSO failed. Restore the original failure log
                    # as the primary and mark as FAILED with typeb_recovery_failed.
                    err_msg = _tail(log_path).replace("\n", " ")[:200]
                    _update_cell(cid, status="FAILED", finished_at=fin_r,
                                 eps_spent=eps_r,
                                 error_msg=f"TYPE_B_RECOVERY_ALSO_FAILED: {err_msg}",
                                 retries=prev_retries + 1)
                    failed += 1
                    status = f"FAILED(TYPE B + recovery, try {prev_retries + 1})"
                    print(f"[run_grid] ({i}/{n_to_run}) {cid} -> {status} "
                          f"({dt:.0f}s+{dt_r:.0f}s)")
                    continue
            # Default FAILED handling (non-dp_aim or non-TYPE-B pattern).
            _update_cell(cid, status="FAILED", finished_at=fin,
                         eps_spent=eps_spent,
                         error_msg=_tail(log_path).replace("\n", " ")[:300],
                         retries=prev_retries + 1)
            failed += 1
            status = f"FAILED(try {prev_retries + 1})"

        print(f"[run_grid] ({i}/{n_to_run}) {cid} -> {status} "
              f"({dt:.0f}s eps_spent={eps_spent})")

        if i % 10 == 0 or i == n_to_run:
            avg = sum(cell_times) / len(cell_times) if cell_times else 0.0
            remaining = n_to_run - i
            eta_h = (remaining * avg) / 3600.0
            print(f"[run_grid] PROGRESS {done} done, {failed} failed, "
                  f"{remaining} left | avg {avg:.0f}s/cell | ETA {eta_h:.1f}h")

    print(f"[run_grid] finished this run: {done} done, {failed} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
