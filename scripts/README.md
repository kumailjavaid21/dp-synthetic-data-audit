# Preserved Phase 5–10 analysis scripts

`phase5/` through `phase10/` contain copied source scripts. Their first two
comment lines state the output family and a reproduction command. Shared
historical definitions are retained under `support/` and
`v3_revision/from_phase4_session/`. The flat `v3_revision/` dispatchers preserve
historical subprocess filenames; they add no numerical analysis.

Only path literals and a path-configuration bootstrap were changed. The
`nonpath_AST_identical` column of [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv)
checks that removing those path wrappers/bootstrap recovers the original
Python AST exactly. Original source and exported-source hashes are listed per
file. Scientific constants, tests, seeds, score definitions and convolution
logic are not rewritten. Earlier variants are retained for provenance; they
are not all the final producing entrypoints.

## Portable path options

Every archived script accepts `--project-root` (historical default
`D:\myproject`), `--python-executable` (historical scratch-environment Python),
and repeated `--path-map OLD=NEW`. These options are consumed before the
original scientific argument parser; other arguments pass through unchanged.
Pass absolute paths for a relocated workspace. Subprocesses inherit project
root and interpreter settings. For example:

```sh
python scripts/phase10/phase10_score.py --project-root /path/to/restored-workspace --python-executable /path/to/python --seed 101
```

This full scoring command requires the original cached releases, processed
data and saved split/order files. It is **not** a ten-minute quick start.
The repository excludes record-level artifacts, and downloading raw data does
not restore all historical caches. Use `scripts/smoke_grid_cell.py` for a small
end-to-end scoring/calibration check and published-count replay.

## Final producing entrypoints

| Phase/task | Scientific producer | Finalization / authoritative result |
| --- | --- | --- |
| 5 denominators, attribute panel, multiplicity, unsafe controls | `phase5/phase5_inventory_t1.py` and the `phase5/` task scripts; shared `t2_attr_panel`/`t4_evaluate` definitions in support | `results/phase5/`; authoritative selected filenames indexed in results/SOURCE_MANIFEST.csv |
| 6 injection alignment | `phase6/` scripts | `results/phase6/RELEASE_PLAN_v2.csv`, `GROUP_TABLE.csv` |
| 7 focal characterization / reproduction / fresh partition replication | `phase7/` scientific workers | latest `results/phase7/A_characterize/`, `B_reproduce/`, `C_replicate/` tables |
| 8 dependence-robust inference | `phase8/phase8_engine.py`, `phase8_s2.py`, `phase8_s3.py`, `phase8_s4.py` | `results/phase8/` |
| 9 exact-null implementation | `phase9/phase9_exact_v2.py` | library function bodies preserved in dp_tabaudit/_exact_null_phase9.py |
| 9 fixed-cell calibration | `phase9/phase9_t1_exact_v2.py` | t1 audit/finalize/strata/rare/scale-CI scripts; T1_cells_exact_v3.csv |
| 9 large-data scoring | `phase9/phase9_t2_data.py`, `phase9_t2_run.py --seed 101` (also 202,303) | `phase9_t2_manage_v2.py`, `phase9_t2_audit.py` |
| 9 null sharing simulation | `phase9/phase9_t3_cases.py` (dataset/generator/epsilon shards) | `phase9_t3_nullsim.py --summarize` |
| 9 exploratory joint test | `phase9/phase9_t4_joint_v4.py` | T4 calibration gate remains failed in some cases; not primary inference |
| 9 runtime | `phase9/phase9_t5_bench_v2.py` | T5_runtime.csv / T5_agreement.csv |
| 10 extension scoring | `phase10/phase10_score.py --seed 101` (also 202,303) | no refitting; fixed saved orders and cached releases |
| 10 prediction / planning / publication | `phase10/phase10_analyze_v2.py`, `phase10_planning.py`, `phase10_review.py` | final P10 tables and figure source v2 |

`phase9_pipeline_v6.py` is the single malformed, never-executed historical
prototype excluded from runnable copies; its original hash and reason are in
[EXCLUDED_NONRUNNABLE.csv](EXCLUDED_NONRUNNABLE.csv). The executed Phase 9
calibration uses version 2, not the speculative optimized version 3. Preparation
and source-recovery scripts are provenance; running them again is not required
to reproduce the published inference from already scored artifacts.
