# DP-TabAudit

DP-TabAudit accompanies a **manuscript under review** on corrected auditing of
differentially private synthetic tabular data. Two complementary instruments
separate population predictability from record-level disclosure: a fixed-QI
attribute-only predictor and a memorization-sensitive nearest-neighbor
predictor. A conditional membership-permutation null is calibrated by exact
hypergeometric tails or convolution, with explicit deterministic grid bounds
when a rational lattice is too large. AM2 and Bonferroni combine split-level
p-values under dependence, and fixed-profile audit sizing reports detectable
advantages rather than treating nonrejection as proof of no disclosure.

## Install

Python **3.11** is the reference runtime. Core inference, tests and all supplied
figure sources use `requirements.txt`:

```sh
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The pinned scientific versions match the local validation environment. Full
legacy generator training additionally uses its historical optional generator
backends; it is not required for the quick start, sufficient-count replay,
result inspection or manuscript figure generation.

## Quick start (under one minute)

Run from the repository root:

```python
from dp_tabaudit.inference import exact_null, am2, bonferroni

r = exact_null(N_k=[4, 3, 2], m_k=[2, 1, 2], C_k=[3, 2, 1], adv_obs=0.2)
print(r)  # p bounds, tau_alpha, null_mean, null_var, method
print(am2([0.01, 0.02, 0.03]))        # 0.04
print(bonferroni([0.01, 0.02, 0.03])) # 0.03
```

Scored classes and their denominators must be fixed under the specified null.
One-sided classes are supported with separate present-class counts per side.
`method` is `tails`, `lattice` or `grid`; use `p_upper` for conservative
inference. Dense lattices are retained up to 250000 positions. The fallback
grid is 1e-5, with support error exactly `K_act * 5e-6`; `tau_alpha` is the
original point quantile and can carry that support bound even when the
two-active-class p-value uses unrounded tails. See the function docstring.

## Check the artifact

```sh
python -m pytest -q
python scripts/smoke_grid_cell.py
python scripts/verify_bdma_results.py
python figures/make_figures.py figures/data figures/out
```

The smoke test scores a generated toy **nonprivate identity positive-control**
cell with both instruments, then replays a published MST cell from sufficient
counts. It writes no records and reproduces that cell's p-bounds, threshold and
moments within floating-point tolerance. Tests also cover the original
18-allocation exhaustive check, one-sided classes, three independent
20000-draw Monte Carlo checks and hand-checked p-mergers.

The supplied figure script runs unchanged and creates **10** figure stems
(PDF/EPS/TIFF), rather than the request's expected 11. No eleventh figure was
present in the script; [figures/README.md](figures/README.md) lists the outputs.
Generated `figures/out/` is ignored. Only figure code and aggregate CSVs are
committed; manuscript sources/PDFs and raw/synthetic records are excluded.

## Reproduction map

Timings below are approximate reference-host runtimes, not guarantees.
Full historical analyses require the original scored/release caches and
processed schemas; the public download helper does not recreate those caches.

| Manuscript item | Script | Original output snapshot | Approximate runtime |
| --- | --- | --- | --- |
| Toy audit and one published cell | `scripts/smoke_grid_cell.py` | console JSON | a few seconds |
| All requested headline numbers | `scripts/verify_bdma_results.py` | `results/verification/key_numbers.csv` | under one second |
| Configuration-level dependence correction | `scripts/phase8/phase8_s2.py` | `results/phase8/S2_config/` | minutes with cached predictions |
| Injection AM2/Bonferroni groups | `scripts/phase8/phase8_s3.py` | `results/phase8/S3_injection/` | cache dependent; minutes |
| Exact-null validation and normal errors | `scripts/phase9/phase9_t1_exact_v2.py` plus audit/finalize scripts | `results/phase9/T1_exact_null/` | about one minute with cached outcomes |
| Census-scale original run | `scripts/phase9/phase9_t2_run.py` | `results/phase9/T2_bigdata/` | about 55 minutes including preparation |
| Sharing/null study | `scripts/phase9/phase9_t3_cases.py` | `results/phase9/T3_nullsim/` | shard/profile dependent; 2000 null draws per case |
| Calibration runtime benchmark | `scripts/phase9/phase9_t5_bench_v2.py` | `results/phase9/T5_runtime/T5_runtime.csv` | about 11 minutes for the complete benchmark |
| Extended floors and predictions | `scripts/phase10/phase10_score.py`, `phase10_analyze_v2.py` | `results/phase10/` | about 40 minutes including validation/review |
| Existing-profile planning | `scripts/phase10/phase10_planning.py` | `results/phase10/P10_planning.csv` | seconds; no model training |
| Manuscript figures | `figures/make_figures.py` | ignored `figures/out/` | tens of seconds |

Detailed script provenance, portable `--project-root` options and final
entrypoints are in [scripts/README.md](scripts/README.md). Every copied script
retains its original scientific AST after path-only changes; source/export
hashes are in `scripts/SOURCE_MANIFEST.csv`. The old utility-confounded attack
module remains historical code: the corrected analyses are the Phase 5–10
scripts, and the current inference API is `dp_tabaudit.inference`.

## Data, results and denominators

[results/README.md](results/README.md) maps every copied result to its manuscript
item. Original result bytes are indexed by `results/SOURCE_MANIFEST.csv`.
[data/ledger.md](data/ledger.md) reconciles 900 planned / 845 completed / 55
skipped releases, target-level exclusions, injection/replication groups and the
separate census cohort. [data/README.md](data/README.md) links the official
public datasets and provides download commands; records stay outside Git.

The exact-null validation covers 2706 fixed cells; dynamic-denominator cells
remain explicitly excluded. Floor predictions are a mixed prospective
validation: full-grid fits are retrospective, and frozen extension forecasts
are weaker. The planning table retains Nacionality's degenerate source zeros
as warnings, not zero-sample recommendations.

## Reference hardware

Runtime measurements used an **AMD Ryzen 7 9700X, 8 cores, 32 GB RAM, Windows,
Python 3.11.9 and NumPy 2.4 (2.4.6)**. The original machine record is
`results/phase9/T5_runtime/HARDWARE.json`. Calibration time excludes shared
outcome/count preparation and is separate from synthetic-model training.

## License

The repository's existing license declaration is **MIT**. The incoming clone
did not contain a standalone `LICENSE` file; this update preserves the existing
declaration and does not introduce new license terms.

## How to cite

*Trustworthy and Scalable Auditing of Differentially Private Synthetic Data:
Separating Population Predictability from Record-Level Disclosure.*
