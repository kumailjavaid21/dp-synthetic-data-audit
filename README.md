# Trustworthy Evaluation Framework for Differentially Private Synthetic Data

This repository accompanies a research paper that presents a trustworthy
evaluation framework (six machine-checked validity requirements) for auditing
differentially private (DP) synthetic data generators.

Our central finding: the widely used attribute-inference evaluation protocol
measures population-level predictability (utility) rather than record-level
disclosure risk (privacy). We provide a corrected member-vs-nonmember attack
with identity-release calibration.

Auditing a 900-cell grid over six generators, six datasets, and five privacy
budgets, we find:

- **No detectable record-level attribute leakage** from any DP generator
- **epsilon is orthogonal to leakage** within the tested range (slope = 0.00000)
- **The instrument detects verbatim-style memorization of as few as 5-10% of
  training records** (spiked-release ladder)
- **The null survives worst-case (outlier-record) and confidence-thresholded
  stress tests**, each with its own identity-release positive control
- **The null holds on 6/6 datasets** after extending the audit to three
  additional datasets (Phase 11 Track A)
- **The null holds under stronger attackers**: HistGradientBoosting
  attribute-inference attacker robust on identity-calibrated attributes
  (Phase 11 Track B)
- **The null holds under the faithful Annamalai et al. USENIX 2024 linear
  reconstruction LP attack** (Phase 11 Track B-2), which passes an identity /
  known-success validation gate before evaluation
- **Approximate-memorization detection floors** (Phase 11 Track C):
  exact-duplicate 5-10% of training records, partial-record 25-50%,
  sensitive-attribute-only >100% (undetectable)

## Repository Structure

```
.
├── README.md
├── data/
│   ├── 10E_calibration_ladder.csv          # Identity + non-private calibration
│   ├── 10E_dp_grid_aia.csv                 # Full DP grid AIA_advantage (840 rows)
│   ├── 10E4_eps_slope_on_aia.csv           # Per-attribute epsilon-slopes (36 triples)
│   ├── 10E4_full_output.txt                # epsilon-slope + F_tv + AIM-vs-legacy analysis
│   ├── 10F_detection_floor.csv             # Spike-ladder detection floor (540 rows)
│   ├── 10F_detection_floors.csv            # Per-attribute detection floors
│   ├── 10F_full_output.txt                 # 10F full analysis log
│   ├── 10G_worst_case_aia.csv              # Worst-case outlier AIA (4200 rows)
│   ├── 10G_identity_positive_control.csv         # Original identity control (pre-fix)
│   ├── 10G_identity_positive_control_FIXED.csv   # Fixed identity worst-case control
│   ├── 10G_full_output.txt                 # 10G analysis log
│   ├── 10G_fix_full_output.txt             # 10G fix analysis log
│   ├── 10H_low_coverage_aia.csv            # Per-seed low-coverage AIA (original)
│   ├── 10H_low_coverage_aia_POOLED.csv     # Seed-pooled low-coverage AIA
│   ├── 10H_ladder_positive_control.csv     # Identity + NP-CTGAN low-coverage control
│   ├── 10H_privbayes_dis_permutation.txt   # Permutation test on DIS outlier
│   ├── 10H_full_output.txt                 # 10H analysis log
│   ├── 10H_fix_full_output.txt             # 10H fix analysis log
│   ├── mia_eps_hat_all_cells.csv           # MIA operational privacy bounds
│   ├── attribute_inference_all_dumps.csv   # Old utility-confounded AIA metric
│   ├── 8C_f_tv_all_cells.csv               # F_tv reconstruction fidelity data
│   ├── 8E_1_high_cardinality_shuffle_ctrl.csv    # Shuffle-control validation
│   ├── 9D_claim_inventory_OLD_vs_NEW.txt   # Claim stability across grid versions
│   ├── 10_final_summary.txt                # Phase 10F/10G/10H final report
│   └── seed_coverage_table.csv             # Seeds completed per (gen, dataset)
├── scripts/
│   ├── analysis_10e.py                     # Main AIA: member-vs-nonmember + calibration
│   ├── analysis_10e4.py                    # epsilon-slope + F_tv correlation
│   ├── analysis_10f.py                     # Detection-floor spike ladder
│   ├── analysis_10g.py                     # Worst-case (outlier) record AIA
│   ├── analysis_10g_fix.py                 # Fix: identity worst-case positive control
│   ├── analysis_10h.py                     # Low-coverage / confidence-thresholded AIA
│   ├── analysis_10h_fix.py                 # Fix: seed-pooled + permutation test
│   ├── run_grid.py                         # Grid orchestrator
│   ├── init_grid_state.py                  # Grid state initializer
│   └── grid_spec.py                        # Grid specification
└── dp_tabaudit/                            # Harness implementation package
```

## Key Results

| Metric | Value |
|---|---|
| DP grid AIA_advantage (all 36 medians) | [-0.002, +0.007] |
| Identity calibration (pooled median) | +0.61 |
| epsilon-slope (median of 36 triples) | +0.00000 |
| Detection floor (strongest attributes) | 5% of training records |
| Detection floor (weakest attributes) | 10% of training records |
| MIA eps_hat_op (all generators, all epsilon) | ~= 0 |
| MIA identity calibration | up to +4.73 |

## Detection Threshold

NOISE_P99 = +0.0323, derived as the 99th percentile of |AIA_advantage|
over the 840-row DP grid.

## Reproducibility

All experiments are scripted and reproducible. The orchestrator dispatches cells
serially with per-cell timeout and automatic retry. The complete grid state is
tracked with file locking for concurrent-write safety. Exact library version
pins and random seeds are included in the repository.

**Scoped determinism note (Phase 11-0):** CPU marginal-based generators (MST,
AIM, PrivBayes) reproduce byte-for-byte across process restarts on the
reference host, verified by SHA256 comparison of `synth.csv`. CUDA-trained
generators (DP-CTGAN, DP-Diffusion) produce valid synthetic data with the
declared DP guarantee, but the specific training trajectory is not
byte-reproducible across restarts due to non-deterministic cuDNN reduction
kernels. All analyses in this repository read the exact on-disk `synth.csv`
files from which the reported numbers were computed; no reported number
depends on re-generating a CUDA-trained synth. Full note in
`data/reproducibility_determinism_note.txt`.

## License

This project is released under the MIT License.


## Artifact-to-paper mapping (Phase 10-11)

Each result CSV shipped with this repo, the paper section/table it supports, and the script
that produces it. All CSVs contain only aggregate results (no per-record raw data).

| CSV file | Paper section / table | Producing script |
|---|---|---|
| `data/10E_dp_grid_aia.csv` | Sec. Results, main null table | `scripts/analysis_10e.py` |
| `data/10E_calibration_ladder.csv` | Sec. Results, identity + non-private calibration | `scripts/analysis_10e.py` |
| `data/10E4_eps_slope_on_aia.csv` | Sec. Results, eps-slope table | `scripts/analysis_10e4.py` |
| `data/10F_detection_floor.csv` | Sec. Instrument sensitivity, spike-ladder curves | `scripts/analysis_10f.py` |
| `data/10F_detection_floors.csv` | Sec. Instrument sensitivity, per-attribute floor summary | `scripts/analysis_10f.py` |
| `data/10G_worst_case_aia.csv` | Sec. Worst-case selection stress test | `scripts/analysis_10g.py` |
| `data/10G_identity_positive_control_FIXED.csv` | Sec. Worst-case, identity positive control | `scripts/analysis_10g_fix.py` |
| `data/10H_low_coverage_aia_POOLED.csv` | Sec. Low-coverage stress test (seed-pooled) | `scripts/analysis_10h_fix.py` |
| `data/11A_dp_grid_aia_ci.csv` | Sec. Statistical reporting, per (gen, attr) 95% CIs | `scripts/analysis_11a_ci.py` |
| `data/11A_calibration_ci.csv` | Sec. Statistical reporting, calibration ladder CIs | `scripts/analysis_11a_ci.py` |
| `data/11A_detection_floor_ci.csv` | Sec. Statistical reporting, detection-floor CI check | `scripts/analysis_11a_ci.py` |
| `data/11B_attacker_robustness.csv` | Sec. Attacker robustness (knn1 / knn3 / knn5) | `scripts/analysis_11b_attackers.py` |

Bootstrap CIs use N_BOOT = 10000 percentile bootstrap with fixed seed 20260810. Detection
threshold NOISE_P99 = +0.0323 is the 99th percentile of |aia_advantage| over the 840-row DP
grid. Attackers in 11B are numpy brute-force 1-, 3-, and 5-nearest neighbours with
inverse-distance weighting for k > 1.

This repo intentionally does not include manuscript sources (`.tex`), MATLAB figure code
(`.m`), or any raw individual records / generator `synth.csv` outputs. See `.gitignore`.


## Phase 11 Extension Artifacts

Extension experiments strengthening the null result along four dimensions:
generalisation to additional datasets (Track A), attacker robustness with two
memorization-sensitive attackers (Track B), a faithful reimplementation of the
Annamalai et al. USENIX 2024 linear-reconstruction LP attack (Track B-2), and
a five-way approximate-memorization detection-floor ladder (Track C).

| CSV / TXT file | Evidence supported | Producing script |
|---|---|---|
| `data/11TA_identity_calibration.csv` | Track A: identity + non-private calibration on 3 additional datasets (oulad, uci_dropout, uci_heart_disease) | `scripts/analysis_11_track_a.py` |
| `data/11TA_excluded_attrs.csv` | Track A: sensitive attrs excluded by the calibration gate | `scripts/analysis_11_track_a.py` |
| `data/11TA_dp_grid_aia.csv` | Track A: DP-grid AIA_advantage on calibration-passing attrs | `scripts/analysis_11_track_a.py` |
| `data/11TA_dp_grid_ci.csv` | Track A: per (dataset, gen, attr) medians + 95% CIs | `scripts/analysis_11_track_a.py` |
| `data/11TA_eps_slope.csv` | Track A: per-triple d(AIA)/d(log eps) slopes | `scripts/analysis_11_track_a.py` |
| `data/11TA_stdout.txt` | Track A: full run log | `scripts/analysis_11_track_a.py` |
| `data/11TB_identity_calibration.csv` | Track B: GBDT + logistic-reconstruction identity calibration | `scripts/analysis_11_track_b.py` |
| `data/11TB_dp_grid_aia.csv` | Track B: DP-grid AIA under stronger attackers | `scripts/analysis_11_track_b.py` |
| `data/11TB_dp_grid_ci.csv` | Track B: per-triple medians + CIs | `scripts/analysis_11_track_b_report.py` |
| `data/11TB_eps_slope.csv` | Track B: per-triple eps-slopes | `scripts/analysis_11_track_b_report.py` |
| `data/11TB_report_output.txt` | Track B: summary and verdict table | `scripts/analysis_11_track_b_report.py` |
| `data/11TB2_validation.csv` | B-2: three-test validation gate (identity ACS, project data, marginals-only) | `scripts/annamalai_validate.py` |
| `data/11TB2_identity_calibration.csv` | B-2: identity calibration with the Annamalai LP attacker | `scripts/analysis_11_track_b2.py` |
| `data/11TB2_dp_grid_aia.csv` | B-2: DP-grid AIA + shuffle control under the LP attack | `scripts/analysis_11_track_b2.py` |
| `data/11TB2_dp_grid_ci.csv` | B-2: per-triple medians, CIs, and excess-over-shuffle | `scripts/analysis_11_track_b2.py` |
| `data/11TB2_eps_slope.csv` | B-2: per-triple eps-slopes under the LP attack | `scripts/analysis_11_track_b2.py` |
| `data/11TB2_report.txt` | B-2: validation + DP-grid verdict summary | `scripts/analysis_11_track_b2_report.py` |
| `data/11TC_ladder.csv` | Track C: raw cells for all five spike types x 6 pairs x 5 seeds x 7 fractions | `scripts/analysis_11_track_c.py` |
| `data/11TC_detection_floors.csv` | Track C: detection floor per (spike type, dataset, attr) | `scripts/analysis_11_track_c.py` |
| `data/11TC_median_ladder.csv` | Track C: median AIA per (spike type, dataset, attr, p) | `scripts/analysis_11_track_c.py` |
| `data/11TC_stdout.txt` | Track C: full run log incl. harness-gate results | `scripts/analysis_11_track_c.py` |
| `data/reproducibility_determinism_note.txt` | Phase 11-0: scoped-determinism reproducibility note | (documentation) |

Track B-2 additionally imports the reference LP solver and query-matrix
construction verbatim from the Annamalai et al. USENIX 2024 reference
implementation (`recon-synth`); the reimplementation is validated on the
authors' own ACS dataset before being run on our DP grid. Track B and B-2
use bootstrap percentile CIs with N_BOOT = 10000 and fixed seed 20260810.
Detection threshold NOISE_P99 = +0.0323 (same as Phase 10).

### Phase 11 headline numbers

| Test | Result |
|---|---|
| Track A: null holds on 6/6 datasets | max triple median +0.020, eps-slope median +0.00078 (CI incl. 0) |
| Track B: GBDT attacker, null holds | max triple median +0.021, calibrated on 7/15 attrs |
| Track B-2: faithful Annamalai LP attack, null holds | max triple median +0.027 (< NOISE_P99), max excess-over-shuffle +0.040, 4/72 CIs excl. 0 |
| Track C: exact-duplicate floor | 5-10% of training records (reproduces 10F exactly) |
| Track C: partial-record floor | 25-50% |
| Track C: sensitive-attribute-only floor | >100% (undetectable) |
