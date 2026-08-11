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
