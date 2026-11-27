# Results and manuscript item map

Original selected results are byte-for-byte source copies; their SHA-256 values
and original research paths are in [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv).
Numeric version suffixes are preserved. Development versions and record-level
caches are not relabelled as final evidence. `NOT COMPUTED` rows and their reasons
remain in the published files.

| Manuscript item | Primary files | Interpretation |
| --- | --- | --- |
| Cohort denominators and quarantine | `phase5/T1_denominators/`, `../data/ledger_cells.csv` | Release counts and target-level exclusions are different denominators. |
| Corrected attribute panel | `phase5/T2_attr_panel/` | Retained instrument scores, nulls and group diagnostics. |
| Injection positive controls | `phase6/RELEASE_PLAN_v2.csv`, `phase6/GROUP_TABLE.csv`, `phase8/S3_injection/S3_group_pvalues.csv` | Phase 8 AM2 is primary; original independent-seed comparisons remain for provenance. |
| Focal rare-class characterization/replication | `phase7/A_characterize/`, `phase7/B_reproduce/`, `phase7/C_replicate/`, `phase8/S4_replication/` | Separate original-pool reuse from fresh membership-partition replication. |
| Dependence-robust configuration inference | `phase8/S2_config/S2_config_pvalues_memorization.csv`, `phase8/S2_config/S2_config_pvalues_attribute.csv`, `phase8/S2_config/S2_old_vs_new.csv` | 82 memorization and 49 attribute configurations, 131 total; retain multiplicity columns. |
| Sharing/null-study false-rejection rates | `phase9/T3_nullsim/T3_rejection_rates.csv`, `phase9/T3_nullsim/T3_rate_ranges_v2.csv` | 24 cases/design/method, both alpha levels. Joint-design inference is exploratory. |
| Exact-null validation | `phase9/T1_exact_null/T1_cells_exact_v3.csv`, `phase9/T1_exact_null/T1_validation_v3.csv`, `phase9/T1_exact_null/T1_class_variance_v2.csv` | 2,706 fixed cells (986 attribute, 1,720 memorization); 79 dynamic-denominator cells remain NOT COMPUTED. |
| Normal approximation/rare-class errors | `phase9/T1_exact_null/T1_normal_failure_by_rare.csv`, `phase9/T1_exact_null/T1_cells_exact_v3.csv`, rare-dominance CSVs | Per-cell normal errors and rare-class variance shares are preserved. |
| Threshold scaling | `phase9/figures/fig_scale_law_source_v2.csv`, `phase9/T2_bigdata/T2_tau_vs_n_v2.csv` | Centred median-curve slopes and individual nested-size slopes are distinct summaries. |
| Runtime | `phase9/T5_runtime/T5_runtime.csv`, `phase9/T5_runtime/T5_agreement.csv`, `phase9/T5_runtime/HARDWARE.json` | Calibration timings after shared outcome/count preparation; do not conflate with model training. |
| Census-scale detection floor | `phase10/P10_floors.csv`, `phase10/P10_combined.csv`, `phase10/P10_cells.csv` | AM2 primary, Bonferroni secondary, individual split counts descriptive. |
| Floor prediction validation | `phase10/P10_prediction_by_split.csv`, `phase10/P10_prediction_agreement.csv`, `phase10/P10_frozen_extension_agreement.csv` | Full-grid fit is retrospective; frozen extension forecasts validate prospective use less strongly. |
| Audit sizing | `phase10/P10_planning.csv`, `phase9/T1_exact_null/T1_MDA_v2.csv` | alpha=.05, beta=.20, n per side; preserve Nacionality's degenerate source-zero warning. |
| All manuscript figure inputs | `../figures/data/` and `phase9/figures/`, `phase10/figures/` | The supplied figure source is unchanged; it produces 10 figure stems, not the requested 11. |
| Requested headline checks | `verification/key_numbers.csv` | All requested numbers match; this verification table does not replace original result files. |

The Phase 9 corpus contains the shared-record null-study used by the Phase 8
dependence discussion; it is stored under its actual producing phase, not
renamed as a newly performed Phase 8 experiment. The joint test's calibration
gate did not pass in all cases (`phase9/T4_jointtest/T4_STATUS.json`), so its
results remain explicitly exploratory.

The three methods in the runtime table use the same input profiles, but their
Monte Carlo budgets and approximation modes are recorded per row. Exact/grid
p-values use the conservative upper bound. Nonrejection is a statement about
this audit's detection ability, not proof of zero disclosure.

## Complete original-file index

| file | manuscript_item |
| --- | --- |
| [phase5/T1_denominators/T1a_attr_cells_classified_v2.csv](phase5/T1_denominators/T1a_attr_cells_classified_v2.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1a_counts_v2.csv](phase5/T1_denominators/T1a_counts_v2.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1a_missing_releases.csv](phase5/T1_denominators/T1a_missing_releases.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1b_counts.csv](phase5/T1_denominators/T1b_counts.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1b_quarantined_cells.csv](phase5/T1_denominators/T1b_quarantined_cells.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1c_exceedances.csv](phase5/T1_denominators/T1c_exceedances.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1c_group_recomputed.csv](phase5/T1_denominators/T1c_group_recomputed.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1c_original_group_decisions.csv](phase5/T1_denominators/T1c_original_group_decisions.csv) | Phase 5: T1_denominators |
| [phase5/T1_denominators/T1c_release_details.csv](phase5/T1_denominators/T1c_release_details.csv) | Phase 5: T1_denominators |
| [phase5/T2_attr_panel/T2_attr_panel_reproduced.csv](phase5/T2_attr_panel/T2_attr_panel_reproduced.csv) | Phase 5: T2_attr_panel |
| [phase5/T2_attr_panel/T2_config_exceedance.csv](phase5/T2_attr_panel/T2_config_exceedance.csv) | Phase 5: T2_attr_panel |
| [phase5/T2_attr_panel/T2_errors_by_group.csv](phase5/T2_attr_panel/T2_errors_by_group.csv) | Phase 5: T2_attr_panel |
| [phase5/T2_attr_panel/T2_null_seeds.csv](phase5/T2_attr_panel/T2_null_seeds.csv) | Phase 5: T2_attr_panel |
| [phase5/T2_attr_panel/T2_old_reconstruction_by_generator.csv](phase5/T2_attr_panel/T2_old_reconstruction_by_generator.csv) | Phase 5: T2_attr_panel |
| [phase5/T2_attr_panel/T2_perdataset_tau.csv](phase5/T2_attr_panel/T2_perdataset_tau.csv) | Phase 5: T2_attr_panel |
| [phase5/T2_attr_panel/T2_phase4_unloadable_cells.csv](phase5/T2_attr_panel/T2_phase4_unloadable_cells.csv) | Phase 5: T2_attr_panel |
| [phase5/T3_multiplicity/T3_config_pvalues_attribute_v3.csv](phase5/T3_multiplicity/T3_config_pvalues_attribute_v3.csv) | Phase 5: T3_multiplicity |
| [phase5/T3_multiplicity/T3_config_pvalues_memorization_v2.csv](phase5/T3_multiplicity/T3_config_pvalues_memorization_v2.csv) | Phase 5: T3_multiplicity |
| [phase5/T3_multiplicity/T3_joint_seeds.csv](phase5/T3_multiplicity/T3_joint_seeds.csv) | Phase 5: T3_multiplicity |
| [phase5/T3_multiplicity/T3_label_coding_diagnostic.csv](phase5/T3_multiplicity/T3_label_coding_diagnostic.csv) | Phase 5: T3_multiplicity |
| [phase5/T3_multiplicity/T3_sanity_attribute.csv](phase5/T3_multiplicity/T3_sanity_attribute.csv) | Phase 5: T3_multiplicity |
| [phase5/T3_multiplicity/T3_sanity_memorization.csv](phase5/T3_multiplicity/T3_sanity_memorization.csv) | Phase 5: T3_multiplicity |
| [phase5/T3_multiplicity/T3_summary_v2.csv](phase5/T3_multiplicity/T3_summary_v2.csv) | Phase 5: T3_multiplicity |
| [phase5/T4_unsafe_v2/T4_detection_floors_v2.csv](phase5/T4_unsafe_v2/T4_detection_floors_v2.csv) | Phase 5: T4_unsafe_v2 |
| [phase5/T4_unsafe_v2/T4_exceedance_counts_v2.csv](phase5/T4_unsafe_v2/T4_exceedance_counts_v2.csv) | Phase 5: T4_unsafe_v2 |
| [phase5/T4_unsafe_v2/T4_groups_v2.csv](phase5/T4_unsafe_v2/T4_groups_v2.csv) | Phase 5: T4_unsafe_v2 |
| [phase5/T4_unsafe_v2/T4_null_seeds.csv](phase5/T4_unsafe_v2/T4_null_seeds.csv) | Phase 5: T4_unsafe_v2 |
| [phase5/T4_unsafe_v2/T4_per_release_v2.csv](phase5/T4_unsafe_v2/T4_per_release_v2.csv) | Phase 5: T4_unsafe_v2 |
| [phase5/T4_unsafe_v2/T4_release_inventory.csv](phase5/T4_unsafe_v2/T4_release_inventory.csv) | Phase 5: T4_unsafe_v2 |
| [phase5/T4_unsafe_v2/T4_target_quarantine.csv](phase5/T4_unsafe_v2/T4_target_quarantine.csv) | Phase 5: T4_unsafe_v2 |
| [phase6/CELL_SCORES_v2.csv](phase6/CELL_SCORES_v2.csv) | Phase 6: CELL_SCORES_v2 |
| [phase6/CONTROL_GROUP_FPR.csv](phase6/CONTROL_GROUP_FPR.csv) | Phase 6: CONTROL_GROUP_FPR |
| [phase6/DETECTION_FLOORS.csv](phase6/DETECTION_FLOORS.csv) | Phase 6: DETECTION_FLOORS |
| [phase6/DISAGREEMENTS.csv](phase6/DISAGREEMENTS.csv) | Phase 6: DISAGREEMENTS |
| [phase6/GROUP_TABLE.csv](phase6/GROUP_TABLE.csv) | Phase 6: GROUP_TABLE |
| [phase6/IDENTITY_CELL_CHECK.csv](phase6/IDENTITY_CELL_CHECK.csv) | Phase 6: IDENTITY_CELL_CHECK |
| [phase6/IDENTITY_GROUP_CHECK.csv](phase6/IDENTITY_GROUP_CHECK.csv) | Phase 6: IDENTITY_GROUP_CHECK |
| [phase6/RELEASE_PLAN_v2.csv](phase6/RELEASE_PLAN_v2.csv) | Phase 6: RELEASE_PLAN_v2 |
| [phase6/RELEASE_REPRODUCTION_v2.csv](phase6/RELEASE_REPRODUCTION_v2.csv) | Phase 6: RELEASE_REPRODUCTION_v2 |
| [phase6/phase6_group_pvalues.csv](phase6/phase6_group_pvalues.csv) | Phase 6: phase6_group_pvalues |
| [phase7/A_characterize/A_actual_class_counts.csv](phase7/A_characterize/A_actual_class_counts.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_attribute_centered_class_contributions.csv](phase7/A_characterize/A_attribute_centered_class_contributions.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_attribute_class_null_centres.csv](phase7/A_characterize/A_attribute_class_null_centres.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_by_epsilon.csv](phase7/A_characterize/A_by_epsilon.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_by_seed.csv](phase7/A_characterize/A_by_seed.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_cells.csv](phase7/A_characterize/A_cells.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_class_contributions.csv](phase7/A_characterize/A_class_contributions.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_concentration.csv](phase7/A_characterize/A_concentration.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_configuration_class_contributions.csv](phase7/A_characterize/A_configuration_class_contributions.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_encoding_aliases.csv](phase7/A_characterize/A_encoding_aliases.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_encoding_dictionaries.csv](phase7/A_characterize/A_encoding_dictionaries.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_focal_class_support.csv](phase7/A_characterize/A_focal_class_support.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_key_metrics.csv](phase7/A_characterize/A_key_metrics.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_sensitivity_attribute.csv](phase7/A_characterize/A_sensitivity_attribute.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_sensitivity_memorization.csv](phase7/A_characterize/A_sensitivity_memorization.csv) | Phase 7: A_characterize |
| [phase7/A_characterize/A_split_support.csv](phase7/A_characterize/A_split_support.csv) | Phase 7: A_characterize |
| [phase7/B_reproduce/B_attribute_family_updated.csv](phase7/B_reproduce/B_attribute_family_updated.csv) | Phase 7: B_reproduce |
| [phase7/B_reproduce/B_direct_validation.csv](phase7/B_reproduce/B_direct_validation.csv) | Phase 7: B_reproduce |
| [phase7/B_reproduce/B_pvalues.csv](phase7/B_reproduce/B_pvalues.csv) | Phase 7: B_reproduce |
| [phase7/B_reproduce/B_seeds.csv](phase7/B_reproduce/B_seeds.csv) | Phase 7: B_reproduce |
| [phase7/C_replicate/C_completion_check.csv](phase7/C_replicate/C_completion_check.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_csv_roundtrip_validation.csv](phase7/C_replicate/C_csv_roundtrip_validation.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_early_csv_roundtrip_check.csv](phase7/C_replicate/C_early_csv_roundtrip_check.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_failures.csv](phase7/C_replicate/C_failures.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_ledger_validation.csv](phase7/C_replicate/C_ledger_validation.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_new_seed_cells_v2.csv](phase7/C_replicate/C_new_seed_cells_v2.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_permutation_seeds.csv](phase7/C_replicate/C_permutation_seeds.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_replication_tests_v3.csv](phase7/C_replicate/C_replication_tests_v3.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_semantic_diagnostic.csv](phase7/C_replicate/C_semantic_diagnostic.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_semantic_seeds.csv](phase7/C_replicate/C_semantic_seeds.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_split_audit.csv](phase7/C_replicate/C_split_audit.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_split_precheck.csv](phase7/C_replicate/C_split_precheck.csv) | Phase 7: C_replicate |
| [phase7/C_replicate/C_worker_times.csv](phase7/C_replicate/C_worker_times.csv) | Phase 7: C_replicate |
| [phase7/VERDICTS.csv](phase7/VERDICTS.csv) | Phase 7: VERDICTS |
| [phase8/S1_split_audit/S1_code_locations.csv](phase8/S1_split_audit/S1_code_locations.csv) | Phase 8: S1_split_audit |
| [phase8/S1_split_audit/S1_cohorts.csv](phase8/S1_split_audit/S1_cohorts.csv) | Phase 8: S1_split_audit |
| [phase8/S1_split_audit/S1_fresh_vs_primary.csv](phase8/S1_split_audit/S1_fresh_vs_primary.csv) | Phase 8: S1_split_audit |
| [phase8/S1_split_audit/S1_overlap.csv](phase8/S1_split_audit/S1_overlap.csv) | Phase 8: S1_split_audit |
| [phase8/S1_split_audit/S1_split_metadata.csv](phase8/S1_split_audit/S1_split_metadata.csv) | Phase 8: S1_split_audit |
| [phase8/S2_config/S2_Nacionality_focus.csv](phase8/S2_config/S2_Nacionality_focus.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_config_pvalues_attribute.csv](phase8/S2_config/S2_config_pvalues_attribute.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_config_pvalues_memorization.csv](phase8/S2_config/S2_config_pvalues_memorization.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_failures_attribute.csv](phase8/S2_config/S2_failures_attribute.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_failures_memorization.csv](phase8/S2_config/S2_failures_memorization.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_missing_cache_attribute.csv](phase8/S2_config/S2_missing_cache_attribute.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_missing_cache_memorization.csv](phase8/S2_config/S2_missing_cache_memorization.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_old_vs_new.csv](phase8/S2_config/S2_old_vs_new.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_seed_pvalues_attribute.csv](phase8/S2_config/S2_seed_pvalues_attribute.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_seed_pvalues_memorization.csv](phase8/S2_config/S2_seed_pvalues_memorization.csv) | Phase 8: S2_config |
| [phase8/S2_config/S2_summary.csv](phase8/S2_config/S2_summary.csv) | Phase 8: S2_config |
| [phase8/S3_injection/S3_claim_comparison.csv](phase8/S3_injection/S3_claim_comparison.csv) | Phase 8: S3_injection |
| [phase8/S3_injection/S3_claim_f025.csv](phase8/S3_injection/S3_claim_f025.csv) | Phase 8: S3_injection |
| [phase8/S3_injection/S3_detection_floors.csv](phase8/S3_injection/S3_detection_floors.csv) | Phase 8: S3_injection |
| [phase8/S3_injection/S3_group_pvalues.csv](phase8/S3_injection/S3_group_pvalues.csv) | Phase 8: S3_injection |
| [phase8/S3_injection/S3_seed_pvalues.csv](phase8/S3_injection/S3_seed_pvalues.csv) | Phase 8: S3_injection |
| [phase8/S4_replication/S4_seed_pvalues.csv](phase8/S4_replication/S4_seed_pvalues.csv) | Phase 8: S4_replication |
| [phase8/S4_replication/S4_tests.csv](phase8/S4_replication/S4_tests.csv) | Phase 8: S4_replication |
| [phase9/T1_exact_null/T1_MDA_v2.csv](phase9/T1_exact_null/T1_MDA_v2.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_cells_exact_v3.csv](phase9/T1_exact_null/T1_cells_exact_v3.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_class_variance_v2.csv](phase9/T1_exact_null/T1_class_variance_v2.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_config_rare_dominance.csv](phase9/T1_exact_null/T1_config_rare_dominance.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_exceedance_vs_rare_v2.csv](phase9/T1_exact_null/T1_exceedance_vs_rare_v2.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_finer_strata.csv](phase9/T1_exact_null/T1_finer_strata.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_normal_failure_by_rare.csv](phase9/T1_exact_null/T1_normal_failure_by_rare.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_rare_class_v2.csv](phase9/T1_exact_null/T1_rare_class_v2.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_rare_dominance_contingency.csv](phase9/T1_exact_null/T1_rare_dominance_contingency.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_scale_law_v3.csv](phase9/T1_exact_null/T1_scale_law_v3.csv) | Phase 9: T1_exact_null |
| [phase9/T1_exact_null/T1_validation_v3.csv](phase9/T1_exact_null/T1_validation_v3.csv) | Phase 9: T1_exact_null |
| [phase9/T2_bigdata/SEED_LEDGER.csv](phase9/T2_bigdata/SEED_LEDGER.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_AM2_compact_v2.csv](phase9/T2_bigdata/T2_AM2_compact_v2.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_cells_v2.csv](phase9/T2_bigdata/T2_cells_v2.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_coverage_v2.csv](phase9/T2_bigdata/T2_coverage_v2.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_detection_floor_v4.csv](phase9/T2_bigdata/T2_detection_floor_v4.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_detection_matrix_v2.csv](phase9/T2_bigdata/T2_detection_matrix_v2.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_tau_vs_n_v2.csv](phase9/T2_bigdata/T2_tau_vs_n_v2.csv) | Phase 9: T2_bigdata |
| [phase9/T2_bigdata/T2_timing_v2.csv](phase9/T2_bigdata/T2_timing_v2.csv) | Phase 9: T2_bigdata |
| [phase9/T3_nullsim/FAILURES.csv](phase9/T3_nullsim/FAILURES.csv) | Phase 9: T3_nullsim |
| [phase9/T3_nullsim/T3_pvalue_qq.csv](phase9/T3_nullsim/T3_pvalue_qq.csv) | Phase 9: T3_nullsim |
| [phase9/T3_nullsim/T3_rate_ranges_v2.csv](phase9/T3_nullsim/T3_rate_ranges_v2.csv) | Phase 9: T3_nullsim |
| [phase9/T3_nullsim/T3_rejection_rates.csv](phase9/T3_nullsim/T3_rejection_rates.csv) | Phase 9: T3_nullsim |
| [phase9/T4_jointtest/T4_calibration.csv](phase9/T4_jointtest/T4_calibration.csv) | Phase 9: T4_jointtest |
| [phase9/T4_jointtest/T4_configs.csv](phase9/T4_jointtest/T4_configs.csv) | Phase 9: T4_jointtest |
| [phase9/T4_jointtest/T4_injection.csv](phase9/T4_jointtest/T4_injection.csv) | Phase 9: T4_jointtest |
| [phase9/T4_jointtest/T4_reproduction.csv](phase9/T4_jointtest/T4_reproduction.csv) | Phase 9: T4_jointtest |
| [phase9/T5_runtime/T5_agreement.csv](phase9/T5_runtime/T5_agreement.csv) | Phase 9: T5_runtime |
| [phase9/T5_runtime/T5_runtime.csv](phase9/T5_runtime/T5_runtime.csv) | Phase 9: T5_runtime |
| [phase9/figures/fig_multisplit_fpr_source.csv](phase9/figures/fig_multisplit_fpr_source.csv) | Phase 9: figures |
| [phase9/figures/fig_pvalue_shift_source.csv](phase9/figures/fig_pvalue_shift_source.csv) | Phase 9: figures |
| [phase9/figures/fig_runtime_source.csv](phase9/figures/fig_runtime_source.csv) | Phase 9: figures |
| [phase9/figures/fig_scale_law_source_v2.csv](phase9/figures/fig_scale_law_source_v2.csv) | Phase 9: figures |
| [phase10/FROZEN_PHASE9_FORECAST.csv](phase10/FROZEN_PHASE9_FORECAST.csv) | Phase 10: FROZEN_PHASE9_FORECAST |
| [phase10/P10_AM2_normal_agreement.csv](phase10/P10_AM2_normal_agreement.csv) | Phase 10: P10_AM2_normal_agreement |
| [phase10/P10_AM2_normal_prediction.csv](phase10/P10_AM2_normal_prediction.csv) | Phase 10: P10_AM2_normal_prediction |
| [phase10/P10_cells.csv](phase10/P10_cells.csv) | Phase 10: P10_cells |
| [phase10/P10_combined.csv](phase10/P10_combined.csv) | Phase 10: P10_combined |
| [phase10/P10_figure_source.csv](phase10/P10_figure_source.csv) | Phase 10: P10_figure_source |
| [phase10/P10_floors.csv](phase10/P10_floors.csv) | Phase 10: P10_floors |
| [phase10/P10_frozen_extension_agreement.csv](phase10/P10_frozen_extension_agreement.csv) | Phase 10: P10_frozen_extension_agreement |
| [phase10/P10_new_cells.csv](phase10/P10_new_cells.csv) | Phase 10: P10_new_cells |
| [phase10/P10_planning.csv](phase10/P10_planning.csv) | Phase 10: P10_planning |
| [phase10/P10_prediction_agreement.csv](phase10/P10_prediction_agreement.csv) | Phase 10: P10_prediction_agreement |
| [phase10/P10_prediction_by_split.csv](phase10/P10_prediction_by_split.csv) | Phase 10: P10_prediction_by_split |
| [phase10/P10_slope_vs_n.csv](phase10/P10_slope_vs_n.csv) | Phase 10: P10_slope_vs_n |
| [phase10/P10_timings.csv](phase10/P10_timings.csv) | Phase 10: P10_timings |
| [phase10/figures/fig_detection_floor_source_v2.csv](phase10/figures/fig_detection_floor_source_v2.csv) | Phase 10: figures |
| [phase9/T5_runtime/HARDWARE.json](phase9/T5_runtime/HARDWARE.json) | Original execution/denominator metadata |
| [phase9/T1_exact_null/T1_STATUS_v2.json](phase9/T1_exact_null/T1_STATUS_v2.json) | Original execution/denominator metadata |
| [phase9/T2_bigdata/T2_STATUS_v2.json](phase9/T2_bigdata/T2_STATUS_v2.json) | Original execution/denominator metadata |
| [phase9/T4_jointtest/T4_STATUS.json](phase9/T4_jointtest/T4_STATUS.json) | Original execution/denominator metadata |
| [phase10/RESULTS.json](phase10/RESULTS.json) | Original execution/denominator metadata |
| [phase10/PUBLICATION_SUMMARY.json](phase10/PUBLICATION_SUMMARY.json) | Original execution/denominator metadata |
| [phase10/FINAL_REVIEW.json](phase10/FINAL_REVIEW.json) | Original execution/denominator metadata |
| [data/ledger_summary.csv](../data/ledger_summary.csv) | 900 planned / 845 completed / 55 skipped release reconciliation |
