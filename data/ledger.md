# Experiment and cohort ledger

A release cell is (dataset, generator, epsilon, seed). The original grid has
900 planned release cells, 845 completed releases, 55 genuine skips and no
nonfinite completed releases. [ledger_cells.csv](ledger_cells.csv) lists every
planned cell individually, including skip reasons and attribute target-gate
counts. Its release-presence flags come from the unchanged Phase 5 classified
panel; skip reasons reconcile against the unchanged Phase 4 aggregate ledger
copied as [ledger_summary.csv](ledger_summary.csv).

The 55 skipped releases comprise 30 PrivBayes runtime/MemoryError skips across
ACS, Adult and Bank (seeds 44 and 55 at all five epsilon values), plus 25
structural PATE-GAN/Heart skips. They are not additional nonfinite completed
releases. The canonical seeds are 11,22,33,44,55 and epsilon grid
.5,1,2,3,5. Source: ledger_summary.csv and ledger_cells.csv.

| dataset | generator | planned | completed | finite | nonfinite | skipped | skip_reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| acs_pums | dp_aim | 25 | 25 | 25 | 0 | 0 |  |
| acs_pums | mst | 25 | 25 | 25 | 0 | 0 |  |
| acs_pums | dp_ctgan | 25 | 25 | 25 | 0 | 0 |  |
| acs_pums | dp_diffusion | 25 | 25 | 25 | 0 | 0 |  |
| acs_pums | dp_privbayes | 25 | 15 | 15 | 0 | 10 | privbayes-seed-runtime |
| acs_pums | pate_gan | 25 | 25 | 25 | 0 | 0 |  |
| uci_adult | dp_aim | 25 | 25 | 25 | 0 | 0 |  |
| uci_adult | mst | 25 | 25 | 25 | 0 | 0 |  |
| uci_adult | dp_ctgan | 25 | 25 | 25 | 0 | 0 |  |
| uci_adult | dp_diffusion | 25 | 25 | 25 | 0 | 0 |  |
| uci_adult | dp_privbayes | 25 | 15 | 15 | 0 | 10 | privbayes-seed-runtime |
| uci_adult | pate_gan | 25 | 25 | 25 | 0 | 0 |  |
| uci_bank_marketing | dp_aim | 25 | 25 | 25 | 0 | 0 |  |
| uci_bank_marketing | mst | 25 | 25 | 25 | 0 | 0 |  |
| uci_bank_marketing | dp_ctgan | 25 | 25 | 25 | 0 | 0 |  |
| uci_bank_marketing | dp_diffusion | 25 | 25 | 25 | 0 | 0 |  |
| uci_bank_marketing | dp_privbayes | 25 | 15 | 15 | 0 | 10 | privbayes-seed-runtime |
| uci_bank_marketing | pate_gan | 25 | 25 | 25 | 0 | 0 |  |
| oulad | dp_aim | 25 | 25 | 25 | 0 | 0 |  |
| oulad | mst | 25 | 25 | 25 | 0 | 0 |  |
| oulad | dp_ctgan | 25 | 25 | 25 | 0 | 0 |  |
| oulad | dp_diffusion | 25 | 25 | 25 | 0 | 0 |  |
| oulad | dp_privbayes | 25 | 25 | 25 | 0 | 0 |  |
| oulad | pate_gan | 25 | 25 | 25 | 0 | 0 |  |
| uci_dropout | dp_aim | 25 | 25 | 25 | 0 | 0 |  |
| uci_dropout | mst | 25 | 25 | 25 | 0 | 0 |  |
| uci_dropout | dp_ctgan | 25 | 25 | 25 | 0 | 0 |  |
| uci_dropout | dp_diffusion | 25 | 25 | 25 | 0 | 0 |  |
| uci_dropout | dp_privbayes | 25 | 25 | 25 | 0 | 0 |  |
| uci_dropout | pate_gan | 25 | 25 | 25 | 0 | 0 |  |
| uci_heart_disease | dp_aim | 25 | 25 | 25 | 0 | 0 |  |
| uci_heart_disease | mst | 25 | 25 | 25 | 0 | 0 |  |
| uci_heart_disease | dp_ctgan | 25 | 25 | 25 | 0 | 0 |  |
| uci_heart_disease | dp_diffusion | 25 | 25 | 25 | 0 | 0 |  |
| uci_heart_disease | dp_privbayes | 25 | 25 | 25 | 0 | 0 |  |
| uci_heart_disease | pate_gan | 25 | 0 | 0 | 0 | 25 | pate-heart-structural |

## Release counts versus scored target counts

The completed-release denominator is 845. Targets/instruments can have extra
quarantine exclusions, so 845 is not a claim that all target-level tests were
evaluable. The Phase 5 attribute classification contains 1800 planned
target rows, with the following original statuses (source:
`results/phase5/T1_denominators/T1a_attr_cells_classified_v2.csv`):

| target-cell status | rows |
| --- | --- |
| evaluated | 986 |
| constant_predictor | 605 |
| skipped_release | 115 |
| degenerate_synth_label | 94 |

The per-cell classification and all retained/excluded targets are published in
that CSV. Memorization exclusions and counts are in
`results/phase5/T1_denominators/T1b_counts.csv` and
`T1b_quarantined_cells.csv`. These target-level quarantine counts must not be
subtracted again from the 845 release denominator.

## Separate positive-control and replication cohorts

- The unsafe/injection cohort has 63 releases in 21 three-seed groups;
  `results/phase6/RELEASE_PLAN_v2.csv` gives release IDs, construction and both
  instrument statuses. Phase 8 has 42 instrument/group rows,
  35 computed and
  7 NOT COMPUTED, in
  `results/phase8/S3_injection/S3_group_pvalues.csv`. No excluded group is
  silently removed. These positive controls are outside the DP grid.
- The focal rare-class replication uses newly drawn membership partitions,
  separately from primary seeds that reused held-out records. Its latest
  Phase 7 test table has 3 rows,
  2 computed and
  1 NOT COMPUTED. Per-seed cells,
  partition audit and reasons are in `results/phase7/C_replicate/`;
  dependence-robust follow-up is in `results/phase8/S4_replication/`.
- Configuration inference has 82 memorization and 49 attribute groups, 131
  total (`results/phase8/S2_config/`). These are configuration groups, not
  release counts.

## Exact-null, dependence and census cohorts

- The exact-null input panel has 2785 target cells: 2,706 fixed cells
  computed and 79 dynamic-stratum/denominator cells NOT COMPUTED. The latter
  cannot be passed through a fixed-class hypergeometric null without changing
  the estimand. Source: `results/phase9/T1_exact_null/T1_cells_exact_v3.csv`.
- The shared-record null study has 24 cases across four designs, four methods
  and two alpha levels. Per-case rates and calibration metadata are in
  `results/phase9/T3_nullsim/T3_rejection_rates.csv`; the joint method is
  exploratory, with its failed calibration gate retained in T4 metadata.
- The census cohort consists of three cached MST epsilon=1 releases, seeds
  101,202,303, each of 200000 rows. The held-out pool has 113646 records per
  split; saved evaluation orders define nested sizes. Phase 9 evaluates
  fractions 0,.001,.0025,.005,.01,.02; Phase 10 adds .03,.05,.075,.10
  without fitting MST again. Its 720 split cells and 240 merged tests are
  in `results/phase10/P10_cells.csv` and `P10_combined.csv`. Clean f=0 gives
  0/24 AM2 rejections; `P10_floors.csv` retains censored floors. These releases
  are outside the original 845-release grid and are not added to it.
- The planning table's Nacionality source coefficient is degenerate zero;
  its formal zero MDA/sample-size outputs are flagged rather than interpreted
  as a recommendation for zero samples (`results/phase10/P10_planning.csv`).

No raw records, synthetic release CSVs or membership-index files are included.
All original result files above are SHA-256 indexed in
`results/SOURCE_MANIFEST.csv`; the new release ledger is a transparent
reconciliation of existing presence/status fields, not a rerun of the audit.
