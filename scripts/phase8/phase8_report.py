# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_report.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import sys
for p in [_bdma_paths.path(r"D:\myproject"), _bdma_paths.path(r"D:\myproject\scripts"), _bdma_paths.path(r"D:\myproject\scripts\v3_revision")]:
    if p not in sys.path: sys.path.insert(0, p)
sys.dont_write_bytecode = True
from phase8_common import *


def fmt(x): return f'{float(x):.6f}'


def src(p): return f'`{p}`'


def main():
    validation=readj(OUT/'VALIDATION.json'); integrity=readj(latest(OUT/'INTEGRITY.json'))
    assert validation['all_checks_passed'] and integrity['byte_identical'] and not integrity['pre_read_timing_exceptions']
    s1=readcsv(OUT/'S1_split_audit/S1_cohorts.csv'); cross=readcsv(OUT/'S1_split_audit/S1_fresh_vs_primary.csv')
    summary=readcsv(OUT/'S2_config/S2_summary.csv'); oldsummary=readcsv(ROOT/'outputs_v3/phase5/T3_multiplicity/T3_summary_v2.csv')
    configs=pd.concat([readcsv(OUT/f'S2_config/S2_config_pvalues_{f}.csv') for f in ['memorization','attribute']],ignore_index=True)
    focus=readcsv(OUT/'S2_config/S2_Nacionality_focus.csv').iloc[0]; focus_seeds=readcsv(OUT/'S2_config/S2_seed_pvalues_attribute.csv'); focus_seeds=focus_seeds[focus_seeds.config==focus.config]
    s3=readcsv(OUT/'S3_injection/S3_group_pvalues.csv'); s3seeds=readcsv(OUT/'S3_injection/S3_seed_pvalues.csv'); claim=readcsv(OUT/'S3_injection/S3_claim_f025.csv'); floors=readcsv(OUT/'S3_injection/S3_detection_floors.csv'); js3=readj(OUT/'S3_injection/S3_summary.json')
    s4=readcsv(OUT/'S4_replication/S4_tests.csv'); s4seeds=readcsv(OUT/'S4_replication/S4_seed_pvalues.csv'); course=s4[s4.target=='Course'].iloc[0]; nation=s4[s4.target=='Nacionality'].iloc[0]
    oldgroups=readcsv(ROOT/'outputs_v3/phase6/phase6_group_pvalues.csv'); oldclaims=readcsv(ROOT/'outputs_v3/phase6/CLAIM_CHECK.csv')
    compare=[]
    for family in ['memorization','attribute']:
        row=oldsummary[oldsummary.family==family].iloc[0]
        compare.append({'family':family,'method':'old T3','N':row.n_configs,'raw_005':row.raw_005,'raw_001':row.raw_001,'Holm_family':row.Holm_005,'BY_family':row.BY_005,'Holm_combined131':row.combined_Holm_005,'BY_combined131':row.combined_BY_005})
        for method in ['AM2','Bonf']:
            r=summary[(summary.family==family)&(summary.method==method)].iloc[0]
            compare.append({'family':family,'method':method,'N':r.n_configs,'raw_005':r.raw_005,'raw_001':r.raw_001,'Holm_family':r.Holm_005,'BY_family':r.BY_005,'Holm_combined131':r.combined_Holm_005,'BY_combined131':r.combined_BY_005})
    compare=pd.DataFrame(compare); comparepath=cout(compare,OUT/'S2_config/S2_old_vs_new.csv')
    claimcompare=[]
    for r in claim.itertuples():
        old=oldclaims[oldclaims.dataset==r.dataset].iloc[0]
        claimcompare.append({'claim':f'{r.dataset}: some instrument rejects at f=.25','old':str(bool(old.any_exact_instrument_fires)),'AM2':str(r.some_instrument_rejects_AM2),'check':'CONFIRMED' if bool(old.any_exact_instrument_fires)==r.some_instrument_rejects_AM2 else 'CHANGED'})
    for r in floors.itertuples():
        before=oldgroups[(oldgroups.dataset==r.dataset)&(oldgroups['mode']=='M1')&(oldgroups.p_hat_exact<=.05)].fraction.min()
        assert abs(before-r.old_phase6_smallest_M1_f)<1e-12
        claimcompare.append({'claim':f'{r.dataset}: smallest tested M1 fraction','old':str(before),'AM2':str(r.smallest_M1_f_AM2),'check':'CONFIRMED' if before==r.smallest_M1_f_AM2 else 'CHANGED'})
    oldcontrols=oldgroups[(oldgroups['mode']=='control')&(oldgroups.status=='COMPUTED')]; assert len(oldcontrols)==15
    oldcontroln=int((oldcontrols.p_hat_exact<=.05).sum())
    claimcompare.append({'claim':'control rejections / evaluable controls','old':f'{oldcontroln}/15','AM2':f"{js3['n_control_rejections_AM2']}/15",'check':'CONFIRMED' if oldcontroln==js3['n_control_rejections_AM2'] else 'CHANGED'})
    claimcompare=pd.DataFrame(claimcompare); claimpath=cout(claimcompare,OUT/'S3_injection/S3_claim_comparison.csv')
    secondary=configs[(configs.family=='memorization')&configs.Bonf_Holm_family_reject]
    source_theory='https://academic.oup.com/biomet/article-abstract/107/4/791/5856302'
    theory=f'''The arithmetic mean of valid p-values multiplied by two and capped at one is a valid p-value merger under arbitrary dependence. Bonferroni's capped S times the minimum is also valid by the union bound. These statements require valid seed-level p-values; they do not assert that the seed results are independent or that every configuration is a null. The two mergers emphasize different patterns, so a significant Bonferroni result can coexist with a non-significant AM2 result. AM2 remains the prespecified primary rule.

Reference: Vovk and Wang, "Combining p-values via averaging," Biometrika 107(4):791-808 (2020), DOI 10.1093/biomet/asaa027. [Publisher page]({source_theory}).'''
    theorypath=mout(theory+'\n',OUT/'METHOD_REFERENCE.md')
    supplement='The primary seeds reused identical held-out records for uci_dropout and uci_heart_disease, whereas the other primary datasets used overlapping evaluation subsamples from fixed data pools; Phase 7 redrew utility-stratified membership partitions. We jointly permuted membership across evaluated cells within each split, reselecting eligible-target maxima inside each injection-group draw. We combined the resulting seed-level p-values using prespecified AM2, min(1, 2 mean(p_s)), with min(1, S min(p_s)) as a secondary Bonferroni rule; both allow arbitrary cross-seed dependence.'
    maintext='With the prespecified AM2 combination, 0/82 memorization and 0/49 attribute-only configurations had raw p <= .05 (also 0 at .01), and none survived Holm or BY either within family or across all 131 configurations.'
    injection=f"Under AM2, at injection fraction f = .25, an instrument rejected for ACS PUMS (memorization p = {fmt(claim[claim.dataset=='acs_pums'].mem_AM2.iloc[0])}) and Adult (attribute p = {fmt(claim[claim.dataset=='uci_adult'].attr_AM2.iloc[0])}), but not Heart (memorization p = {fmt(claim[claim.dataset=='uci_heart_disease'].mem_AM2.iloc[0])}); the smallest tested detection fractions were .25, .25, and .50, respectively, and 0/15 evaluable controls rejected (Adult epsilon=2 memorization p = {fmt(js3['adult_eps2_mem_AM2'])})."
    replication=f"Across five freshly partitioned MST splits, Nacionality failed to replicate (AM2 p = {fmt(nation.p_AM2)}, Bonferroni p = {fmt(nation.p_Bonf)}), while Course no longer rejected under AM2 (p = {fmt(course.p_AM2)}) but still rejected under secondary Bonferroni (p = {fmt(course.p_Bonf)})."
    proposed='(i) Supplement: '+supplement+'\n\n(ii) Main text: '+maintext+'\n\n(iii) Injection and controls: '+injection+'\n\n(iv) Replication: '+replication
    assert len(supplement.split('. '))==3
    s2md='''# S2: dependence-robust configuration tests

The evaluated cells and configurations exactly match T3: 1,799 memorization cells in 82 configurations and 986 attribute-only cells in 49 configurations. Within each seed, the statistic averages only that configuration's evaluated epsilon cells; one membership permutation is shared across those cells. Each seed uses B=10,000. The original cell-weighted configuration advantage is retained as T_obs to verify agreement with T3; T_obs_mean_seeds separately records the unweighted seed mean. The p-value merger acts on p_s and does not use a pooled observed statistic.

'''+table(compare)+f'''

Sources: {src(comparepath)}, `S2_summary.csv`, and original `D:\\myproject\\outputs_v3\\phase5\\T3_multiplicity\\T3_summary_v2.csv`. Columns Holm_family/BY_family apply within the indicated family; combined columns use all 131 configurations. All decisions use alpha=.05.

The old single attribute-family Holm discovery is **CHANGED** to zero with either merger. The primary memorization Holm count remains zero (**CONFIRMED**); secondary Bonferroni yields three (**CHANGED**). Combined-family Holm and BY remain zero with both mergers (**CONFIRMED**).

Smallest p-values and descriptive fractions:

'''+table(summary[['family','method','n_configs','raw_fraction_005','smallest_p','smallest_config']])+'''

The requested primary fractions are 0/82=0% and 0/49=0%. They are below 5%, but these are rejection fractions across configurations, not estimated false-positive rates from known nulls. No binomial calibration claim is made.

## MST / Nacionality attribute focus

'''+table(focus_seeds[['seed','n_cells','T_s','p_s','identity_abs_error']])+f'''

Old T3 raw p={focus.old_T3_p:.12g}, family Holm p={focus.old_T3_Holm_family:.12g}; AM2 p={focus.p_AM2:.12g}, family Holm p={focus.AM2_Holm_family_p:.12g}; Bonferroni p={focus.p_Bonf:.12g}, family Holm p={focus.Bonf_Holm_family_p:.12g}. It is **not Holm-significant under either rule** (CHANGED from T3). Source: `S2_Nacionality_focus.csv` and `S2_seed_pvalues_attribute.csv`.

## Secondary Bonferroni discoveries

'''+table(secondary[['config','S','p_AM2','p_Bonf','Bonf_Holm_family_p','p_seed11','p_seed22','p_seed33','p_seed44','p_seed55']].fillna('not evaluable'))+'''

These are family-wise Holm discoveries only; none survives adjustment across 131 configurations. BY finds none. Bonferroni can detect one extreme seed even when AM2 does not. Two Nacionality memorization configurations retain the earlier cache's legacy label coding: its integer labels were fitted separately on training, test, and synthetic values. This phase preserves cached correctness and T3 true-value strata, recomputing class denominators in each permutation where coding crosses raw-value strata. The numerical permutation calculation is verified; cross-seed merging does not repair the previously documented semantic coding limitation. Treat those two secondary detector findings with that inherited qualification. Source: `S2_config_pvalues_memorization.csv`, `S2_seed_pvalues_memorization.csv`, `VALIDATION.json`, and the pre-hashed scoring implementation `scripts/v3_revision/t3_config_pvalues.py`.
'''
    s2path=mout(s2md,OUT/'S2_config/S2_summary.md')
    grouptable=s3[['group_id','instrument','p_seed11','p_seed22','p_seed33','p_AM2','p_Bonf','phase6_p','AM2_verdict','status']]
    s3md='''# S3: dependence-robust injection and control groups

Each of the 35 evaluable group/instrument combinations has three seed tests with B=10,000. The joint sensitive-profile strata are copied from the Phase 6 cache. Each release statistic is the maximum over eligible target advantages; that maximum is reselected inside every draw before computing its seed p-value. No per-cell test or pooled cell threshold is recalculated. Seven Heart attribute-only groups remain NOT COMPUTED under the existing small-n quarantine; the per-row reasons are in S3_group_pvalues.csv.

'''+table(grouptable)+'''

Sources: `S3_group_pvalues.csv` and `S3_seed_pvalues.csv`; original comparator `D:\\myproject\\outputs_v3\\phase6\\phase6_group_pvalues.csv`. Alpha=.05. NOT COMPUTED entries are excluded from all rejection denominators.

Claim checks:

'''+table(claimcompare)+'''

At f=.25 the universal three-dataset detection claim is **CHANGED** to two of three datasets. ACS rejects through memorization, Adult through attribute-only, and Heart does not reject through its evaluable memorization instrument. The original validity assertions remain passing, as recorded in S3_claim_f025.csv; this does not itself establish rejection.

'''+table(claim)+ '\n\n'+table(floors)+f'''

The smallest tested M1 detection fractions are .25 (ACS), .25 (Adult), and .50 (Heart); the same minima hold when including M2. The old minima of .10 are all CHANGED. This means first observed rejection on this tested grid, not a population detection boundary.

Controls: old {oldcontroln}/15, AM2 {js3['n_control_rejections_AM2']}/15, secondary Bonferroni {js3['n_control_rejections_Bonf']}/15. Adult epsilon=2 memorization changes from Phase 6 p={js3['adult_eps2_phase6_p']:.12g} (reject) to AM2 p={js3['adult_eps2_mem_AM2']:.12g} (no rejection); secondary Bonferroni p={js3['adult_eps2_mem_Bonf']:.12g}. In total, {js3['n_AM2_decision_changes_vs_phase6']} of the 35 evaluable group/instrument decisions change under AM2. Source: `S3_summary.json`.
'''
    s3path=mout(s3md,OUT/'S3_injection/S3_summary.md')
    s4md='''# S4: Phase 7 MST replication reanalysis

The same cached evaluated cells are used: 25 Course cells and 13 Nacionality cells across five fresh seeds. Each seed's evaluated epsilon cells share one membership permutation within the unchanged sensitive-value strata, with B=20,000. Cross-seed merging uses AM2 as primary and Bonferroni as secondary.

'''+table(s4[['target','S','n_cells','T_obs','phase7_p','p_AM2','p_Bonf','AM2_reject','Bonf_reject','claim_check']])+ '\n\n'+table(s4seeds[['target','seed','n_cells','T_s','p_s']])+'''

Sources: `S4_tests.csv`, `S4_seed_pvalues.csv`; old comparator `D:\\myproject\\outputs_v3\\phase7\\C_replicate\\C_replication_tests_v3.csv`.

'''+replication+'''

Course rejection is CHANGED under the primary rule and CONFIRMED under the secondary rule; Nacionality non-replication is CONFIRMED under both. These are unadjusted two target replication decisions at alpha=.05, as requested.

The S1 audit establishes that these are newly drawn membership partitions. Their held-out sets are neither identical to each other nor to the primary holdout, although observations overlap. Thus the old Course result cannot be explained specifically by reuse of the identical primary holdout. This reanalysis changes the aggregation rule and draws; it does not identify the cause of the former low p-value or establish Course as a known null.
'''
    s4path=mout(s4md,OUT/'S4_replication/S4_summary.md')
    paste='''S1: Primary dropout and heart reuse identical heldouts; ACS, OULAD, Adult, Bank overlap without identity.
S1 cohorts: Phase4 and Phase5/6 ACS/Adult overlap; Heart identical. Phase7 fresh holdouts differ from each other and primary.
S2 counts = raw<=.05 / raw<=.01 / family Holm / family BY; combined131 Holm/BY all zero.
Memorization (N=82): old 7/1/0/0; AM2 0/0/0/0; Bonferroni 6/3/3/0.
Attribute (N=49): old 3/2/1/0; AM2 0/0/0/0; Bonferroni 4/1/0/0.
MST Nacionality: AM2=.405799, Bonf=.009499; Holm=1/.465453, neither significant (CHANGED).
Nacionality seed p (11,22,33,44,55): .129787,.023098,.254775,.001900,.604940.
Secondary memorization Holm discoveries: Bank/PrivBayes/education; dropout/AIM/Nacionality; dropout/PrivBayes/Nacionality.
S3 f=.25 AM2: ACS mem=.017598, attr=.184782; Adult mem=.643602, attr=.032997; Heart mem=.120655, attr NOT COMPUTED.
S3 all-dataset claim: CHANGED, 2/3 reject at .25; smallest tested f: ACS=.25, Adult=.25, Heart=.50 (old .10 each).
S3 controls: old 1/15 -> AM2 0/15 (Bonf 0/15); Adult eps2 mem .028997 -> .237443 (CHANGED).
S3: 35 computed group/instrument tests; 7 Heart attribute groups remain NOT COMPUTED; 10 AM2 decisions change.
S4 Course: old=.012749, AM2=.523694 (CHANGED, no rejection), Bonf=.024249 (reject).
S4 Nacionality: old=.269837, AM2=1, Bonf=1 (CONFIRMED non-replication).
Proposed supplement: Primary dropout and heart reused identical heldouts; other primary datasets used overlapping subsamples, while Phase7 redrew membership partitions.
We permuted membership jointly within each split's evaluated cells, reselecting group maxima in every draw.
We combined split p-values with primary min(1,2 mean(p_s)) and secondary min(1,S min(p_s)), allowing arbitrary dependence.
Proposed main text: AM2 yielded 0/82 memorization and 0/49 attribute configurations at raw p<=.05 or .01, with zero Holm/BY discoveries within family or across 131.
Proposed injection: At f=.25, ACS and Adult rejected but Heart did not; first tested detection fractions were .25/.25/.50, and 0/15 controls rejected.
Proposed replication: On five fresh MST partitions, Nacionality failed to replicate (AM2=1; Bonf=1); Course did not reject under AM2 (.523694) but rejected under secondary Bonferroni (.024249).
Integrity: 5,392 input hashes unchanged; manifests byte-identical; zero pre-read timing exceptions; validation passed.
All results used cached predictions; no re-scoring, fitting, training, generation, paper edits, or package changes.
'''
    assert len(paste.splitlines())<=40
    pastepath=mout(paste,OUT/'PASTE_BACK.txt')
    reportpath=fresh(OUT/'PHASE8_REPORT.md'); indexpath=fresh(OUT/'NEW_FILES.csv')
    newpaths={p.resolve() for p in OUT.rglob('*') if p.is_file()}
    newpaths.update(p.resolve() for p in (ROOT/'scripts/v3_revision').glob('phase8_*.py'))
    newpaths.update([reportpath.resolve(),indexpath.resolve()]); newpaths=sorted(newpaths,key=lambda p:str(p).lower())
    # Reserve both index and report paths before enumerating the complete list.
    with indexpath.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','kind']); w.writeheader()
        for p in newpaths: w.writerow({'path':str(p),'kind':'script' if p.suffix=='.py' else 'output'})
    validationtext=f'''All meaningful checks passed (`VALIDATION.json`): the 82/49 configuration sets and 1,799/986 evaluated cell counts are unchanged; 380 memorization and 223 attribute seed tests were merged independently; Holm agrees with an independent stepwise implementation and BY with SciPy within family and across 131; all 105 injection seed maxima were independently checked against stored draws; direct record-level recalculation of sampled permutations agrees for fixed and dynamic class denominators, the joint-profile injection case, and fresh Course. Maximum original-observation discrepancies are {readj(OUT/'S2_config/S2_validation.json')['max_T3_mean_abs_error']:.3g} (S2), {js3['max_phase6_observed_abs_error']:.3g} (S3), and {readj(OUT/'S4_replication/S4_validation.json')['max_phase7_observed_abs_error']:.3g} (S4); maximum identity error is {max(readj(OUT/'S2_config/S2_validation.json')['max_identity_abs_error'],js3['max_identity_abs_error'],readj(OUT/'S4_replication/S4_validation.json')['max_identity_abs_error']):.3g}, below 1e-9. Sources are the three section validation JSONs and `VALIDATION.json`.

All inputs were hashed before analytical content reads. `{integrity['before']}` and `{integrity['after']}` are **byte-identical: YES**, covering {integrity['n_preexisting_inputs']:,} pre-existing inputs; changed inputs: {len(integrity['changed_inputs'])}; pre-read timing exceptions: {integrity['pre_read_timing_exception_count']}. Source: `INTEGRITY.json`. No old file was overwritten or deleted. No .tex/.bib/.cls/.pdf was created or edited; no package or git mutation occurred. No cached predictions were missing, so re-scoring, fitting, training, and release generation counts are all zero. Only new files under phase8 and new phase8 scripts were written.'''
    report='''# Phase 8: dependence-robust cross-seed p-values

AM2 is the prespecified primary result. No configuration survives primary Holm or BY; the previous attribute-only MST Nacionality Holm finding disappears. The universal injection claim at f=.25 changes to two of three datasets, with Heart first detected at f=.50. No evaluable controls reject. Fresh MST Nacionality still fails to replicate; Course no longer rejects under AM2 but still rejects under secondary Bonferroni. The secondary rule also produces three memorization family-Holm discoveries, explicitly reported below.

## Method and reproducibility

'''+theory+'''

The within-split conditional permutation null is retained. Monte Carlo p-values use (1 + number of null draws >= observed)/(B+1), with ties included; floating-point equality uses absolute tolerance 1e-12. B=10,000 for S2 and S3, and 20,000 for S4. The phrase exact test refers to the conditional randomization design, not exhaustive enumeration of permutations. These are finite-simulation p-values. Membership counts are preserved within the original strata. A seed's membership draw is shared by all its evaluated epsilon cells; in S3 it is shared by eligible targets and release groups on that split. No test combines independently permuted seed advantages.

Master seed is 20261128. Derived uint32 seeds are the little-endian first four SHA-256 bytes of `20261128|<stream parts>`; stream parts are S2/family/dataset/target/seed, S3/dataset/seed/joint_profile, or S4/uci_dropout/target/seed. Every actual seed is recorded in the section seed CSVs and immutable null checkpoints. The implementation is `scripts/v3_revision/phase8_common.py` and `phase8_engine.py`. Old per-cell/per-release tests and pooled cell thresholds remain unchanged.

## S1: split audit

'''+table(s1)+f'''

Source: `S1_split_audit/S1_cohorts.csv`; all pairwise Jaccards: `S1_split_audit/S1_overlap.csv`. Each row states whether heldouts are identical and the minimum/maximum member and heldout Jaccards. Primary seeds are 11/22/33/44/55; Phase4 and Phase5/6 use 11/22/33; Phase7 uses the five fresh seeds listed in S4.

Primary splits load fixed preprocessed train/test pools and sample equally sized evaluation sets with a release-specific seed, capped at 5,000 per side and by the smaller pool. Thus all 885 dropout heldouts and all 90 Heart heldouts recur across primary seeds, while the four larger primary datasets use overlapping subsamples. Phase4 broken/control and Phase5/6 injection/control cohorts likewise share the full Heart holdout, while their ACS and Adult evaluation subsets overlap without being identical. This concerns evaluation sets; their underlying source test pools are fixed for all primary/cohort datasets.

Phase7 redrew the underlying 80/20 utility-label-stratified membership partition, then applied the same evaluation sampler. Its heldouts are **not identical** across fresh seeds or to the primary holdout. Across the {len(cross)} fresh-primary pairs, heldout Jaccards range from {cross.nonmember_jaccard.min():.8g} to {cross.nonmember_jaccard.max():.8g}, member Jaccards from {cross.member_jaccard.min():.8g} to {cross.member_jaccard.max():.8g}; identical pairs: {int(cross.heldout_identical.sum())}. Source: `S1_split_audit/S1_fresh_vs_primary.csv`. Overlapping source observations do not constitute independent disjoint datasets. The specific suggestion that Phase7 reused the identical primary holdout is therefore **CHANGED / disproved by the audit**; the audit alone does not establish the cause of its former Course result.

Quoted split source locations:

'''+table(readcsv(OUT/'S1_split_audit/S1_code_locations.csv'))+'''

The full S1 narrative is `S1_split_audit/S1_summary.md`.

'''+s2md+'\n\n'+s3md+'\n\n'+s4md+'\n\n## Proposed paper sentences (proposals only)\n\n'+proposed+f'''

The supplement's merger statement is supported by the [Vovk and Wang publisher page]({source_theory}); all empirical numbers above come from the section CSVs. The primary main-text sentence is accompanied by the explicitly secondary Bonferroni results in S2, so it must not be presented as a claim that every valid merger produces zero discoveries.

## Validation and integrity

'''+validationtext+f'''

## Authoritative deliverables

- S1: `S1_split_audit/S1_overlap.csv`, `S1_split_audit/S1_summary.md`, and `S1_fresh_vs_primary.csv` in the same folder.
- S2: `S2_config/S2_config_pvalues_memorization.csv`, `S2_config/S2_config_pvalues_attribute.csv`, {src(s2path)}, {src(comparepath)}.
- S3: `S3_injection/S3_group_pvalues.csv`, {src(s3path)}, {src(claimpath)}.
- S4: `S4_replication/S4_tests.csv`, {src(s4path)}.
- Full new-file inventory: {src(indexpath)}. Paste-back: {src(pastepath)}.

## Every new file ({len(newpaths)})

'''+ '\n'.join('- '+src(p) for p in newpaths)+'\n'
    with reportpath.open('x',encoding='utf-8') as f: f.write(report)
    print('REPORT',reportpath,'NEW_FILES',len(newpaths),'PASTE_BACK_LINES',len(paste.splitlines()),flush=True)


if __name__=='__main__': main()
