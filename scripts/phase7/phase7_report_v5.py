# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_report_v5.py --project-root D:\myproject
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
import csv
import json
from phase7_common import *

def readj(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def src(p): return '`'+str(p)+'`'

def integrity():
    before=OUT/'MANIFEST_before_v2.csv'
    with before.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    after=fresh(OUT/'MANIFEST_after.csv'); differences=[]
    with after.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for old in rows:
            p=Path(old['path']); new={'path':str(p),'size':str(p.stat().st_size) if p.exists() else 'MISSING','sha256':sha(p) if p.exists() else 'MISSING'}; expected={k:str(old[k]) for k in new}; w.writerow(new)
            if new!=expected: differences.append({'before':expected,'after':new})
    note=readj(OUT/'HASH_COVERAGE_NOTE.json'); result={'before':str(before),'after':str(after),'n_inputs':len(rows),'identical':not differences,'byte_identical':before.read_bytes()==after.read_bytes(),'differences':differences,'pre_read_hash_timing_exception':note['timing_exception'],'n_discovery_candidates_outside_original_baseline':len(note['discovery_search_candidates_outside_original_baseline'])}
    jout(result,OUT/'INTEGRITY.json'); return result

def main():
    A=OUT/'A_characterize'; B=OUT/'B_reproduce'; D=OUT/'C_replicate'
    metrics=pd.read_csv(A/'A_key_metrics.csv'); supports=pd.read_csv(A/'A_split_support.csv'); contrib=pd.read_csv(A/'A_attribute_centered_class_contributions.csv',dtype={'Nacionality':str}); counts=pd.read_csv(A/'A_actual_class_counts.csv',dtype={'Nacionality':str}); seedmeans=pd.read_csv(A/'A_by_seed.csv'); epsmeans=pd.read_csv(A/'A_by_epsilon.csv'); cells=pd.read_csv(A/'A_cells.csv'); distinct=readj(A/'A_distinct_records.json'); bp=pd.read_csv(B/'B_pvalues.csv'); sa=pd.read_csv(A/'A_sensitivity_attribute.csv'); sm=pd.read_csv(A/'A_sensitivity_memorization.csv'); cp=pd.read_csv(latest(D/'C_replication_tests.csv')); newcells=pd.read_csv(latest(D/'C_new_seed_cells.csv')); cfg=readj(D/'C_plan.json'); probe=readj(OUT/'PROBE.json')
    cp_display=cp[[c for c in ['instrument','generator','target','n_cells','T_obs','p_hat','MC_SE','new_ci95_low','new_ci95_high','n_generated_releases','n_generation_failures','status'] if c in cp]]
    # New partitions are checked from saved pool IDs, without modifying datasets.
    splitrows=[]; original_test=set(range(distinct['primary_member_pool_size'],cfg['n_pool']))
    splitfiles=sorted((D/'splits').glob('*.npz'))
    for p in splitfiles:
        with np.load(p,allow_pickle=False) as z: tr=set(z['member_pool_record_ids'].tolist()); te=set(z['nonmember_pool_record_ids'].tolist()); em=set(z['evaluation_member_ids'].tolist()); en=set(z['evaluation_nonmember_ids'].tolist()); s=int(z['split_seed'])
        if tr&te or tr|te!=set(range(cfg['n_pool'])) or not em.issubset(tr) or not en.issubset(te): raise RuntimeError('Fresh membership partition validity check failed')
        splitrows.append({'seed':s,'n_train_pool':len(tr),'n_test_pool':len(te),'n_eval_members':len(em),'n_eval_nonmembers':len(en),'record_membership_changes_vs_original':len(te.symmetric_difference(original_test)),'partition_redrawn':te!=original_test})
    cout(pd.DataFrame(splitrows),D/'C_split_audit.csv')
    centered_total=float(contrib.excess_over_null_contribution.sum()); two=contrib[contrib.Nacionality.isin(['6','41'])]; centered_two=float(two.excess_over_null_contribution.sum()); share=centered_two/centered_total
    focus=counts[(counts.instrument=='attribute')&counts.Nacionality.isin(['6','41'])][['seed','Nacionality','n_members','n_nonmembers']].drop_duplicates().sort_values(['Nacionality','seed']); cout(focus,A/'A_focal_class_support.csv')
    summary={'attribute_null_centered_total':centered_total,'attribute_codes6_41_excess_contribution':centered_two,'attribute_codes6_41_share_of_centered_excess':share,'attribute_majority_raw_contribution':float(contrib.loc[contrib.Nacionality=='1','raw_advantage_contribution'].iloc[0]),'attribute_majority_null_expected_contribution':float(contrib.loc[contrib.Nacionality=='1','expected_null_contribution'].iloc[0]),'master_seed':MASTER,'split_seeds':cfg['new_split_seeds'],'n_new_release_files':int(newcells[newcells.synth_path.notna()][['generator','epsilon','seed']].drop_duplicates().shape[0]),'negative_control_target':cfg['negative_control']['target'],'negative_control_old_p':cfg['negative_control']['old_T3_p']}; jout(summary,OUT/'KEY_FINDINGS.json')
    atext=f'''# A: characterize the original configurations

The primary results use the unchanged published instruments and evaluated-cell masks. Master and deterministic sub-seeds are recorded in {src(B/'B_seeds.csv')}. No sensitivity replaces a primary statistic.

## Effective records and class support

{table(supports)}

Source: {src(A/'A_split_support.csv')}. Primary evaluation uses {distinct['n_distinct_original_nonmember_evaluation_records']} nonmembers per seed and the corresponding balanced member sample. The same nonmember records are reused across all primary seeds; the member subsamples collectively cover {distinct['n_distinct_original_member_evaluation_records']} distinct records. Source: {src(A/'A_distinct_records.json')}. Multiplying per-cell counts by the number of epsilon/seed cells does not give an independent effective record count.

Real full-data target cardinality: {probe['raw_joint_Nacionality_classes']}; train/test pool cardinalities {probe['raw_train_Nacionality_classes']}/{probe['raw_test_Nacionality_classes']}. Source: {src(OUT/'PROBE.json')}. Per-cell synthetic cardinality, majority shares, quarantine flags and counts of out-of-schema synthetic labels are in {src(A/'A_cells.csv')}; every actual class's member/nonmember/synthetic counts are in {src(A/'A_actual_class_counts.csv')}. The original CM producer retains raw string categories; it applies no public-schema class merging/dropping. Independent coding in the memorization instrument is a distinct issue described below.

{table(metrics)}

Source: {src(A/'A_key_metrics.csv')}. The member/nonmember macro-recall denominators differ when class support differs. Consequently a perfectly stable majority-class recall can contribute a positive **raw** advantage. The permutation null preserves/handles this effect; it should not be confused with excess over the conditional null.

## Class-level decomposition

Full per-cell class recalls and contributions: {src(A/'A_class_contributions.csv')}. Attribute-only class contributions centered on their exact within-class membership-null expectation:

{table(contrib)}

Source: {src(A/'A_attribute_centered_class_contributions.csv')}. The raw majority-class contribution is {summary['attribute_majority_raw_contribution']:.8f}, with null expectation {summary['attribute_majority_null_expected_contribution']:.8f}. The centered excess is concentrated in minority codes 6 and 41: their combined contribution {centered_two:.8f} accounts for {share:.6%} of the total centered excess {centered_total:.8f}. Source: {src(OUT/'KEY_FINDINGS.json')}. Thus two low-support minority classes drive the statistically unusual portion of the attribute-only result; the raw majority contribution largely reflects class-support weighting.

{table(focus)}

Source: {src(A/'A_focal_class_support.csv')}. This documents exactly which seeds have single-digit minority support, rather than presuming every positive class has singleton support.

## Encoding audit

The CM attacker uses one shared synth/member/nonmember label dictionary and its semantic alignment diagnostic is identical to the primary result. The memorization detector uses independently sorted category codes for synth, members and nonmembers. Those codes can denote different actual Nacionality values. Sources: {src(ROOT/'scripts/analysis_10e.py:68')}, {src(A/'A_encoding_dictionaries.csv')}, {src(A/'A_encoding_aliases.csv')}. The recorded false coded matches and semantic recoding diagnostic show why a significant coded-label statistic cannot automatically be interpreted as semantic nationality disclosure. The primary is reproduced exactly, not silently repaired.

## Per-cell and epsilon/seed picture

Every planned cell and its primary status/per-cell permutation p-value is in {src(A/'A_cells.csv')}. Per-cell p-values use the same shared within-sensitive-stratum membership permutations as the configuration calculation; no independent label null or attacker refitting is substituted.

{table(epsmeans)}

Source: {src(A/'A_by_epsilon.csv')}.

{table(seedmeans)}

Source: {src(A/'A_by_seed.csv')}. These tables expose concentration across budgets and splits, including negative seeds and any higher-advantage seed; the configuration mean is not assumed to represent every cell.

## Descriptive rare-class sensitivities

{table(sa)}

Source: {src(A/'A_sensitivity_attribute.csv')}.

{table(sm)}

Source: {src(A/'A_sensitivity_memorization.csv')}. `merge_lt5` postprocesses fixed labels and cached predictions, merging classes with fewer than the specified member count into OTHER; it does not refit the conditional mode table. `common_ge5` evaluates macro-recall only on the classes satisfying the threshold in both groups. Primary coding is retained in those first two rows. Semantic variants additionally align raw target values, and are separately labeled diagnostics. Original underlying sensitive-value strata and epsilon-shared permutations are retained for all variants, so the comparison changes the statistic, not the permutation sample. These are descriptive checks, without replacing the primary or claiming new multiplicity-corrected discoveries.
'''
    mout(atext,A/'A_summary.md')
    btext=f'''# B: reproduce and refine the original Monte Carlo p-values

{table(bp)}

Source: {src(B/'B_pvalues.csv')}. Both observed statistics match the authoritative final T3 tables within the requested tolerance. MC standard error is sqrt(p*(1-p)/B), with the stored draw count. Only the target configuration's attribute-family p-value is replaced before applying Holm; all other attribute p-values remain their saved final T3 values. The complete updated family is in {src(B/'B_attribute_family_updated.csv')}. The membership permutation and class-denominator handling reproduce the final T3 implementation, including its separately encoded memorization labels. Saved null draws: `B_null_attribute.npz` and `B_null_memorization.npz` in this folder. Random seeds: {src(B/'B_seeds.csv')}.

The primary seed function samples existing fixed train/test pools, with every original test record reused. Therefore this stage is a reproduction, not independent membership-split evidence. See {src(OUT/'INVENTORY.md')}.
'''
    mout(btext,B/'B_summary.md')
    ctext=f'''# C: independent membership-split replication

{table(cp_display)}

Source: {src(latest(D/'C_replication_tests.csv'))}. These are the prespecified new-seed tests only; no multiplicity correction is applied to each primary replication test, as requested. The negative check was selected solely from old T3 values before new generation: {cfg['negative_control']['target']} with old p {cfg['negative_control']['old_T3_p']:.8f}. Source: {src(D/'NEGATIVE_CONTROL_PLAN.json')}. Primary versus fresh-seed effects, seed-cluster percentile intervals and new-minus-original intervals are in the same results table. Bootstrapping resamples seed clusters and recomputes the mean over their retained evaluated cells.

New split seeds: {cfg['new_split_seeds']}; selection/master seeds, budget grid and generation settings are in {src(D/'C_plan.json')}. The user explicitly selected redrawing membership partitions. The original dataset construction's sklearn stratified split is reused with fresh random states; the original unchanged `phase2c_C.splits` evaluation sampler is then run on those new pools. Source call: {src(ROOT/'scripts/datasets/fetch_dataset_D.py:154')}; sampler: {src(ROOT/'scripts/v3_revision/from_phase4_session/phase2c_C.py:75')}.

{table(pd.DataFrame(splitrows))}

Source: {src(D/'C_split_audit.csv')}. Models fit the complete new training membership pool, and sample the same training-pool-sized synthetic release as the primary runner. Evaluation uses its balanced member subsample and fresh nonmembers. This preserves the primary training and evaluation sizes rather than training only on the smaller evaluation subsample. Generator construction/fit/sample: {src(ROOT/'dp_tabaudit/runners/run_cell.py:117')}. MST settings: {src(ROOT/'dp_tabaudit/generators/mst.py:56')}; AIM wrapper: {src(ROOT/'dp_tabaudit/generators/aim.py:34')}. Dependency/settings probe: {src(OUT/'PROBE.json')}.

Generator-failure cells are explicitly NOT COMPUTED. Configuration tests retain only evaluated releases under the unchanged skipped-release/quarantine rule. A runtime/dependency cap that prevents the remaining plan from being attempted is distinguished from isolated failed cells, and blocks a full replication verdict. The exact completion and failure denominators are in `D:\myproject\outputs_v3\phase7\C_replicate\C_completion_check.csv`.

Completed release identities, ledger paths, model times and quarantine decisions: {src(latest(D/'C_new_seed_cells.csv'))}. Worker logs and immutable checkpoints permit resuming completed cells without generator refits. No cached release was changed. AIM aggregate process-wall-time is capped conservatively by the scheduler; see {src(ROOT/'scripts/v3_revision/phase7_c_parallel.py')} and {src(D/'C_worker_times.csv')}. Any failure is recorded in {src(D/'C_failures.csv')}; unavailable results are NOT COMPUTED, not negative findings.
'''
    mout(ctext,D/'C_summary.md')
    # Interpretation and manuscript sentences are generated only from completed
    # tests. No lack-of-replication or positive claim is substituted for missing data.
    verdicts=[]; supplement=[]
    for inst,gen in [('attribute','mst'),('memorization','dp_aim')]:
        row=cp[(cp.instrument==inst)&(cp.generator==gen)&(cp.target=='Nacionality')].iloc[0]; valid=row.get('status')=='COMPUTED'; verdict=row.get('verdict','NOT COMPUTED') if valid else 'NOT COMPUTED'
        if valid:
            verdicts.append({'configuration':f'{inst}/uci_dropout/{gen}/Nacionality','verdict':verdict,'new_advantage':row.T_obs,'new_p':row.p_hat,'CI95_low':row.new_ci95_low,'CI95_high':row.new_ci95_high,'original_advantage':row.original_mean,'n_evaluated_new_cells':row.n_cells,'n_new_seeds':row.n_new_seed_clusters})
            verb='recurred' if verdict=='REPLICATES' else 'did not recur' if verdict=='DOES NOT REPLICATE' else 'could not be classified as a same-sign replication'
            supplement.append(f'The {"published coded-label " if inst=="memorization" else ""}{inst} {gen}/Nacionality effect {verb} under newly drawn membership partitions (advantage {row.T_obs:.6f}, seed-cluster 95% CI [{row.new_ci95_low:.6f}, {row.new_ci95_high:.6f}], permutation p={row.p_hat:.7f}).')
        else:
            verdicts.append({'configuration':f'{inst}/uci_dropout/{gen}/Nacionality','verdict':'NOT COMPUTED','reason':row.get('reason','Incomplete generation/evaluation')}); supplement.append(f'The independent membership-split replication for {inst}/{gen} was NOT COMPUTED for the reason recorded in the replication table.')
    vd=pd.DataFrame(verdicts); cout(vd,OUT/'VERDICTS.csv')
    supplement.append(f'The original attribute-only excess over its conditional null was concentrated in Nacionality codes 6 and 41 ({share:.2%} of the centered excess), and its primary repeated-seed calculation survived Holm after the higher-draw reproduction.')
    neg=cp[(cp.instrument=='attribute')&(cp.generator=='mst')&(cp.target==cfg['negative_control']['target'])].iloc[0]
    if neg.get('status')=='COMPUTED':
        supplement.append(f'The memorization encoding limitation is reported separately, and the preselected {neg.target} check yielded advantage {neg.T_obs:.6f} and p={neg.p_hat:.7f}, so the comparison target is not treated as a guaranteed null.')
    else:
        supplement.append('The memorization encoding limitation is reported separately, and the preselected comparison-target replication was NOT COMPUTED for its recorded reason.')
    cp_display=cp[[c for c in ['instrument','generator','target','n_cells','T_obs','p_hat','MC_SE','new_ci95_low','new_ci95_high','n_generated_releases','n_generation_failures','status'] if c in cp]]
    quantified=[]
    for r in verdicts:
        gen=r["configuration"].split("/")[2]; gen_label="published coded-label "+gen if gen=="dp_aim" else gen
        if r["verdict"]=="NOT COMPUTED": quantified.append(gen+" replication was not computed")
        else:
            action="replicated" if r["verdict"]=="REPLICATES" else "did not replicate"
            quantified.append(f"the {gen_label} Nacionality result {action} (advantage {r['new_advantage']:.6f}, p={r['new_p']:.7f})")
    main_sentence="On newly drawn membership partitions, "+" and ".join(quantified)+"."
    validation=readj(OUT/'VALIDATION.json')
    if not validation['all_passed']: raise RuntimeError('Final validation did not pass')
    integ=integrity()
    body=f'''# PHASE7 REPORT

## VERDICTS

{table(vd)}

Source: {src(OUT/'VERDICTS.csv')}; full inference and intervals: {src(latest(D/'C_replication_tests.csv'))}. These verdicts use only fresh membership partitions, the prespecified one-sided test and the same-sign criterion. A significant opposite-sign result or a missing analysis must not be described as a successful replication. No result was selected to favor either outcome.

## Characterization

Each original split evaluates {int(supports.n_members.iloc[0])} members and {int(supports.n_nonmembers.iloc[0])} nonmembers, with {int(supports.n_member_classes.min())}–{int(supports.n_member_classes.max())} observed member classes; {int(supports.n_member_records_in_classes_lt5_members.min())}–{int(supports.n_member_records_in_classes_lt5_members.max())} member records fall in classes with fewer than 5 members. Source: {src(A/'A_split_support.csv')}. Across the original seeds there are {distinct['n_distinct_original_member_evaluation_records']} distinct evaluated training records and the same {distinct['n_distinct_original_nonmember_evaluation_records']} held-out records; the nominal per-cell rows therefore overstate independent record information. Source: {src(A/'A_distinct_records.json')}. Nacionality has {probe['raw_joint_Nacionality_classes']} classes in the full processed data, and the minority codes 6/41 account for {share:.2%} of the attribute-only excess above its conditional null expectation. Sources: {src(OUT/'PROBE.json')}, {src(OUT/'KEY_FINDINGS.json')}. The raw majority-class contribution mostly reflects unequal member/nonmember macro-class denominators, while the memorization audit exposes independently coded category aliases; both effects are documented without changing the published primary statistic. Sources: {src(A/'A_attribute_centered_class_contributions.csv')}, {src(A/'A_encoding_dictionaries.csv')}.

## A: original-data characterization

{src(latest(A/'A_summary.md'))} provides effective record counts, every actual and scored class, per-class recall decomposition, per-cell null p-values/quarantine, epsilon/seed summaries, and descriptive rare-class and semantic-alignment sensitivities. Selected key metrics:

{table(metrics)}

Source: {src(A/'A_key_metrics.csv')}.

## B: reproduction

{table(bp[['instrument','generator','n_cells','T_obs','old_T3_p','p_hat','MC_SE','observed_reproduction_error','Holm_adjusted_family']])}

Source: {src(B/'B_pvalues.csv')}. Full method and updated Holm family: {src(latest(B/'B_summary.md'))}.

## C: replication

{table(cp_display)}

Source: {src(latest(D/'C_replication_tests.csv'))}. Independent split construction, reused sampler, frozen negative check, original/new effects, cluster intervals, generator defaults and complete ledger/provenance paths are explained in {src(latest(D/'C_summary.md'))}. The seed and release plan was fixed before new outcomes were inspected.

## Proposed supplement text

{' '.join(supplement)} Numeric sources: {src(latest(D/'C_replication_tests.csv'))}, {src(OUT/'KEY_FINDINGS.json')}, {src(B/'B_pvalues.csv')}.

## Proposed main-text sentence

{main_sentence} Source: {src(OUT/'VERDICTS.csv')}.

## Integrity

Before/after identical: **{integ['identical']}**; byte-identical: **{integ['byte_identical']}**. Inputs: {integ['n_inputs']}; changed files: {len(integ['differences'])}. Source: {src(OUT/'INTEGRITY.json')}. Compare consolidated baseline {src(integ['before'])} with {src(integ['after'])}; the original baseline is retained. No existing input, cached release, package, manuscript-format file or git state was modified. Independent direct-statistic, saved-CSV scoring and privacy-ledger checks passed; source: `D:\myproject\outputs_v3\phase7\VALIDATION.json`.

Pre-read timing caveat: a recursive discovery search reached nested files outside the initial hash scope; those files were added to the supplemental baseline before further analytical reads. This does not retroactively satisfy pre-read hashing for that discovery search. The before/after comparison verifies unchanged content, not perfect initial read timing. Exact scope: {src(OUT/'HASH_COVERAGE_NOTE.json')}.

## Every new file

'''
    reportpath=fresh(OUT/'PHASE7_REPORT.md'); filelist=fresh(OUT/'NEW_FILES.csv'); pastepath=fresh(OUT/'PASTE_BACK.txt'); scriptfiles=sorted((ROOT/'scripts/v3_revision').glob('phase7_*.py')); files=sorted(set([str(p) for p in OUT.rglob('*') if p.is_file()]+[str(p) for p in scriptfiles]+[str(reportpath),str(filelist),str(pastepath)])); cout(pd.DataFrame({'path':files}),filelist); body+='Complete machine-readable list: '+src(filelist)+'.\n\n'+'\n'.join('- '+src(p) for p in files)+'\n'; mout(body,reportpath)
    lines=['PHASE7 — LOCALIZED NACIONALITY FOLLOW-UP',f'Sources: {OUT/"VERDICTS.csv"}; {B/"B_pvalues.csv"}',f'Master seed={MASTER}; reproduction/replication B=20000.']
    for r in verdicts:
        if r['verdict']=='NOT COMPUTED': lines.append(f"{r['configuration']}: NOT COMPUTED; {r.get('reason','see report')}")
        else: lines.append(f"{r['configuration']}: {r['verdict']}; new adv={r['new_advantage']:.6f}, p={r['new_p']:.7f}, CI=[{r['CI95_low']:.6f},{r['CI95_high']:.6f}], evaluated cells={r['n_evaluated_new_cells']}.")
    for r in bp.itertuples(): lines.append(f"Original {r.instrument}: adv={r.T_obs:.6f}; p={r.p_hat:.7f}; MC SE={r.MC_SE:.7f}."+ (f' Updated Holm={r.Holm_adjusted_family:.7f}.' if pd.notna(r.Holm_adjusted_family) else ''))
    lines+=['New split seeds: '+','.join(map(str,cfg['new_split_seeds']))+' (fresh utility-stratified membership partitions).','Negative check: '+cfg['negative_control']['target']+'; exact new result in C_replication_tests.csv.','Rare-class, denominator and encoding diagnostics: A_characterize/A_summary.md.','SUPPLEMENT:']+supplement+['MAIN TEXT:',main_sentence,f'Integrity: byte-identical={integ["byte_identical"]}; changed inputs={len(integ["differences"])}.','Pre-read discovery-hash timing exception is disclosed in HASH_COVERAGE_NOTE.json.',str(reportpath)]
    if len(lines)>35: raise RuntimeError('Paste-back exceeds line limit')
    mout('\n'.join(lines)+'\n',pastepath); print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
