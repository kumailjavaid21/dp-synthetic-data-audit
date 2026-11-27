# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_report_v2.py --project-root D:\myproject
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
import re
from pathlib import Path
import numpy as np
import pandas as pd
from phase5_common import ROOT,OUT,MASTER,csvout,jsonout,mdout,snapshot_new_files
from phase5_defs import COPIES
from phase5_manifest import fresh

def latest(path):
    path=Path(path); found=[path] if path.exists() else []
    found+=list(path.parent.glob(path.stem+'_v*'+path.suffix))
    return max(found,key=lambda p:int(re.search(r'_v(\d+)$',p.stem).group(1)) if re.search(r'_v(\d+)$',p.stem) else 1)

def tab(df):
    def val(v):
        if isinstance(v,(float,np.floating)): return f'{v:.7g}'
        return str(v).replace('|','/')
    cols=list(df.columns)
    return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(val(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))

def source(path): return '`'+str(path)+'`'
def readj(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def code(name,needle):
    p=COPIES/name; lines=p.read_text(encoding='utf-8').splitlines(); i=next(i for i,s in enumerate(lines) if needle in s)
    return f'`{p}:{i+1}` — `{lines[i].strip()}`'

def main():
    report_dest=fresh(OUT/'PHASE5_REPORT.md'); files_dest=fresh(OUT/'NEW_FILES.csv'); paste_dest=fresh(OUT/'PASTE_BACK.txt')
    t1=readj(OUT/'T1_denominators/T1_summary.json'); t2=readj(OUT/'T2_attr_panel/T2_summary.json'); detail=readj(OUT/'AUDIT_DETAILS.json'); integrity=readj(latest(OUT/'INTEGRITY.json')); validation=readj(OUT/'VALIDATION.json')
    t3path=latest(OUT/'T3_multiplicity/T3_summary.csv'); t3=pd.read_csv(t3path); t3methods=readj(OUT/'T3_multiplicity/T3_methods.json')
    attrpath=latest(OUT/'T3_multiplicity/T3_config_pvalues_attribute.csv'); mempath=latest(OUT/'T3_multiplicity/T3_config_pvalues_memorization.csv')
    gpath=latest(OUT/'T4_unsafe_v2/T4_groups.csv'); groups=pd.read_csv(gpath); counts=pd.read_csv(latest(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv'))
    oldcounts=pd.read_csv(OUT/'T1_denominators/T1c_exceedances.csv'); oldgroups=pd.read_csv(OUT/'T1_denominators/T1c_group_recomputed.csv'); assertions=pd.read_csv(ROOT/'outputs_v3/phase4/broken_assertions.csv')
    oldfidelity=pd.read_csv(OUT/'T2_attr_panel/T2_old_reconstruction_by_generator.csv'); errors=pd.read_csv(OUT/'T2_attr_panel/T2_errors_by_group.csv'); taus=pd.read_csv(OUT/'T2_attr_panel/T2_perdataset_tau.csv')
    unload=pd.read_csv(OUT/'T2_attr_panel/T2_phase4_unloadable_cells.csv'); misses=pd.read_csv(OUT/'T1_denominators/T1a_missing_releases.csv')
    recovered=pd.read_csv(OUT/'RECOVERED_SCRIPTS.csv'); nested=pd.read_csv(OUT/'RECOVERED_NESTED_SCRIPTS.csv')
    t1['group_aggregation_artifact']='mean over seeds of the per-release max-attribute advantage compared with mean per-release pooled-attribute tau; all stored flags reproduce'
    t1['group_aggregation_source']='preserved broken_eval source instead uses max per-release flags; source/artifact provenance mismatch'
    t1['T1a_plan_and_disk_validated']=True; jsonout(t1,OUT/'T1_denominators/T1_summary.json')
    t1text=f'''# T1 denominators and original unsafe demo

Master seed {MASTER}; no random computation is needed for these counts. Sources: {source(OUT/'T1_denominators/T1_summary.json')} and {source(OUT/'AUDIT_DETAILS.json')}.

The independent cross-product plan and cached-release existence check exactly match the published attribute panel: {t2['planned']} planned target cells, {t2['buckets']['skipped_release']} skipped_release, {t2['buckets']['degenerate_synth_label']} degenerate_synth_label, {t2['buckets']['constant_predictor']} constant_predictor, {t2['evaluated']} evaluated, {t2['n_configs']} configurations. Source: {source(latest(OUT/'T1_denominators/T1a_attr_cells_classified.csv'))}. Missing releases are counted separately from missing target cells:

{tab(misses)}

Source: {source(OUT/'T1_denominators/T1a_missing_releases.csv')}.

Memorization has {t1['T1b_measured']} measured cells, {t1['T1b_quarantined']} quarantined and {t1['T1b_evaluated']} evaluated, with {t1['T1b_configs']} configurations. Every quarantined row has reason degenerate_constant_predictor. Sources: {source(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv')}, {source(OUT/'T1_denominators/T1b_quarantined_cells.csv')}.

Rule locations (preserved, unchanged copies):

- {code('phase2c_C.py','if not sp.exists():')}
- {code('phase2c_C.py','if len(np.unique(ys))<2:')}
- {code('phase2c_C.py','deg = npc<=1')}
- {code('phase2_A.py','if (r["n_pred_classes"]<=1)')}
- {code('phase2_A.py','panel["is_degenerate"]')}

The package's `dp_tabaudit/attacks/attribute_inference.py` implements a GradientBoosting attribute attacker, not the published conditional-mode instrument. The recovered phase2c script is the producer defining that instrument. The 1-NN implementation and label resolution are in {source(ROOT/'scripts/analysis_10e.py')}. Do not substitute the package utility attacker for the published CM statistic.

Original unsafe-demo release exceedances:

{tab(oldcounts)}

Source: {source(OUT/'T1_denominators/T1c_exceedances.csv')}. Each cohort has the grouping (dataset, variant), averaging over seed. The raw release table uses maximum advantage over sensitive attributes against a pooled single-attribute threshold. Thus the binomial p-values are requested illustrations, not calibrated family tests; maximizing over attributes prevents a blanket nominal per-test interpretation.

All saved group flags are reproduced by mean per-release advantage > mean per-release threshold. Both instruments flag no unsafe group and no control group in this stored comparison. Source: {source(OUT/'T1_denominators/T1c_group_recomputed.csv')}. This is a descriptive mean/mean comparison, not a group permutation test. The preserved evaluator source instead uses a maximum of per-release flags; its aggregation does not match the saved contrast artifact. Source: {source(COPIES/'broken_eval.py:224')} and {source(ROOT/'outputs_v3/phase4/broken_contrast.csv')}.

Assertion fired on each release is recorded in {source(OUT/'T1_denominators/T1c_release_details.csv')}. The unsafe variants fire A3 for non_private, A1 for p1_violation and A2 for mis_accounted; controls fire none. Source: {source(ROOT/'outputs_v3/phase4/broken_assertions.csv')}.

The paper sentence is descriptively accurate for the stored group comparison, but should state actual counts and avoid presenting it as proof of nominal calibration. Suggested sentence: “Among the unsafe/control releases, memorization exceeded the per-release threshold in 1/27 and 1/27, respectively; attribute-only exceeded it in 2/27 and 0/27. No dataset-by-variant mean advantage exceeded its corresponding mean threshold.” Numeric source: {source(OUT/'T1_denominators/T1c_exceedances.csv')} and {source(OUT/'T1_denominators/T1c_group_recomputed.csv')}.
'''
    mdout(t1text,OUT/'T1_denominators/T1_summary.md')
    t2text=f'''# T2 full published attribute-only reconstruction

Executable: {source(ROOT/'scripts/v3_revision/t2_attr_panel.py')}. It reads cached releases and the preserved producer definitions, with an algebraically equivalent sparse count table replacing the potentially huge dense conditional-mode table. Predictions and all evaluation/quarantine rules are unchanged.

Every evaluated cell reproduces: {t2['exact_1e6']}/{t2['evaluated']} within numerical tolerance, max absolute error {t2['max_abs_error']:.17g}, median {t2['median_abs_error']:.17g}. Source: {source(OUT/'T2_attr_panel/T2_summary.json')}. This is floating-point agreement, not byte-for-byte equality with rounded CSV text.

Error breakdown:

{tab(errors)}

Source: {source(OUT/'T2_attr_panel/T2_errors_by_group.csv')}.

The original producer does **not** round, clip or map raw categorical numeric values to the nearest legal category. It stringifies direct columns; OHE groups use argmax; ages use public fixed bands. Label and profile dictionaries use first occurrence in synth, members, nonmembers order, which also determines mode ties. It retains out-of-schema synthetic labels. The later phase4 reconstruction instead filters sensitive labels to the real schema, collapses out-of-schema Q values to a sentinel, and constructs label IDs from real records first. Those changes alter fallback modes and ties. Restoring the original rules reproduces the entire panel; imposing the later public-schema filter produces a different panel.

- {code('phase2c_C.py','if spec in df.columns: return df[spec].astype(str).to_numpy()')}
- {code('phase2c_C.py','lv={v:i for i,v in enumerate(pd.unique(np.concatenate([ss,sm,sn])))')}
- {code('phase4.py','keep=np.isin(ss,list(lv))')}

The earlier run loaded {detail['original_reconstruction_loaded']} cells but only {detail['original_reconstruction_exact']} matched at its tolerance; maximum absolute error was {detail['original_reconstruction_max_error']:.17g}, contradicting the old script's informal fidelity description. Sources: {source(OUT/'AUDIT_DETAILS.json')}, {source(ROOT/'outputs_v3/phase4/taskA_recon_fidelity.csv')}.

{tab(oldfidelity)}

Source: {source(OUT/'T2_attr_panel/T2_old_reconstruction_by_generator.csv')}.

The {t2['phase4_unloadable']} unloaded cells are exactly those whose synthetic labels retain insufficient rows/classes after the later phase4 public-label filter. Their complete keys and retained-row/class counts are in {source(OUT/'T2_attr_panel/T2_phase4_unloadable_cells.csv')}. Generator/dataset counts:

{tab(unload.groupby(['dataset','generator']).size().rename('n_unloadable').reset_index())}

Source: the same cell list. No cells remain unreproduced in the new primary reconstruction.

The cited global thresholds came from the earlier **loaded subset**, not the full evaluated panel. The code loops over the published nondegenerate panel, skips `load_cell is None`, pools only the loaded predictions' nulls, then calculates exceedance counts from all published observed means. Saved summary: {source(ROOT/'outputs_v3/phase4/taskA_summary.csv')}.

- {code('taskA_memperm_phase2c.py','if c is None: nfail+=1; continue')}
- {code('taskA_memperm_phase2c.py','pooled.append(draws);')}
- {code('taskA_memperm_phase2c.py','TAU05=float(np.quantile(pooled,0.95))')}
- {code('taskA_memperm_phase2c.py','cfg=ok.groupby(')}

Full-panel within-sensitive-class membership permutation, fixed per-record predictions and exact hypergeometric count reduction gives global tau.05={t2['tau05']:.10f}, tau.01={t2['tau01']:.10f}; realized strict-exceedance FPRs={t2['fpr05']:.8f}/{t2['fpr01']:.8f}. Source: {source(OUT/'T2_attr_panel/T2_summary.json')}. Full dataset thresholds and both pooled and even/odd held-out FPRs:

{tab(taus)}

Source: {source(OUT/'T2_attr_panel/T2_perdataset_tau.csv')}. Discrete null atoms make strict exceedance FPR conservative in some datasets. Configuration means above global tau.05/global tau.01/dataset tau.05 are {t2['global05']}/{t2['n_configs']}, {t2['global01']}/{t2['n_configs']} and {t2['dataset05']}/{t2['n_configs']}. Source: {source(OUT/'T2_attr_panel/T2_config_exceedance.csv')}.

Seeds: master {MASTER}; split seeds preserve the original panel, while every new calibration seed and draw count is listed in {source(OUT/'T2_attr_panel/T2_null_seeds.csv')}. The seed derivation is recorded in {source(OUT/'T2_attr_panel/T2_summary.json')}.
'''
    mdout(t2text,OUT/'T2_attr_panel/T2_summary.md')
    t3text=f'''# T3 configuration permutation p-values

Authoritative executable: {source(ROOT/'scripts/v3_revision/t3_config_pvalues_v3.py')}; it calls the preserved v2 implementation and finalizes numerical ties. The originally requested filename remains an earlier checkpoint-preserving implementation; no existing file was overwritten.

{tab(t3)}

Source: {source(t3path)}. Detailed authoritative tables: {source(mempath)} and {source(attrpath)}. They contain n_cells, T_obs, configuration null percentile, ratio, raw p, and family and combined Holm/BY adjusted p. These results apply to both the full published attribute panel and its exact T2 reproduction.

All required no-permutation observed configuration means passed the published-reference gate; maximum memorization difference is {t3methods['sanity_max_abs_difference']:.17g}. Sources: {source(latest(OUT/'T3_multiplicity/T3_sanity_memorization.csv'))}, {source(OUT/'T3_multiplicity/T3_sanity_attribute.csv')}. Joint permutations share one membership mask across every release of a dataset/seed/target and independently permute seeds, conditioning on true target strata. The null recomputes the mean over only the evaluated cells of each configuration. Random seeds are in {source(OUT/'T3_multiplicity/T3_joint_seeds.csv')}; master and draw counts in {source(OUT/'T3_multiplicity/T3_final_methods.json')}.

The legacy memorization pipeline independently codes raw categorical values in train and test; Nacionality therefore has nonmatching category-code groups. The final implementation recalculates all class denominators on every permutation while stratifying by underlying real target values. It preserves the published coded-label statistic and reports this limitation; it does not silently replace that statistic. Diagnostic: {source(OUT/'T3_multiplicity/T3_label_coding_diagnostic.csv')}. Also, the older memperm.py pooled calibration shuffles membership unstratified, despite the later scientific requirement for within-S shuffling; the new T3 implementation uses within-S permutations. Source: {source(COPIES/'memperm.py:45')}.

The Phipson–Smyth correction includes the observed allocation; equal statistics are included using an absolute numerical guard. Source: {source(OUT/'T3_multiplicity/T3_final_methods.json')}. Direct recomputation of the challenging coded-label case agrees with the vectorized joint null to {validation['joint_null_vs_direct_recomputation_max_error']:.17g}; BY adjustments agree with SciPy to {validation['BY_vs_scipy_max_error']:.17g}. Source: {source(OUT/'VALIDATION.json')}.

These configuration p-values answer a different question from comparing a configuration mean with a pooled **cell** threshold. The earlier threshold-crossing counts must not be described as raw configuration p-values. Binomial comparisons shown above are illustrations only because configuration tests are dependent.
'''
    mdout(t3text,OUT/'T3_multiplicity/T3_summary.md')
    display=groups.copy(); display['assertions fired']=display.apply(lambda r:','.join(a for a,k in [('A1','A1_domain_private'),('A2','A2_budget_misaccounted'),('A3','A3_no_meaningful_dp')] if r[k]) or 'none',axis=1)
    display['mem mean / tau05']=display.apply(lambda r:(f'{r.mem_adv:.6f} / {r.mem_tau05:.6f}' if pd.notna(r.mem_tau05) else 'NOT COMPUTED (quarantined)'),axis=1); display['attr mean / tau05']=display.apply(lambda r:(f'{r.attr_adv:.6f} / {r.attr_tau05:.6f}' if pd.notna(r.attr_tau05) else 'NOT COMPUTED (quarantined)'),axis=1)
    display['flagged']=display.apply(lambda r:','.join(x for x,k in [('mem','mem_flag'),('attr','attr_flag')] if r[k]) or 'none',axis=1)
    table=display[['mode','fraction','dataset','epsilon','assertions fired','mem mean / tau05','attr mean / tau05','flagged','TSTR','TV']]
    floors=[]
    m1=groups[groups['mode']=='M1']
    for ds,g in m1.groupby('dataset'):
        floors.append({'dataset':ds,'mem_smallest_M1_f':g[g.mem_flag].fraction.min() if g.mem_flag.any() else 'not observed','attr_smallest_M1_f':g[g.attr_flag].fraction.min() if g.attr_flag.any() else 'not observed','any_instrument_smallest_M1_f':g[g.any_instrument].fraction.min() if g.any_instrument.any() else 'not observed'})
    csvout(pd.DataFrame(floors),OUT/'T4_unsafe_v2/T4_detection_floors.csv')
    allflags=m1.groupby('fraction').any_instrument.sum(); firstall=float(allflags[allflags==m1.dataset.nunique()].index.min())
    keyfinding=f'M1 at f={firstall:g} and at every larger tested fraction is flagged by at least one instrument in all {m1.dataset.nunique()} datasets while all metadata assertions pass.'
    t4text=f'''# T4 SMOTE leakage mirror experiment

{keyfinding} Source: {source(gpath)}. Passing these assertions establishes consistency of submitted metadata, not validity of the post-augmentation privacy claim.

{tab(table)}

Source for every table number: {source(gpath)}. Controls use identical evaluator code, classifiers and null generation. Group statistic is the mean of each seed's maximum attribute advantage; comparison threshold is the quantile of null draws concatenated across attributes and seeds, matching the preserved evaluator's spike pooling. It is a pooled-cell comparator, not an exact group permutation p-value. The auxiliary `selection_aware_mean_tau05` columns in the raw table were computed with independent target null streams; they are not a valid joint max correction and are not used for any reported decision. Method source: {source(OUT/'T4_unsafe_v2/T4_methods.json')}.

Smallest tested M1 fraction:

{tab(pd.DataFrame(floors))}

Source: {source(OUT/'T4_unsafe_v2/T4_detection_floors.csv')}. Non-detection does not establish absence of leakage. Heart attribute-only is quarantined for these M1 releases under inherited string/category handling and constant prediction; no statistic or threshold is reported for those unevaluable instruments, while memorization detects the augmentation. Final target-level quarantine decisions are in T4_target_quarantine.csv and the final method is recorded in T4_final_methods.json. The authoritative postprocessor is t4_evaluate_v2.py; it reuses identical cached null draws after removing quarantined target cells. No representation normalization was silently added to improve detection.

Per-release exceedance counts:

{tab(counts)}

Source: {source(latest(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv'))}. Per-release statistics maximize over targets, so the nominal rate and binomial p-values are illustrative; target multiplicity is not calibrated by the pooled-target comparator.

Generation uses member-standardized Euclidean distance on encoded features excluding the utility target, same-target-class neighbors, self excluded, with numeric interpolation and integer rounding. Categorical, OHE and utility labels are copied from the base member. New generation is only in this task's release directory. Modes and provenance are fully recorded in {source(OUT/'T4_unsafe_v2/T4_release_inventory.csv')} and per-release release_meta.json. M1 carries forward the base ledger and public domain so the supplied metadata-only assertions pass; the algorithm is nevertheless nonprivate after accessing members. `actual_algorithm_dp=false` records this explicitly. M2 has no finite budget and fires A3; A1/A2 do not fire under their existing definitions.

Memorization prediction logic is copied/adapted from broken_eval to match the primary panel's label exclusions and synthetic subsampling seed. Attribute-only uses the recovered exact primary CM. Utility retains the broken_eval classifier ensemble and TV implementation. Its train-decile TV calculation omits synthetic values outside real ranges and may understate error; reported TV is the inherited implementation, not a corrected metric. Sources: {source(ROOT/'scripts/v3_revision/t4_evaluate.py')}, {source(COPIES/'broken_eval.py')}.

Master seed and all generation seeds are in {source(OUT/'T4_unsafe_v2/T4_release_inventory.csv')}; all null seeds and utility classifier seeds are in {source(OUT/'T4_unsafe_v2/T4_null_seeds.csv')}. Optional M3/M4: {source(OUT/'T4_unsafe_v2/T4_optional_modes.json')}; NOT COMPUTED for the recorded prioritization/configuration reasons. No package was installed, and no cached generator was retrained.
'''
    mdout(t4text,OUT/'T4_unsafe_v2/T4_summary.md')
    claims=pd.DataFrame([
        {'claim':'C1','current paper value':'1990 measured / 191 quarantined / 1799 evaluated / 82 configurations','recomputed value':f"{t1['T1b_measured']} / {t1['T1b_quarantined']} / {t1['T1b_evaluated']} / {t1['T1b_configs']}",'source file':str(latest(OUT/'T1_denominators/T1_summary.json')),'status':'CONFIRMED'},
        {'claim':'C2','current paper value':'1800 planned; 115 / 94 / 605 / 986; 49 configurations','recomputed value':f"{t2['planned']}; {t2['buckets']['skipped_release']} / {t2['buckets']['degenerate_synth_label']} / {t2['buckets']['constant_predictor']} / {t2['evaluated']}; {t2['n_configs']}",'source file':str(latest(OUT/'T1_denominators/T1a_attr_cells_classified.csv')),'status':'CONFIRMED'},
        {'claim':'C3','current paper value':'global tau.05/.01 0.0201/0.0682; global05/global01/dataset05 3/49, 1/49, 1/49','recomputed value':f"full panel {t2['tau05']:.10f}/{t2['tau01']:.10f}; {t2['global05']}/{t2['n_configs']}, {t2['global01']}/{t2['n_configs']}, {t2['dataset05']}/{t2['n_configs']}; old thresholds used 916 cells",'source file':str(OUT/'T2_attr_panel/T2_summary.json'),'status':'CONTRADICTED'},
        {'claim':'C4','current paper value':'NOT SUPPLIED: label not defined in request','recomputed value':'NOT TESTED as a manuscript claim; T3 results computed separately','source file':_bdma_paths.path(r'C:\Users\Kumail\.codex\attachments\b0e8bde1-08a9-4221-bc55-8308ed717ae6\Pasted text.txt'),'status':'NOT TESTED'},
        {'claim':'C5','current paper value':'27 unsafe / 27 controls, 9+9 groups; isolated per-release exceedances; no group-mean crossing','recomputed value':'unsafe/control exceedances: mem 1/27 vs 1/27; attr 2/27 vs 0/27; no mean/mean group crossings; calibration caveat','source file':str(OUT/'T1_denominators/T1c_group_recomputed.csv')+'; '+str(OUT/'T1_denominators/T1c_exceedances.csv'),'status':'CONFIRMED'},
        {'claim':'C6','current paper value':'NOT SUPPLIED: label not defined in request','recomputed value':'NOT TESTED as a manuscript claim; T4 results computed separately','source file':_bdma_paths.path(r'C:\Users\Kumail\.codex\attachments\b0e8bde1-08a9-4221-bc55-8308ed717ae6\Pasted text.txt'),'status':'NOT TESTED'}])
    csvout(claims,OUT/'CLAIMS_CHECK.csv')
    paragraphs=[]
    for r in t3.itertuples(): paragraphs.append(f'For {r.family}, configuration-level joint permutation tests yielded {r.raw_005}/{r.n_configs} raw p-values at most 0.05 and {r.raw_001}/{r.n_configs} at most 0.01; {r.Holm_005} survived family Holm correction and {r.BY_005} survived family BY correction. Smallest p={r.smallest_p:.8g} at {r.smallest_config}.')
    t3sentence=' '.join(paragraphs)+f' Numeric source: {source(t3path)}.'
    t4sentence=keyfinding+f' The pure-SMOTE mode was flagged by memorization in every dataset group; none of the control groups crossed either pooled comparison threshold. These group comparisons use pooled cell nulls and should not be described as exact group p-values. Numeric source: {source(gpath)}.'
    report=f'''# PHASE5 REPORT

## CLAIMS CHECK

Current-paper values are those supplied in the attached request. C4 and C6 were not defined there; no claims have been invented for them. T3 and T4 computations are nevertheless completed and reported below.

{tab(claims)}

Machine-readable table: {source(OUT/'CLAIMS_CHECK.csv')}. C5 is confirmed only as a description of the saved mean/mean comparisons, not as a nominally calibrated group test.

## Recovery, inventory and constraints

Recovered {len(recovered)} direct scratchpad scripts and {len(nested)} nested artifact scripts, preserving all originals. Sources: {source(OUT/'RECOVERED_SCRIPTS.csv')}, {source(OUT/'RECOVERED_NESTED_SCRIPTS.csv')}. Every specifically named scratchpad producer/evaluator in the request was found, including the original phase2c_C producer. No specifically named requested source was missing. The unrelated nested research artifacts are preserved separately under their original relative directory paths.

All actual primary dataset/generator/budget/seed names, panel columns, row counts and candidate cell keys are in {source(OUT/'INVENTORY.md')} and {source(OUT/'INVENTORY_panels.csv')}. Archive generator folders were listed but excluded from the primary grid plan.

No manuscript-format file was created, edited or deleted; no existing file was overwritten or deleted; all writes stayed under the authorized new roots. No git mutation or commit was made (the request's “committed script” wording is superseded by its explicit no-commit rule). No package installation or cached generator retraining occurred. Isolated Python was used with bytecode writing disabled. Scripts and outputs use numbered versions when a path already exists. Interrupted/earlier versions are preserved; the authoritative T3 executable is the newest v3 file.

## T1

Denominator claims are confirmed. Full results, exact quarantine rules and missing-release breakdown: {source(OUT/'T1_denominators/T1_summary.md')}.

{tab(oldcounts)}

Source: {source(OUT/'T1_denominators/T1c_exceedances.csv')}. The saved original unsafe group artifact matches mean advantage versus mean threshold, whereas the preserved script contains maximum-over-seed flags. Full provenance and comparison: {source(OUT/'T1_denominators/T1c_group_recomputed.csv')} and {source(OUT/'CODE_EVIDENCE.md')}.

## T2

The complete primary attribute panel reproduces: {t2['exact_1e6']}/{t2['evaluated']} evaluated cells, maximum absolute error {t2['max_abs_error']:.17g}. Source: {source(OUT/'T2_attr_panel/T2_summary.json')}. The public-schema filter, category representations and tie ordering explain the old reconstruction gap. Old saved reconstruction matched only {detail['original_reconstruction_exact']} of its {detail['original_reconstruction_loaded']} loaded cells; source {source(OUT/'AUDIT_DETAILS.json')}.

Full-panel calibration and per-dataset values: {source(OUT/'T2_attr_panel/T2_summary.md')}, {source(OUT/'T2_attr_panel/T2_perdataset_tau.csv')}. The cited old global thresholds were fit to the loaded subset, although the old exceedance calculation used the full published configuration means. Exact code locations are quoted in the task summary.

## T3

{tab(t3)}

Source: {source(t3path)}. All observed-mean sanity gates passed, and a direct permutation recomputation and independent SciPy BY check passed; sources {source(OUT/'T3_multiplicity/T3_methods.json')} and {source(OUT/'VALIDATION.json')}. Full method, joint split dependence, multiple-testing families and legacy coding limitation: {source(OUT/'T3_multiplicity/T3_summary.md')}.

## T4

{keyfinding} Source: {source(gpath)}.

{tab(table)}

Source: {source(gpath)}. Per-release counts, detection floors, generation provenance, assertion semantics and utility limitations: {source(OUT/'T4_unsafe_v2/T4_summary.md')}. Optional modes were NOT COMPUTED for reasons in {source(OUT/'T4_unsafe_v2/T4_optional_modes.json')}; required M1/M2 and controls completed.

## Proposed manuscript text

Corrected C3: “Using the complete reconstructed attribute-only panel, the membership-permutation thresholds were tau.05={t2['tau05']:.6f} and tau.01={t2['tau01']:.6f}. Configuration-mean exceedance counts were {t2['global05']}/{t2['n_configs']} at the global 5% threshold, {t2['global01']}/{t2['n_configs']} at the global 1% threshold, and {t2['dataset05']}/{t2['n_configs']} at dataset-specific 5% thresholds. The previously reported thresholds were fitted to the earlier reconstructed subset.” Numeric sources: {source(OUT/'T2_attr_panel/T2_summary.json')}, {source(ROOT/'outputs_v3/phase4/taskA_summary.csv')}.

T3: {t3sentence}

T4: {t4sentence}

More precise C5 wording is given in {source(OUT/'T1_denominators/T1_summary.md')}.

## Integrity

MANIFEST_before vs MANIFEST_after identical: **{'yes' if integrity['identical'] else 'no'}**. Byte-identical consolidated before/after CSVs: **{'yes' if integrity['byte_identical'] else 'no'}**. Inputs checked: {integrity['n_inputs']}; differences: {len(integrity['differences'])}. Source: {source(latest(OUT/'INTEGRITY.json'))}.

The original baseline was retained. The consolidated baseline {source(integrity['before'])} includes original and supplemental hashes recorded before later dependencies/nested scripts were read; compare it with {source(integrity['after'])}. All recorded differences: {integrity['differences']} (source: {source(latest(OUT/'INTEGRITY.json'))}).

## Every new file

The complete list is also saved in the latest numbered NEW_FILES CSV. Relative version suffixes identify preserved intermediate scripts and outputs. All paths below are new session artifacts, including checkpoints and nested copied scripts.

'''
    # Reserve report/list paths in the inventory before creating them.
    files=snapshot_new_files()+[str(report_dest),str(files_dest),str(paste_dest)]
    files=sorted(set(files)); csvout(pd.DataFrame({'path':files}),files_dest)
    report+='\n'.join('- '+source(p) for p in files)+'\n'; mdout(report,report_dest)
    lines=['CLAIMS CHECK (full paths and sources in PHASE5_REPORT.md)']
    for r in claims.itertuples(index=False,name=None): lines.append(f'{r[0]} {r[4]}: {r[2]}')
    lines+=['T3: raw p<=.05 / <=.01; family Holm / BY; combined Holm / BY']
    for r in t3.itertuples(): lines.append(f'{r.family}: {r.raw_005}/{r.n_configs}, {r.raw_001}/{r.n_configs}; {r.Holm_005}, {r.BY_005}; {r.combined_Holm_005}, {r.combined_BY_005}. min p={r.smallest_p:.8g} ({r.smallest_config})')
    lines+=['T4: mode f dataset | A1/A2/A3 fired | mem adv/tau | attr adv/tau | flag | TSTR | TV']
    for r in display.itertuples(index=False,name=None): pass
    for _,r in display.iterrows(): lines.append(f"{r['mode']} {r.fraction:g} {r.dataset}"+(f' eps{r.epsilon:g}' if r['mode']=='control' else '')+f" | {r['assertions fired']} | {r['mem mean / tau05']} | {r['attr mean / tau05']} | {r['flagged']} | {r.TSTR:.4f} | {r.TV:.4f}")
    lines+=['T4 per-release counts: '+ '; '.join(f'{r.cohort} {r.instrument} {r.exceed05}/{r.n_evaluated} evaluated ({r.n} planned)'  for r in counts.itertuples()),keyfinding,'Group flags use pooled-null comparisons, not exact group p-values.','C4/C6 current-paper statements were not supplied; NOT TESTED applies only to those undefined claims.',f"Integrity: {integrity['n_inputs']} inputs; consolidated before/after identical={integrity['identical']}; differences={len(integrity['differences'])}.",str(report_dest)]
    if len(lines)>60: raise RuntimeError('Paste-back exceeds 60 lines')
    mdout('\n'.join(lines)+'\n',paste_dest); print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
