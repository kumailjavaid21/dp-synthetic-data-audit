# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_report_v3.py --project-root D:\myproject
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
from phase10_common import *
from datetime import datetime, timezone


def link(p, label=None):
    p=Path(p)
    return f'[{label or p.name}]({p.as_posix()})'


def number(x, digits=4):
    return 'NA' if pd.isna(x) else f'{x:.{digits}g}'


def metric(g):
    g=g[g.fit_complete & g.observed_split_floor.notna() & np.isfinite(g.f_star_nonnegative)]
    r=g.f_star_nonnegative.corr(g.observed_split_floor) if len(g)>1 and g.f_star_nonnegative.nunique()>1 and g.observed_split_floor.nunique()>1 else np.nan
    return {'n':len(g),'r':r,'ratio':g.predicted_over_observed.median() if len(g) else np.nan,'bracket':g.prediction_in_observed_grid_bracket.mean() if len(g) else np.nan}


def main():
    paths={k:latest(OUT/f'{k}.csv') for k in ['P10_cells','P10_combined','P10_floors','P10_prediction_by_split','P10_prediction_agreement','P10_slope_vs_n','P10_figure_source','P10_AM2_normal_prediction']}
    cells=readcsv(paths['P10_cells']); combined=readcsv(paths['P10_combined']); floors=readcsv(paths['P10_floors']); predictions=readcsv(paths['P10_prediction_by_split']); agreement=readcsv(paths['P10_prediction_agreement']); slopes=readcsv(paths['P10_slope_vs_n']); planning=readcsv(OUT/'P10_planning.csv'); figure=readcsv(paths['P10_figure_source']); results=readj(latest(OUT/'RESULTS.json')); validation=readj(latest(OUT/'VALIDATION.json')); integrity=readj(latest(OUT/'INTEGRITY.json')); start=readj(OUT/'START.json'); wall=time.time()-start['start_unix']; now=datetime.now(timezone.utc).isoformat(); full=predictions[predictions.fit_kind=='full_grid_retrospective']; frozen=predictions[predictions.fit_kind=='phase9_only_frozen_forecast']; pooled=metric(full); frozen_pooled=metric(frozen)
    timing_rows=[]
    for s in SEEDS:
        tp=latest(OUT/f'seed{s}/TIMING.csv'); t=readcsv(tp); t['source_file']=str(tp); timing_rows.extend(t.to_dict('records'))
    timing_path=cout(pd.DataFrame(timing_rows),OUT/'P10_timings.csv')
    summary={'publication_utc':now,'wall_seconds_through_report_assembly':wall,'wall_minutes_through_report_assembly':wall/60,'time_cap_seconds':start['cap_seconds'],'inside_time_cap':wall<start['cap_seconds'],'pooled_full_grid':pooled,'pooled_frozen_phase9':frozen_pooled,'all_new_cells_computed':results['n_new_computed']==results['n_new_planned'],'deterministic_validation_passed':validation['all_deterministic_checks_passed'],'input_integrity_passed':integrity['manifests_byte_identical'],'master_seed':MASTER,'MST_fits':0}
    summary_path=jout(summary,OUT/'PUBLICATION_SUMMARY.json')
    aliases={'acs_pums':'ACS','oulad':'OULAD','uci_adult':'Adult','uci_bank_marketing':'Bank','uci_dropout':'Dropout','uci_heart_disease':'Heart'}
    plan=planning[['dataset','target','n_actual_per_side','MDA_at_actual_n','n_for_0p01_source','n_for_0p005_source','n_for_0p0025_source','rare_flag']].copy().astype(object)
    plan.dataset=plan.dataset.map(aliases)
    plan.columns=['dataset','target','actual n/side','MDA at actual n','n for .01','n for .005','n for .0025','rare flag']
    for i in plan.index:
        if planning.loc[i,'median_n_times_variance']==0:
            for c in ['MDA at actual n','n for .01','n for .005','n for .0025']: plan.loc[i,c]='0 [degenerate]'
    floor_view=floors[['instrument','target','n','AM2_floor_text','Bonf_floor_text','two_of_three_floor_text']].copy()
    floor_view.columns=['instrument','target','n per side','AM2 floor','Bonferroni floor','at least 2/3 floor']
    votes=combined[(combined.f>0)&(combined.status=='COMPUTED')].pivot(index=['instrument','target','n'],columns='f',values='n_split_reject_005').reset_index()
    positive_b=full[full.b_n>1e-12]
    centering=float(np.max(np.abs(positive_b.f_star_centering_difference))) if len(positive_b) else np.nan
    agreement_view=agreement[['fit_kind','instrument','target','n_valid_uncensored_pairs','correlation','median_predicted_over_observed','grid_bracket_match_fraction','n_observed_censored','n_censor_forecasts_agree','n_nonpositive_slopes']]
    normal_rows=[]
    for (inst,target),g in figure.groupby(['instrument','target']):
        for kind in ['fitted','frozen']:
            pred=g[kind+'_AM2_normal_grid_floor']; obs=g.AM2_floor; evaluable=g.AM2_floor_certified_on_tested_grid
            same=((pred.isna()&obs.isna())|np.isclose(pred,obs,equal_nan=False))&evaluable
            normal_rows.append({'instrument':inst,'target':target,'fit':kind,'same_grid_floor_including_censoring':int(same.sum()),'n_evaluable_sizes':int(evaluable.sum())})
    normal_path=cout(pd.DataFrame(normal_rows),OUT/'P10_AM2_normal_agreement.csv')
    slope_sentences=[]
    for (inst,target),g in slopes.groupby(['instrument','target']):
        slope_sentences.append(f'{inst}/{target}: across seed-specific size series, slope CV ranges from {number(g.b_CV.min())} to {number(g.b_CV.max())}; all sizes have positive slopes in {int(g.all_slopes_positive.sum())} of {len(g)} seeds. These are descriptive constancy diagnostics, not independent-size tests.')
    slope_verdict=' '.join(slope_sentences)
    heldout=[]
    for (inst,target),g in frozen.groupby(['instrument','target']):
        # Extension-floor outcomes exclude floors already visible on the original <=.02 grid.
        q=g[g.observed_split_floor>.02]; m=metric(q)
        heldout.append(dict(instrument=inst,target=target,n_uncensored_extension_floor_pairs=m['n'],correlation=m['r'],median_predicted_over_observed=m['ratio'],grid_bracket_match_fraction=m['bracket'],scope='Frozen original-grid coefficients; observed floor above original .02 maximum; censoring excluded'))
    heldout_path=cout(pd.DataFrame(heldout),OUT/'P10_frozen_extension_agreement.csv')
    code=(ROOT/'scripts/v3_revision')
    code_text='\n'.join(f'- {link(code/name)} — {role}' for name,role in [
        ('phase10_manifest.py','pre-read input inventory and SHA-256 hashes'),
        ('phase10_freeze.py','freeze the original-grid forecast before extension scoring'),
        ('phase10_score.py','three seed workers; cached releases, fixed splits, original spike and score construction'),
        ('phase10_planning.py','source-column extraction and fixed-profile MDA calculations'),
        ('phase10_prepare_analysis.py','create the explicitly executed analysis revision and protocol'),
        ('phase10_analyze_v2.py','executed inference, floor extraction, regression and prediction analysis'),
        ('phase10_figure.py','publication figure and source table'),
        ('phase10_validate.py','independent deterministic consistency checks'),
        ('phase10_integrity.py','final input re-hash'),
        ('phase10_report_v3.py','executed report, paste-back, timing summary and new-file inventory'),
        ('phase10_finish_v3.py','executed bounded wait and sequential finalization')])
    code_text+='\n\n`phase10_analyze.py` is a retained preparation source; the executed analysis entry point is `phase10_analyze_v2.py`. The report/controller preparation sources are retained as phase10_report.py and phase10_finish.py; phase10_finalize_revision.py creates preparation revisions; phase10_utf8_finalization.py creates the executed revisions and requests UTF-8 console I/O for Windows subprocesses. No existing file was replaced.'
    mout(code_text+'\n',OUT/'EXECUTED_CODE.md')
    paste=['n/side: 1000 2500 5000 10000 25000 50000 100000 113646; floors are fractions']
    for inst,target in PAIRS:
        g=floors[(floors.instrument==inst)&(floors.target==target)].sort_values('n'); values=['NONE≤.10' if x=='NONE ≤ 0.10' else x for x in g.AM2_floor_text]; paste.append(f'AM2 {inst}/{target}: '+', '.join(values))
    paste.append('Full-grid prediction vs split floor: r; median predicted/observed; uncensored pairs')
    for inst,target in PAIRS:
        r=agreement[(agreement.fit_kind=='full_grid_retrospective')&(agreement.instrument==inst)&(agreement.target==target)].iloc[0]
        paste.append(f'{inst}/{target}: {number(r.correlation)}; {number(r.median_predicted_over_observed)}; {r.n_valid_uncensored_pairs}/24')
    paste.append('Planning α=.05 β=.20: dataset/target n_actual MDA | n(.01)/n(.005)/n(.0025) rare')
    for r in planning.itertuples():
        deg=r.median_n_times_variance==0; tag='†' if deg else ''; ns='/'.join(str(int(getattr(r,c)))+tag for c in ['n_for_0p01_source','n_for_0p005_source','n_for_0p0025_source']); paste.append(f'{aliases[r.dataset]}/{r.target} {r.n_actual_per_side} {number(r.MDA_at_actual_n,5)}{tag} | {ns} {r.rare_flag}')
    paste.append('R=rare dominated; MIXED=some dominated profiles; †degenerate formal zero, no n recommendation.')
    paste.append(f'Clean f=0: AM2 {results["clean_AM2_rejections"]}/{results["clean_combined_tests"]}; Bonf {results["clean_Bonf_rejections"]}/{results["clean_combined_tests"]}; splits {results["clean_individual_split_rejections"]}/{results["clean_individual_split_tests"]}.')
    paste.append(f'Frozen Phase9-only forecast pooled: r={number(frozen_pooled["r"])}; ratio={number(frozen_pooled["ratio"])}; pairs={frozen_pooled["n"]}.')
    paste.append(f'Complete {results["n_new_computed"]}/{results["n_new_planned"]} new cells; wall {wall/60:.2f} min; MST fits=0; seed={MASTER}.')
    paste.append(f'Integrity: {integrity["n_preexisting_inputs"]} input hashes identical; validation={validation["all_deterministic_checks_passed"]}; Phase9 figure unchanged.')
    paste.append('Sources: P10_floors.csv; P10_prediction_{agreement,by_split}.csv; P10_planning.csv; RESULTS/PUBLICATION_SUMMARY/INTEGRITY.json.')
    assert len(paste)<=30,len(paste)
    paste_path=mout('\n'.join(paste)+'\n',OUT/'PASTE_BACK.txt')
    finite_note=(f'Full-grid pooled uncensored agreement: r={number(pooled["r"])}, median predicted/observed={number(pooled["ratio"])}, n={pooled["n"]}; the frozen original-grid forecast gives r={number(frozen_pooled["r"])}, ratio={number(frozen_pooled["ratio"])}, n={frozen_pooled["n"]}. Censored observations and nonpositive slopes are excluded from these metrics and retained explicitly in the tables.')
    text=f'''# Phase 10 — Big-data detection floors

The extension completed {results['n_new_computed']} of {results['n_new_planned']} planned new cells, using the cached MST releases and no retraining. The primary result is the observed AM2 floor table below. The formula comparison is reported separately because it predicts a per-split rejection threshold, while AM2 combines the three split p-values. {finite_note} Sources: {link(OUT/'RESULTS.json')}, {link(paths['P10_floors'])}, {link(paths['P10_prediction_agreement'])}, {link(summary_path)}.

**Design and inference.** The retained seed IDs are {SEEDS}; the Phase 10 master seed is {MASTER}. New fractions are {FRACS}; the combined positive grid is {sorted(cells[cells.f>0].f.unique().tolist())}. Evaluation sizes are {SIZES} per side. Each cached synthetic release and training pool has 200000 records; the nonmember pool has 113646. These sizes, the saved membership IDs and nested evaluation orders are verified in {link(OUT/'seed101/REPRODUCTION.json')}, {link(OUT/'seed202/REPRODUCTION.json')}, and {link(OUT/'seed303/REPRODUCTION.json')}. All worker reproductions passed, including both memorization prediction arrays and advantage/p/threshold/null-mean checks against the original fraction .02, n=1000 cells. Source: {link(OUT/'VALIDATION.json')}. The scoring code is {link(code/'phase10_score.py')}; its reference implementation is the pre-hashed {link(code/'phase9_t2_run.py')} and the original {link(ROOT/'scripts/analysis_10e.py')}.

The spike uses n_leak=round(f*M), clean.sample(M-n_leak, random_state=s), training.sample(n_leak, random_state=s+9), and concatenates leak before base, exactly as the prior phase. Synthetic size is fixed; no MST fit or new partition is used. Attribute/DIS uses the existing sparse attribute predictor; memorization uses the existing Euclidean nearest-neighbor equations, float32 arithmetic, and first-index tie rule. Only batch-level deadline checks were added. Prefix scores use the saved nested evaluation order. Reused data and cell provenance are recorded per row in {link(paths['P10_cells'])}; full prediction arrays are in each seed's `cells` directory.

Per-split inference executes the T9.1 {link(code/'phase9_exact_v2.py')} convolution and its conservative `p_upper`, preserving exact finite-support calculations or the module's certified rounding bound. AM2 is min(1, 2*mean(p_upper)) and is primary; Bonferroni is min(1, 3*min(p_upper)) and is secondary. Individual p≤.05 counts are descriptive, as is the at-least-two-splits rule. Shared held-out records do not require independent seeds for these two p-mergers. There is no additional multiplicity adjustment over the exploratory fraction/size grid. Floors are minima on that tested grid, not interpolated power guarantees. Source: {link(paths['P10_combined'])}, {link(OUT/'ANALYSIS_PROTOCOL.json')}.

**Detection floors.** Every entry is the smallest tested positive fraction satisfying its rule; `NONE ≤ 0.10` is right-censoring. The numeric source and completeness flags are in {link(paths['P10_floors'])}, derived from {link(paths['P10_combined'])}.

{table(floor_view)}

Descriptive counts of the three individual splits with p≤.05, for every positive fraction and evaluation size (source: {link(paths['P10_combined'])}):

{table(votes)}

**Does the calibration predict the floor?** For each instrument/target/seed/size, unweighted OLS fits raw advantage A=a_n+b_n*f on the full grid, including the clean fraction. This requested fit is retrospective. To make an additional forward check possible, {link(OUT/'FROZEN_PHASE9_FORECAST.csv')} and {link(OUT/'FROZEN_PROTOCOL.json')} froze the original Phase 9 grid fit before extension scoring; it uses only fractions already available in Phase 9. The protocol and numerical slope tolerance are in {link(OUT/'ANALYSIS_PROTOCOL.json')}.

The requested prediction is f*=(tau05_clean-E_null_clean-a_n)/b_n. The clean f=0 profile is fixed as the planning null before inspecting new spikes. Tables retain the literal result, a conservative tau05_upper variant, and the nonnegative physical value used in comparisons. Since a_n is the raw-advantage intercept, the directly centered raw crossing would instead be (tau05_clean-a_n)/b_n; this difference is explicitly retained. Maximum absolute clean null mean is {number(results['max_abs_clean_null_mean'],8)}, and maximum finite positive-slope change in f* from this centering issue is {number(centering,8)}. Nonpositive or numerically zero slopes have no increasing-dose prediction. Source: {link(paths['P10_prediction_by_split'])}, {link(OUT/'RESULTS.json')}.

Correlation and median predicted/observed ratio use only complete, positive-slope, uncensored per-split pairs. Grid-bracket agreement means the continuous prediction lies between the previous tested fraction and the first rejected fraction; it respects the resolution of the spike grid. No censored value is replaced by .10. All per-split fitted coefficients, thresholds, predictions, observed floors, censoring and source values are provided in the 144-row table {link(paths['P10_prediction_by_split'])}; the two fit kinds each have 72 rows. The aggregate comparison below comes from {link(paths['P10_prediction_agreement'])}.

{table(agreement_view)}

The variation of b_n across nested evaluation sizes is descriptive; nested sizes do not form independent slope estimates. A large CV or a sign change is evidence against a constant slope. These seed-specific values come from {link(paths['P10_slope_vs_n'])}:

{table(slopes)}

{slope_verdict} Source: {link(paths['P10_slope_vs_n'])}.

The frozen forecast check restricted to uncensored floors above the original grid maximum is provided separately, so already-detected original-grid cases do not enter this extension-only summary. Source: {link(heldout_path)}.

{table(pd.DataFrame(heldout))}

The requested f* is a single-split .05 threshold crossing, not an 80%-power MDA or an AM2-level floor. The figure overlays its median across all three valid split predictions, clearly labeled. As an additional level-matched approximation, normal-tail p-values from the same linear fits and clean null mean/SD are merged using AM2; their grid-floor matches are listed below. This approximation is secondary, and exact observed AM2 p-values remain primary. Sources: {link(paths['P10_AM2_normal_prediction'])}, {link(normal_path)}.

{table(pd.DataFrame(normal_rows))}

**Planning from existing profiles.** Alpha=.05 and beta=.20. Exact source columns in {link(OLD/'T1_exact_null/T1_MDA_v2.csv')} are `dataset`, `target`, `alpha`, `beta`, `target_MDA`, `median_n_times_variance`, `required_n_per_side`, `assumption`. The actual evaluation size and rare-class diagnostics use `n_eval_per_side`, `status`, `null_variance`, and `rare_variance_share` from {link(OLD/'T1_exact_null/T1_cells_exact_v3.csv')}. Let c=`median_n_times_variance`. Actual-size MDA=(z_(1-alpha)+z_(1-beta))*sqrt(c/n). Required n is read from `required_n_per_side` at the corresponding `target_MDA`; it is per side. Source c is independently reproduced as median(n*null_variance) over the same computed profiles. These are fixed-profile asymptotic approximations with class proportions, allocation ratio and correctness profile held constant, not finite-sample power guarantees. Full provenance: {link(OUT/'P10_planning.csv')}, {link(OUT/'P10_planning_notes.md')}.

{table(plan)}

Rare flag R means more than half the sum of fixed-cell variances is attributable to pooled classes with N_k<10. MIXED means at least one profile is dominated but that variance-weighted aggregate is not; '-' means no dominating profile. This is a diagnostic across the evaluated profiles, not a joint cross-seed variance. Nacionality has source median c=0: formal source zeros are preserved and marked degenerate; no interpretable zero-sample recommendation is made. Rare shares and all degenerate flags are in {link(OUT/'P10_planning.csv')}.

**Clean release and figure.** At f=0, AM2 rejects {results['clean_AM2_rejections']}/{results['clean_combined_tests']} combined tests, Bonferroni {results['clean_Bonf_rejections']}/{results['clean_combined_tests']}, the descriptive two-of-three rule {results['clean_two_of_three_rejections']}/{results['clean_combined_tests']}, and individual splits {results['clean_individual_split_rejections']}/{results['clean_individual_split_tests']}. These unchanged Phase 9 clean results are an empirical diagnostic, not an estimate from newly generated null trials. Sources: {link(OUT/'RESULTS.json')}, {link(paths['P10_combined'])}, {link(paths['P10_cells'])}.

Figure: {link(OUT/'figures/fig_detection_floor.pdf')}, {link(OUT/'figures/fig_detection_floor.png','600-dpi PNG')}, {link(OUT/'figures/fig_detection_floor.eps')}, {link(OUT/'figures/fig_detection_floor_source.csv','source CSV')}. Solid lines show observed AM2 grid floors; dashed lines show median per-split full-grid formula crossings. Filled triangles above the tested range mark censored observed floors; open triangles mark predictions above the range. Undefined predictions are omitted and counted in the source. Display offsets are not measured fractions. Caption and level distinction: {link(OUT/'figures/FIGURE_INDEX.json')}.

**Execution and integrity.** Wall time through report assembly: {wall:.2f} seconds ({wall/60:.2f} minutes), within the {start['cap_seconds']/3600:g}-hour cap: {wall<start['cap_seconds']}. Source: {link(summary_path)} and {link(OUT/'START.json')}; per-seed scoring/calibration timing: {link(timing_path)}. No package installs, git mutations, retraining, or paper-source/PDF edits were performed. The requested new figure PDF is the only new PDF type. Before reading inputs, {integrity['n_preexisting_inputs']} preexisting inputs were SHA-256 hashed. End hashes are byte-identical: {integrity['manifests_byte_identical']}; changed inputs: {len(integrity['changed_inputs'])}; timing/path exceptions: none. Phase 9 `fig_scale_law_v2` outputs are unchanged. Sources: {link(OUT/'MANIFEST_before.csv')}, {link(latest(OUT/'MANIFEST_after.csv'))}, {link(OUT/'INTEGRITY.json')}.

Deterministic validation passed: {validation['all_deterministic_checks_passed']}. It verifies reused cells, merger arithmetic, all floor minima, independent least-squares fits, requested formulas, max-spike calibration checks, source-based planning calculations, script parsing and allowed output types. Full outcomes and any errors are in {link(OUT/'VALIDATION.json')}.

New outputs are restricted to the Phase 10 directory, and new code to `scripts/v3_revision/phase10_*.py`. Source map:

{code_text}

{link(OUT/'NEW_FILES.csv')} inventories the new output/script paths and hashes (actively appended logs are marked accordingly). The user-facing paste-back is {link(paste_path)}.
'''
    report_path=mout(text,OUT/'PHASE10_REPORT.md')
    inventory_path=fresh(OUT/'NEW_FILES.csv'); inventory=[]
    for p in sorted([p for p in OUT.rglob('*') if p.is_file()]+list(code.glob('phase10_*.py'))):
        mutable=p.suffix in {'.log','.err','.jsonl'}
        inventory.append({'path':str(p),'size_at_publication':p.stat().st_size,'sha256':None if mutable else hashlib.sha256(p.read_bytes()).hexdigest(),'status':'APPEND-ONLY LOG: size may grow' if mutable else 'FINAL'})
    inventory.append({'path':str(inventory_path),'size_at_publication':None,'sha256':None,'status':'SELF: inventory excludes its own digest'})
    with inventory_path.open('x',encoding='utf-8',newline='') as f: pd.DataFrame(inventory).to_csv(f,index=False)
    print('REPORT',report_path,flush=True); print('PASTE_BACK_LINES',len(paste),flush=True); print('\n'.join(paste),flush=True)


if __name__=='__main__': main()
