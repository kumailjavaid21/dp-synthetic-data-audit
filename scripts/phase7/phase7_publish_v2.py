# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_publish_v2.py --project-root D:\myproject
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
import json
from phase7_common import *

def main():
    A=OUT/'A_characterize'; D=OUT/'C_replicate'; cp_path=latest(D/'C_replication_tests.csv'); cp=pd.read_csv(cp_path); b=pd.read_csv(OUT/'B_reproduce/B_pvalues.csv'); root_old=latest(OUT/'PHASE7_REPORT.md'); body=root_old.read_text(encoding='utf-8').split('## Every new file')[0]
    old_a=latest(A/'A_summary.md'); concentration=pd.read_csv(A/'A_concentration.csv'); atext=old_a.read_text(encoding='utf-8')+'\n## Concentration across budgets and seeds\n\n'+table(concentration)+'\n\nSource: `'+str(A/'A_concentration.csv')+'`. Both raw configuration means remain positive after leaving out any one budget or any one seed. Thus neither is entirely driven by a single budget/seed, although the table quantifies substantial concentration. This statement concerns the raw mean; classwise excess above the null is reported separately.\n'; new_a=mout(atext,A/'A_summary.md'); body=body.replace(str(old_a),str(new_a))
    old_c=latest(D/'C_summary.md'); ctext=old_c.read_text(encoding='utf-8'); diag_path=D/'C_semantic_diagnostic.csv'; diag=pd.read_csv(diag_path) if diag_path.exists() else pd.DataFrame()
    if len(diag): ctext+='\n## Additional semantic-alignment diagnostic\n\n'+table(diag)+'\n\nSource: `'+str(diag_path)+'`. This encoding diagnostic was planned before the AIM fresh-cohort p-values were evaluated. It decodes independently ranked memorization labels to their actual Nacionality values without refitting a generator or replacing the primary. If the full AIM cohort was blocked by the runtime cap, this is a descriptive partial-cohort check.\n'
    ctext+='\nGeneration completion and unavailable-cell reasons are in `'+str(D/'C_completion_check.csv')+'` and `'+str(latest(D/'C_failures.csv'))+'`. Isolated failed releases remain NOT COMPUTED; they are not silently replaced by a different seed.\n'; new_c=mout(ctext,D/'C_summary.md'); body=body.replace(str(old_c),str(new_c))
    primary=[]; supplement=[]; mainparts=[]
    for inst,gen,label in [('attribute','mst','MST attribute-only'),('memorization','dp_aim','published coded-label AIM memorization')]:
        r=cp[(cp.instrument==inst)&(cp.generator==gen)&(cp.target=='Nacionality')].iloc[0]
        if r.status=='COMPUTED':
            v=r.verdict; verb='replicated' if v=='REPLICATES' else 'did not replicate' if v=='DOES NOT REPLICATE' else 'was not classified as a same-sign replication'; failed=int(r.get('n_generation_failures',0)); n=int(r.n_cells)
            supplement.append(f'The {label} Nacionality finding {verb} under fresh membership partitions (advantage {r.T_obs:.6f}, seed-cluster 95% CI [{r.new_ci95_low:.6f}, {r.new_ci95_high:.6f}], p={r.p_hat:.7f}; {n} evaluated release cells and {failed} unavailable generation cells).')
            mainparts.append(f'the {label} finding {verb} (advantage {r.T_obs:.6f}, p={r.p_hat:.7f})')
            primary.append(f'{gen}/Nacionality: {v}; adv={r.T_obs:.6f}; p={r.p_hat:.7f}; CI=[{r.new_ci95_low:.6f},{r.new_ci95_high:.6f}]; evaluated={n}; generator-failure cells={failed}.')
        else:
            reason=str(r.get('reason','See failure logs')); supplement.append(f'The {label} Nacionality replication was NOT COMPUTED because repeated non-finite marginal/probability failures prevented completion of the fixed cohort; available partial-cohort estimates are reported separately.'); mainparts.append(f'the {label} replication remained uncomputed because of generator numerical failures'); primary.append(f'{gen}/Nacionality: NOT COMPUTED; {reason}')
    key=json.loads((OUT/'KEY_FINDINGS.json').read_text()); old=b[b.instrument=='attribute'].iloc[0]
    supplement.append(f'Nacionality codes 6 and 41 accounted for {key["attribute_codes6_41_share_of_centered_excess"]:.2%} of the original attribute-only excess over its conditional null, and the higher-draw reproduction remained family-Holm significant (p={old.p_hat:.7f}, adjusted p={old.Holm_adjusted_family:.7f}).')
    negative=cp[(cp.instrument=='attribute')&(cp.generator=='mst')&(cp.target!='Nacionality')].iloc[0]
    fourth=f'The prespecified {negative.target} comparison check yielded p={negative.p_hat:.7f}' if negative.status=='COMPUTED' else 'The prespecified comparison check was NOT COMPUTED'
    if len(diag): fourth+=f'; the separately labeled partial-cohort AIM semantic-alignment sensitivity yielded p={diag.p_hat.iloc[0]:.7f}'
    supplement.append(fourth+'.'); main='Under fresh membership partitions, '+' and '.join(mainparts)+'.'
    proposed='# Proposed supplement text\n\n'+' '.join(supplement)+'\n\n# Proposed main-text sentence\n\n'+main+'\n\nNumeric sources: `'+str(cp_path)+'`, `'+str(OUT/'B_reproduce/B_pvalues.csv')+'`, `'+str(OUT/'KEY_FINDINGS.json')+'`'+(', `'+str(diag_path)+'`' if len(diag) else '')+'.\n'; proposed_path=mout(proposed,OUT/'PROPOSED_PAPER_TEXT.md')
    first=body.index('## Proposed supplement text'); last=body.index('## Integrity',first); body=body[:first]+'## Proposed supplement text\n\n'+' '.join(supplement)+'\n\n## Proposed main-text sentence\n\n'+main+'\n\nNumeric sources and paste-ready text: `'+str(proposed_path)+'`.\n\n'+body[last:]
    mst=cp[(cp.instrument=='attribute')&(cp.generator=='mst')&(cp.target=='Nacionality')].iloc[0]
    if mst.status=='COMPUTED' and mst.new_ci95_low<=mst.original_mean<=mst.new_ci95_high:
        body+='\nInterpretation: the fresh MST cluster interval still contains the original observed effect. Failure to replicate in this design does not prove zero leakage or prove that the original finding was chance. Source: `'+str(cp_path)+'`.\n'
    if len(diag): body+='\nAIM semantic-alignment diagnostic:\n\n'+table(diag)+'\n\nSource: `'+str(diag_path)+'`; this sensitivity does not replace the primary coded-label verdict.\n'
    report_path=fresh(OUT/'PHASE7_REPORT.md'); list_path=fresh(OUT/'NEW_FILES.csv'); paste_path=fresh(OUT/'PASTE_BACK.txt'); files=sorted(set([str(p) for p in OUT.rglob('*') if p.is_file()]+[str(p) for p in (ROOT/'scripts/v3_revision').glob('phase7_*.py')]+[str(report_path),str(list_path),str(paste_path)])); cout(pd.DataFrame({'path':files}),list_path); body+='\n## Every new file\n\nComplete machine-readable list: `'+str(list_path)+'`.\n\n'+'\n'.join('- `'+p+'`' for p in files)+'\n'; mout(body,report_path)
    integ=json.loads((OUT/'INTEGRITY.json').read_text()); lines=['PHASE7 — NACIONALITY FOLLOW-UP',f'Primary results: {cp_path}',f'Reproduction: {OUT/"B_reproduce/B_pvalues.csv"}']+primary
    for r in b.itertuples(): lines.append(f'Original {r.instrument}: effect={r.T_obs:.6f}, B={int(r.B)}, p={r.p_hat:.7f}, MC SE={r.MC_SE:.7f}'+(f', updated Holm={r.Holm_adjusted_family:.7f}.' if pd.notna(r.Holm_adjusted_family) else '.'))
    lines+=['Characterization: '+str(A/'A_summary.md')+' (latest numbered version).','SUPPLEMENT:']+supplement+['MAIN TEXT:',main,f'Integrity: {integ["n_inputs"]} inputs; byte-identical={integ["byte_identical"]}; changed={len(integ["differences"])}.','A discovery-search pre-read hashing timing exception is disclosed in HASH_COVERAGE_NOTE.json.',str(report_path)]
    if len(lines)>35: raise RuntimeError('Paste block too long')
    mout('\n'.join(lines)+'\n',paste_path); print('\n'.join(lines),flush=True)

if __name__=='__main__': main()
