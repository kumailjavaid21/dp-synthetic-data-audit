# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_utf8_finalization.py --project-root D:\myproject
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
import ast


def main():
    folder=ROOT/'scripts/v3_revision'
    report=(folder/'phase10_report_v2.py').read_text(encoding='utf-8')
    report=report.replace("('phase10_report_v2.py','executed report", "('phase10_report_v3.py','executed report")
    report=report.replace("('phase10_finish_v2.py','executed bounded", "('phase10_finish_v3.py','executed bounded")
    report=report.replace("    code=(ROOT/'scripts/v3_revision')", """    slope_sentences=[]
    for (inst,target),g in slopes.groupby(['instrument','target']):
        slope_sentences.append(f'{inst}/{target}: across seed-specific size series, slope CV ranges from {number(g.b_CV.min())} to {number(g.b_CV.max())}; all sizes have positive slopes in {int(g.all_slopes_positive.sum())} of {len(g)} seeds. These are descriptive constancy diagnostics, not independent-size tests.')
    slope_verdict=' '.join(slope_sentences)
    heldout=[]
    for (inst,target),g in frozen.groupby(['instrument','target']):
        # Extension-floor outcomes exclude floors already visible on the original <=.02 grid.
        q=g[g.observed_split_floor>.02]; m=metric(q)
        heldout.append(dict(instrument=inst,target=target,n_uncensored_extension_floor_pairs=m['n'],correlation=m['r'],median_predicted_over_observed=m['ratio'],grid_bracket_match_fraction=m['bracket'],scope='Frozen original-grid coefficients; observed floor above original .02 maximum; censoring excluded'))
    heldout_path=cout(pd.DataFrame(heldout),OUT/'P10_frozen_extension_agreement.csv')
    code=(ROOT/'scripts/v3_revision')""")
    report=report.replace("{table(slopes)}\n\n+", "{table(slopes)}\n\n+") if False else report
    report=report.replace("{table(slopes)}\n\nThe requested", "{table(slopes)}\n\n{slope_verdict} Source: {link(paths['P10_slope_vs_n'])}.\n\nThe frozen forecast check restricted to uncensored floors above the original grid maximum is provided separately, so already-detected original-grid cases do not enter this extension-only summary. Source: {link(heldout_path)}.\n\n{table(pd.DataFrame(heldout))}\n\nThe requested")
    report=report.replace('phase10_finalize_revision.py creates their executed revisions.', 'phase10_finalize_revision.py creates preparation revisions; phase10_utf8_finalization.py creates the executed revisions and requests UTF-8 console I/O for Windows subprocesses.')
    ast.parse(report)
    with (folder/'phase10_report_v3.py').open('x',encoding='utf-8') as f: f.write(report)
    controller=(folder/'phase10_finish_v2.py').read_text(encoding='utf-8')
    controller=controller.replace("'phase10_report_v2.py'", "'phase10_report_v3.py'")
    controller=controller.replace("[sys.executable,'-I','-B',str(scriptdir/name)]", "[sys.executable,'-I','-B','-X','utf8',str(scriptdir/name)]")
    ast.parse(controller)
    with (folder/'phase10_finish_v3.py').open('x',encoding='utf-8') as f: f.write(controller)
    print('UTF8_FINALIZATION_READY',flush=True)


if __name__=='__main__': main()
