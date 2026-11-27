# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_finalize_revision.py --project-root D:\myproject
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
    report=(folder/'phase10_report.py').read_text(encoding='utf-8')
    report=report.replace("planning[['dataset','target','n_actual_per_side','MDA_at_actual_n','n_for_0p01_source','n_for_0p005_source','n_for_0p0025_source','rare_flag']].copy()", "planning[['dataset','target','n_actual_per_side','MDA_at_actual_n','n_for_0p01_source','n_for_0p005_source','n_for_0p0025_source','rare_flag']].copy().astype(object)")
    report=report.replace("mutable=p.suffix in {'.log','.err'}", "mutable=p.suffix in {'.log','.err','.jsonl'}")
    report=report.replace("('phase10_report.py','report, paste-back, timing summary and new-file inventory')", "('phase10_report_v2.py','executed report, paste-back, timing summary and new-file inventory')")
    report=report.replace("('phase10_finish.py','bounded wait and sequential finalization')", "('phase10_finish_v2.py','executed bounded wait and sequential finalization')")
    report=report.replace('No existing file was replaced.', 'The report/controller preparation sources are retained as phase10_report.py and phase10_finish.py; phase10_finalize_revision.py creates their executed revisions. No existing file was replaced.')
    ast.parse(report)
    with (folder/'phase10_report_v2.py').open('x',encoding='utf-8') as f: f.write(report)
    controller=(folder/'phase10_finish.py').read_text(encoding='utf-8').replace("'phase10_report.py'", "'phase10_report_v2.py'")
    ast.parse(controller)
    with (folder/'phase10_finish_v2.py').open('x',encoding='utf-8') as f: f.write(controller)
    print('EXECUTED_REVISIONS_CREATED',flush=True)


if __name__=='__main__': main()
