# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_prepare_report.py --project-root D:\myproject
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
from phase7_common import ROOT,OUT

def main():
    source=(ROOT/'scripts/v3_revision/phase7_report.py').read_text(encoding='utf-8')
    lines=source.splitlines(); i=next(i for i,line in enumerate(lines) if line.startswith('    main_sentence='))
    lines[i:i+1]=[
        '    quantified=[]',
        '    for r in verdicts:',
        '        gen=r["configuration"].split("/")[2]',
        '        if r["verdict"]=="NOT COMPUTED": quantified.append(gen+" replication was not computed")',
        '        else:',
        '            action="replicated" if r["verdict"]=="REPLICATES" else "did not replicate"',
        '            quantified.append(f"the {gen} Nacionality result {action} (advantage {r[\'new_advantage\']:.6f}, p={r[\'new_p\']:.7f})")',
        '    main_sentence="On newly drawn membership partitions, "+" and ".join(quantified)+"."'
    ]
    source='\n'.join(lines)+'\n'
    source=source.replace('member records fall in classes with fewer than the specified rare-class threshold.','member records fall in classes with fewer than 5 members.')
    source=source.replace("integ=integrity()", "validation=readj(OUT/'VALIDATION.json')\n    if not validation['all_passed']: raise RuntimeError('Final validation did not pass')\n    integ=integrity()")
    source=source.replace('No existing input, cached release, package, manuscript-format file or git state was modified.','No existing input, cached release, package, manuscript-format file or git state was modified. Independent direct-statistic, saved-CSV scoring and privacy-ledger checks passed; source: `D:\\myproject\\outputs_v3\\phase7\\VALIDATION.json`.')
    with (ROOT/'scripts/v3_revision/phase7_report_v2.py').open('x',encoding='utf-8') as f: f.write(source)

if __name__=='__main__': main()
