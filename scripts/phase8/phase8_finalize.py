# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_finalize.py --project-root D:\myproject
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


def main():
    # Preserve literal Python union syntax in quoted Markdown table cells.
    old_s1=OUT/'S1_split_audit/S1_summary.md'
    s1=checked(old_s1).read_text(encoding='utf-8').replace('n_match: int / None','n_match: int \\| None')
    new_s1=mout(s1,old_s1)
    old_s2=OUT/'S2_config/S2_summary.md'
    s2=checked(old_s2).read_text(encoding='utf-8')
    evidence='The inherited coding limitation is documented directly in `D:\\myproject\\outputs_v3\\phase7\\A_characterize\\A_encoding_dictionaries.csv`, `A_encoding_aliases.csv` in that folder, and `D:\\myproject\\outputs_v3\\phase7\\PHASE7_REPORT.md` (Characterization).'
    new_s2=mout(s2+'\n'+evidence+'\n',old_s2)
    report=checked(OUT/'PHASE8_REPORT.md').read_text(encoding='utf-8').split('## Every new file (')[0]
    report=report.replace('n_match: int / None','n_match: int \\| None')
    report=report.replace(s2,s2+'\n'+evidence+'\n')
    report=report.replace('`S1_split_audit/S1_summary.md`','`S1_split_audit/'+new_s1.name+'`')
    report=report.replace(str(old_s2),str(new_s2))
    # The original reports remain available; these final versions are authoritative.
    reportpath=fresh(OUT/'PHASE8_REPORT.md'); indexpath=fresh(OUT/'NEW_FILES.csv')
    report=report.replace(str(OUT/'NEW_FILES.csv'),str(indexpath))
    paths={p.resolve() for p in OUT.rglob('*') if p.is_file()}
    paths.update(p.resolve() for p in (ROOT/'scripts/v3_revision').glob('phase8_*.py'))
    paths.update([reportpath.resolve(),indexpath.resolve()]); paths=sorted(paths,key=lambda p:str(p).lower())
    with indexpath.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','kind']); w.writeheader()
        for p in paths: w.writerow({'path':str(p),'kind':'script' if p.suffix=='.py' else 'output'})
    with reportpath.open('x',encoding='utf-8') as f:
        f.write(report+f'## Every new file ({len(paths)})\n\n'+'\n'.join('- `'+str(p)+'`' for p in paths)+'\n')
    actual={p.resolve() for p in OUT.rglob('*') if p.is_file()}
    actual.update(p.resolve() for p in (ROOT/'scripts/v3_revision').glob('phase8_*.py'))
    assert actual==set(paths)
    assert (OUT/'MANIFEST_before.csv').read_bytes()==(OUT/'MANIFEST_after.csv').read_bytes()
    print('FINAL_REPORT',reportpath,'S1_SUMMARY',new_s1,'S2_SUMMARY',new_s2,'NEW_FILES',len(paths),'INVENTORY_EXACT',True,'MANIFEST_BYTE_EQUAL',True,flush=True)


if __name__=='__main__': main()
