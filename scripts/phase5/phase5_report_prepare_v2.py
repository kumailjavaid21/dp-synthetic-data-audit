# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_report_prepare_v2.py --project-root D:\myproject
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
from pathlib import Path

def main():
    root=Path(_bdma_paths.path(r'D:\myproject\scripts\v3_revision')); p=root/'phase5_report.py'; text=p.read_text(encoding='utf-8')
    text=text.replace('from phase5_defs import COPIES','from phase5_defs import COPIES\nfrom phase5_manifest import fresh')
    text=text.replace('def main():\n    t1=',"def main():\n    report_dest=fresh(OUT/'PHASE5_REPORT.md'); files_dest=fresh(OUT/'NEW_FILES.csv'); paste_dest=fresh(OUT/'PASTE_BACK.txt')\n    t1=")
    text=text.replace("readj(OUT/'INTEGRITY.json')","readj(latest(OUT/'INTEGRITY.json'))")
    text=text.replace("source(OUT/'INTEGRITY.json')","source(latest(OUT/'INTEGRITY.json'))")
    text=text.replace("gpath=OUT/'T4_unsafe_v2/T4_groups.csv'","gpath=latest(OUT/'T4_unsafe_v2/T4_groups.csv')")
    text=text.replace("pd.read_csv(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv')","pd.read_csv(latest(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv'))")
    text=text.replace("source(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv')","source(latest(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv'))")
    text=text.replace("f'{r.mem_adv:.6f} / {r.mem_tau05:.6f}'","(f'{r.mem_adv:.6f} / {r.mem_tau05:.6f}' if pd.notna(r.mem_tau05) else 'NOT COMPUTED (quarantined)')")
    text=text.replace("f'{r.attr_adv:.6f} / {r.attr_tau05:.6f}'","(f'{r.attr_adv:.6f} / {r.attr_tau05:.6f}' if pd.notna(r.attr_tau05) else 'NOT COMPUTED (quarantined)')")
    old='Heart attribute-only is uninformative for these M1 releases under inherited string/category handling and constant prediction, while memorization detects the augmentation.'
    new='Heart attribute-only is quarantined for these M1 releases under inherited string/category handling and constant prediction; no statistic or threshold is reported for those unevaluable instruments, while memorization detects the augmentation. Final target-level quarantine decisions are in T4_target_quarantine.csv and the final method is recorded in T4_final_methods.json. The authoritative postprocessor is t4_evaluate_v2.py; it reuses identical cached null draws after removing quarantined target cells.'
    text=text.replace(old,new)
    text=text.replace("str(OUT/'PHASE5_REPORT.md'),str(OUT/'NEW_FILES.csv'),str(OUT/'PASTE_BACK.txt')","str(report_dest),str(files_dest),str(paste_dest)")
    text=text.replace("pd.DataFrame({'path':files}),OUT/'NEW_FILES.csv'","pd.DataFrame({'path':files}),files_dest")
    text=text.replace("mdout(report,OUT/'PHASE5_REPORT.md')","mdout(report,report_dest)")
    text=text.replace("mdout('\\n'.join(lines)+'\\n',OUT/'PASTE_BACK.txt')","mdout('\\n'.join(lines)+'\\n',paste_dest)")
    text=text.replace("str(OUT/'PHASE5_REPORT.md')]","str(report_dest)]")
    text=text.replace("f'{r.cohort} {r.instrument} {r.exceed05}/{r.n}'","f'{r.cohort} {r.instrument} {r.exceed05}/{r.n_evaluated} evaluated ({r.n} planned)' ")
    text=text.replace('The complete list is also saved as NEW_FILES.csv.','The complete list is also saved in the latest numbered NEW_FILES CSV.')
    dest=root/'phase5_report_v2.py'
    with dest.open('x',encoding='utf-8') as f: f.write(text)

if __name__=='__main__': main()
