# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_publish_local_report.py --project-root D:\myproject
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
import pandas as pd
from phase5_common import OUT,csvout,mdout,snapshot_new_files
from phase5_manifest import fresh
from phase5_report import latest

def main():
    previous=latest(OUT/'PHASE5_REPORT.md'); report=previous.read_text(encoding='utf-8').split('## Every new file')[0]
    for sub,name in [('T1_denominators','T1_summary.md'),('T2_attr_panel','T2_summary.md'),('T3_multiplicity','T3_summary.md'),('T4_unsafe_v2','T4_summary.md')]:
        report=report.replace(str(OUT/sub/name),str(latest(OUT/sub/name)))
    report+='Final T4 quarantine policy and eligible release denominators: `'+str(OUT/'T4_unsafe_v2/T4_final_methods.json')+'`, `'+str(OUT/'T4_unsafe_v2/T4_target_quarantine.csv')+'`, `'+str(latest(OUT/'T4_unsafe_v2/T4_exceedance_counts.csv'))+'`. Quarantined attribute instruments are NOT COMPUTED, not tested zeros.\n\n'
    report+='Final validation: `'+str(OUT/'FINAL_CHECKS.json')+'`.\n\n'
    report_dest=fresh(OUT/'PHASE5_REPORT.md'); list_dest=fresh(OUT/'NEW_FILES.csv'); paste_dest=fresh(OUT/'PASTE_BACK.txt')
    paste=latest(OUT/'PASTE_BACK.txt').read_text(encoding='utf-8').replace(str(previous),str(report_dest))
    paste=paste.replace('CLAIMS CHECK (full paths and sources in PHASE5_REPORT.md)','CLAIMS CHECK (sources in '+str(report_dest)+')')
    files=sorted(set(snapshot_new_files()+[str(report_dest),str(list_dest),str(paste_dest)]))
    csvout(pd.DataFrame({'path':files}),list_dest)
    report+='## Every new file\n\nFull machine-readable list: `'+str(list_dest)+'`.\n\n'+'\n'.join('- `'+p+'`' for p in files)+'\n'
    mdout(report,report_dest); mdout(paste,paste_dest)
    print('AUTHORITATIVE REPORT',report_dest); print('FILE LIST',list_dest); print('PASTE BACK',paste_dest)

if __name__=='__main__': main()
