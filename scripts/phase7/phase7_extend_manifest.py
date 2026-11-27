# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_extend_manifest.py --project-root D:\myproject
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
import fnmatch
import json
from pathlib import Path
from phase7_manifest import ROOT,OUT,sha

def main():
    with (OUT/'MANIFEST_before.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    keys={r['path'].lower() for r in rows}; added=[]; discovery=[]
    for p in (ROOT/'scripts').rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts: continue
        candidate=any(fnmatch.fnmatchcase(p.name,pat) for pat in ['*D*','*dropout*','*dataset*'])
        if not (p.suffix=='.py' or candidate) or p.name.startswith('phase7_'): continue
        if str(p).lower() not in keys:
            row={'path':str(p),'size':p.stat().st_size,'sha256':sha(p)}; added.append(row)
            if candidate: discovery.append(str(p))
    with (OUT/'MANIFEST_supplement_before.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader(); w.writerows(added)
    with (OUT/'MANIFEST_before_v2.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader(); w.writerows(rows+added)
    with (OUT/'HASH_COVERAGE_NOTE.json').open('x',encoding='utf-8') as f:
        json.dump({'original_baseline_inputs':len(rows),'additional_inputs':len(added),'discovery_search_candidates_outside_original_baseline':discovery,'timing_exception':'A recursive rg discovery search ran before these nested candidate files were added to the manifest. Supplemental hashes precede further analytical reads, but do not retroactively satisfy pre-read hashing for that discovery search. Final before/after equality verifies unchanged contents, not perfect pre-read timing coverage.'},f,indent=2)
    print('Extended baseline',len(rows)+len(added),'added',len(added),'discovery timing candidates',len(discovery))

if __name__=='__main__': main()
