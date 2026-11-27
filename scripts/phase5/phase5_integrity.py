# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_integrity.py --project-root D:\myproject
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
from pathlib import Path
from phase5_manifest import OUT,fresh,sha
from phase5_common import jsonout

def main():
    paths={}
    for name in ['MANIFEST_before.csv','MANIFEST_supplement_before.csv','MANIFEST_nested_before.csv']:
        with (OUT/name).open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row['path'] in paths and row['sha256']!=paths[row['path']]['sha256']: raise RuntimeError('Conflicting pre-read hashes')
                paths[row['path']]={'path':row['path'],'size':str(row['size']),'sha256':row['sha256'].lower()}
    before=fresh(OUT/'MANIFEST_before.csv'); after=fresh(OUT/'MANIFEST_after.csv'); differences=[]
    with before.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader(); w.writerows(paths[k] for k in sorted(paths))
    with after.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for i,key in enumerate(sorted(paths)):
            p=Path(key); row={'path':key,'size':str(p.stat().st_size) if p.exists() else 'MISSING','sha256':sha(p) if p.exists() else 'MISSING'}; w.writerow(row)
            if row!=paths[key]: differences.append({'before':paths[key],'after':row})
            if i%1000==0: f.flush(); print('Integrity',i,flush=True)
    result={'before':str(before),'after':str(after),'n_inputs':len(paths),'identical':not differences,'byte_identical':before.read_bytes()==after.read_bytes(),'differences':differences,'note':'Original MANIFEST_before.csv retained. MANIFEST_before_v2.csv merges the original baseline with supplemental hashes recorded before their files were read.'}
    jsonout(result,OUT/'INTEGRITY.json'); print(result,flush=True)

if __name__=='__main__': main()
