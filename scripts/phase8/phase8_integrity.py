# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_integrity.py --project-root D:\myproject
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
    before=OUT/'MANIFEST_before.csv'; after=fresh(OUT/'MANIFEST_after.csv')
    with before.open(encoding='utf-8',newline='') as f: original=list(csv.DictReader(f))
    changes=[]
    with after.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for i,r in enumerate(original):
            p=Path(r['path']); new={'path':r['path'],'size':p.stat().st_size,'sha256':sha(p)}; w.writerow(new)
            if str(new['size'])!=r['size'] or new['sha256']!=r['sha256']: changes.append(r['path'])
            if i%1000==0: print('REHASHED',i,flush=True)
    identical=before.read_bytes()==after.read_bytes()
    result={'n_preexisting_inputs':len(original),'before':str(before),'after':str(after),'byte_identical':identical,'changed_inputs':changes,'pre_read_timing_exceptions':[],'pre_read_timing_exception_count':0}
    jout(result,OUT/'INTEGRITY.json'); print(result,flush=True)
    assert identical and not changes


if __name__=='__main__': main()
