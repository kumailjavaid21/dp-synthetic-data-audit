# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_integrity.py --project-root D:\myproject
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
from phase10_manifest import sha


def main():
    with (OUT/'MANIFEST_before.csv').open(encoding='utf-8',newline='') as f: before=list(csv.DictReader(f))
    after=fresh(OUT/'MANIFEST_after.csv'); changes=[]
    with after.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','size','sha256']); writer.writeheader()
        for i,r in enumerate(before):
            p=Path(r['path']); new={'path':r['path'],'size':str(p.stat().st_size),'sha256':sha(p)}; writer.writerow(new)
            if new!=r: changes.append(r['path'])
            if i%1000==0: print('REHASHED',i,flush=True)
    identical=(OUT/'MANIFEST_before.csv').read_bytes()==after.read_bytes(); protected=[r['path'] for r in before if 'fig_scale_law_v2.' in r['path']]; info={'n_preexisting_inputs':len(before),'before':str(OUT/'MANIFEST_before.csv'),'after':str(after),'manifests_byte_identical':identical,'changed_inputs':changes,'pre_read_timing_exceptions':[],'output_path_exceptions':[],'phase9_fig_scale_law_v2_protected':protected,'phase9_fig_scale_law_v2_unchanged':all(p not in changes for p in protected)}; jout(info,OUT/'INTEGRITY.json'); print(info,flush=True); assert identical and not changes
if __name__=='__main__': main()
