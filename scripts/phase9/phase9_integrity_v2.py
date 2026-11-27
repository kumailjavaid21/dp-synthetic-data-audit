# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_integrity_v2.py --project-root D:\myproject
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
from phase9_common import *
from phase9_manifest import sha


def main():
    scope=readj(OUT/'MANIFEST_SCOPE.json'); details=[]
    # Rehash the initial enumeration too: it contains two run-created outputs.
    # This makes its discrepancy explicit rather than hiding it by renaming.
    with (OUT/'MANIFEST_before.csv').open(encoding='utf-8',newline='') as f: original=list(csv.DictReader(f))
    after=[]
    for i,r in enumerate(original):
        p=Path(r['path']); row={'path':r['path'],'size':str(p.stat().st_size),'sha256':sha(p)}; after.append(row)
        if row!=r: details.append({'path':r['path'],'is_phase9_created_log':r['path'].lower() in set(scope['new_output_path_exceptions']),'before_size':r['size'],'after_size':row['size'],'before_sha256':r['sha256'],'after_sha256':row['sha256']})
        if i%1000==0: print('REHASHED',i,flush=True)
    def write(rows,path):
        with path.open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader(); w.writerows(rows)
    rawafter=fresh(OUT/'MANIFEST_after_raw.csv'); write(after,rawafter)
    excluded=set(scope['new_output_path_exceptions']); filtered=[r for r in after if r['path'].lower() not in excluded]; correctedafter=fresh(OUT/'MANIFEST_after_inputs.csv'); write(filtered,correctedafter)
    identical=(OUT/'MANIFEST_before_v2.csv').read_bytes()==correctedafter.read_bytes(); existing_changes=[r for r in details if not r['is_phase9_created_log']]
    result={'n_preexisting_inputs':len(filtered),'authoritative_before':str(OUT/'MANIFEST_before_v2.csv'),'authoritative_after':str(correctedafter),'authoritative_manifests_byte_identical':identical,'preexisting_input_changes':existing_changes,'pre_read_timing_exceptions':[],'pre_read_timing_exception_count':0,'initial_unfiltered_before_after_identical':(OUT/'MANIFEST_before.csv').read_bytes()==rawafter.read_bytes(),'initial_unfiltered_differences':details,'initial_manifest_scope_error':'Enumeration included two newly created manifest logs; input-only baseline v2 preserves all original pre-read digests and excludes only those outputs.','write_path_exceptions':scope['new_output_path_exceptions']}; jout(result,OUT/'INTEGRITY.json'); print(result,flush=True); assert identical and not existing_changes
if __name__=='__main__': main()
