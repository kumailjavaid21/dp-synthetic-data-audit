# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_manifest.py --project-root D:\myproject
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
import csv,hashlib,time,json
from pathlib import Path
ROOT=Path(_bdma_paths.path(r'D:\myproject')); OUT=ROOT/'outputs_v3/phase10'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def main():
    paths=set()
    for base in ['dp_tabaudit','scripts','third_party','src','eval']:
        paths.update(p for p in (ROOT/base).rglob('*.py') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('phase10_'))
    for base in ['outputs_v3/phase9','data/processed','configs']:
        paths.update(p for p in (ROOT/base).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths.add(ROOT/'data_large/acs2018_ca_processed.csv')
    for p in [Path(_bdma_paths.path(r'D:\AGENTS.md')),ROOT/'AGENTS.md',ROOT/'scripts/AGENTS.md',ROOT/'scripts/v3_revision/AGENTS.md',ROOT/'outputs_v3/AGENTS.md']:
        if p.exists(): paths.add(p)
    # The output directory, including these launcher logs, is never an input.
    assert all(OUT not in p.parents for p in paths)
    with (OUT/'MANIFEST_before.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','size','sha256']); writer.writeheader()
        for i,p in enumerate(sorted(paths)):
            writer.writerow({'path':str(p),'size':p.stat().st_size,'sha256':sha(p)})
            if i%1000==0: f.flush(); print('HASHED',i,flush=True)
    with (OUT/'START.json').open('x',encoding='utf-8') as f: json.dump({'start_unix':OUT.stat().st_ctime,'cap_seconds':14400,'scoring_deadline_unix':OUT.stat().st_ctime+14400-180,'master_seed':20261128,'n_preexisting_inputs':len(paths)},f,indent=2)
    print('COMPLETE',len(paths),flush=True)
if __name__=='__main__': main()
