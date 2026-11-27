# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_manifest.py --project-root D:\myproject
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
import hashlib
from pathlib import Path
ROOT=Path(_bdma_paths.path(r'D:\myproject')); OUT=ROOT/'outputs_v3/phase7'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def fresh(p):
    p=Path(p)
    if not p.exists(): return p
    i=2
    while p.with_name(f'{p.stem}_v{i}{p.suffix}').exists(): i+=1
    return p.with_name(f'{p.stem}_v{i}{p.suffix}')

def main():
    roots=[ROOT/'dp_tabaudit',ROOT/'configs',ROOT/'data/processed',ROOT/'third_party/private-pgm',ROOT/'outputs_v3/phase5/T2_attr_panel',ROOT/'outputs_v3/phase5/T3_multiplicity']
    paths=set()
    exts={'.py','.csv','.json','.yaml','.yml','.toml','.npz','.npy','.md','.txt'}
    for base in roots:
        paths.update(p for p in base.rglob('*') if p.is_file() and p.suffix.lower() in exts and '__pycache__' not in p.parts)
    for base in [ROOT/'scripts',ROOT/'scripts/v3_revision',ROOT/'scripts/v3_revision/from_phase4_session']:
        paths.update(p for p in base.glob('*.py') if p.is_file() and not p.name.startswith('phase7_'))
    paths.update(p for p in (ROOT/'outputs_v2/grid/uci_dropout').rglob('*') if p.is_file() and p.suffix.lower() in {'.csv','.json','.yaml','.yml'})
    paths.update(p for p in (ROOT/'outputs_v2').glob('*') if p.is_file() and p.suffix.lower() in {'.csv','.json','.md','.txt'})
    paths.update(p for p in (ROOT/'outputs_v2/grid').glob('*') if p.is_file() and p.suffix.lower() in {'.csv','.json','.md','.txt'})
    paths.add(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv')
    paths.add(Path(_bdma_paths.path(r'C:\Users\Kumail\.codex\attachments\3dce3549-b28e-4016-8608-70ef43f64835\Pasted text.txt')))
    for p in [Path(_bdma_paths.path(r'D:\AGENTS.md')),ROOT/'AGENTS.md',ROOT/'scripts/AGENTS.md',ROOT/'scripts/v3_revision/AGENTS.md',ROOT/'outputs_v3/AGENTS.md']:
        if p.exists(): paths.add(p)
    dest=fresh(OUT/'MANIFEST_before.csv')
    with dest.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for i,p in enumerate(sorted(paths)):
            w.writerow({'path':str(p),'size':p.stat().st_size,'sha256':sha(p)})
            if i%1000==0: f.flush(); print('HASHED',i,flush=True)
    print('DONE',len(paths),dest,flush=True)

if __name__=='__main__': main()
