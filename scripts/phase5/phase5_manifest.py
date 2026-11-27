# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_manifest.py --project-root D:\myproject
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
import shutil

ROOT = Path(_bdma_paths.path(r'D:\myproject'))
OUT = ROOT/'outputs_v3/phase5'
SCRATCH = Path(_bdma_paths.path(r'C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad'))

def fresh(path):
    path = Path(path)
    if not path.exists(): return path
    i = 2
    while path.with_name(f'{path.stem}_v{i}{path.suffix}').exists(): i += 1
    return path.with_name(f'{path.stem}_v{i}{path.suffix}')

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()

def main():
    if '--after' in sys.argv:
        with open(OUT/'MANIFEST_before.csv', newline='', encoding='utf-8') as f: rows=list(csv.DictReader(f))
        dest = fresh(OUT/'MANIFEST_after.csv')
    else:
        roots = [ROOT/x for x in ['data','configs','frozen_splits','scripts','dp_tabaudit','src','eval','outputs_v2/grid']]
        roots += [ROOT/'outputs_v3'/f'phase{x}' for x in ['1','2','2b','2c','2d','3','3b','3c','4']]
        exts={'.py','.ps1','.sh','.csv','.json','.yaml','.yml','.toml','.npz','.npy','.txt','.md','.pkl','.pickle','.parquet'}
        paths=set()
        for root in roots:
            for p in root.rglob('*'):
                if p.is_file() and p.suffix.lower() in exts and 'v3_revision' not in p.parts and '__pycache__' not in p.parts: paths.add(p)
        paths.update(p for p in SCRATCH.iterdir() if p.is_file() and p.suffix.lower() in exts)
        paths.add(Path(_bdma_paths.path(r'C:\Users\Kumail\.codex\attachments\b0e8bde1-08a9-4221-bc55-8308ed717ae6\Pasted text.txt')))
        rows=[{'path':str(p)} for p in sorted(paths)]
        dest=fresh(OUT/'MANIFEST_before.csv')
    with dest.open('x', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for i,row in enumerate(rows):
            p=Path(row['path']); w.writerow({'path':str(p),'size':p.stat().st_size,'sha256':sha(p)})
            if i%500==0: f.flush(); print(i, str(p),flush=True)
    if '--after' not in sys.argv:
        copied=[]
        for p in SCRATCH.iterdir():
            if p.is_file() and p.suffix.lower() in {'.py','.ps1','.sh','.bat','.cmd'}:
                dst=fresh(ROOT/'scripts/v3_revision/from_phase4_session'/p.name)
                shutil.copyfile(p,dst); copied.append({'source':str(p),'copy':str(dst),'sha256':sha(dst)})
        with fresh(OUT/'RECOVERED_SCRIPTS.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['source','copy','sha256']); w.writeheader(); w.writerows(copied)
    print('DONE',dest,len(rows),flush=True)

if __name__=='__main__': main()
