# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_preserve_nested.py --project-root D:\myproject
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
import shutil
from phase5_manifest import ROOT,OUT,SCRATCH,fresh,sha

def main():
    paths=sorted(p for p in SCRATCH.rglob('*') if p.is_file() and p.parent!=SCRATCH and p.suffix.lower() in {'.py','.ps1','.sh','.bat','.cmd','.r','.jl','.js','.ts','.m','.ipynb'} and '__pycache__' not in p.parts)
    before=fresh(OUT/'MANIFEST_nested_before.csv'); rows=[]
    with before.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for p in paths:
            row={'path':str(p),'size':p.stat().st_size,'sha256':sha(p)}; w.writerow(row); rows.append(row)
    copied=[]
    for row in rows:
        p=__import__('pathlib').Path(row['path']); dst=fresh(ROOT/'scripts/v3_revision/from_phase4_session'/p.relative_to(SCRATCH)); dst.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,dst)
        if sha(dst)!=row['sha256']: raise RuntimeError(f'Copy mismatch: {p}')
        copied.append({'source':str(p),'copy':str(dst),'sha256':row['sha256']})
    with fresh(OUT/'RECOVERED_NESTED_SCRIPTS.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['source','copy','sha256']); w.writeheader(); w.writerows(copied)
    print('Preserved nested artifact scripts:',len(copied))

if __name__=='__main__': main()
