# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_manifest.py --project-root D:\myproject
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
import csv, hashlib, json, time
from pathlib import Path
ROOT=Path(_bdma_paths.path(r'D:\myproject')); OUT=ROOT/'outputs_v3/phase9'
ATTACH=Path(_bdma_paths.path(r'C:\Users\Kumail\.codex\attachments\a6eb9fdc-cbe8-4ff4-a23c-779d2498fe59\Pasted text.txt'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    for sub in ['T1_exact_null','T2_bigdata','T3_nullsim','T4_jointtest','T5_runtime','figures']: (OUT/sub).mkdir(exist_ok=True)
    paths={ATTACH}
    for base in ['scripts','dp_tabaudit','src','eval','third_party']:
        paths.update(p for p in (ROOT/base).rglob('*.py') if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('phase9_'))
    for base in ['configs','data','raw_data','frozen_splits','outputs_v3']:
        paths.update(p for p in (ROOT/base).rglob('*') if p.is_file() and OUT not in p.parents and '__pycache__' not in p.parts and p.suffix.lower() not in {'.pdf','.tex','.bib','.cls'})
    # Filenames only: collect all pre-existing cached releases before content reads.
    for base in [p for p in ROOT.iterdir() if p.is_dir() and (p.name.startswith('outputs') or p.name in ['checkpoints','archive'])]:
        paths.update(p for p in base.rglob('synth.csv') if OUT not in p.parents)
    paths.update(p for p in ROOT.glob('*.yaml'))
    paths.update(p for p in ROOT.glob('*.json'))
    for p in [Path(_bdma_paths.path(r'D:\AGENTS.md')),ROOT/'AGENTS.md',ROOT/'scripts/AGENTS.md',ROOT/'scripts/v3_revision/AGENTS.md',ROOT/'outputs_v3/AGENTS.md',Path(_bdma_paths.path(r'D:\MAS_genAI\AGENTS.md'))]:
        if p.exists(): paths.add(p)
    if (ROOT/'data_large').exists(): paths.update(p for p in (ROOT/'data_large').rglob('*') if p.is_file())
    ordered=sorted(paths); print('INPUTS',len(ordered),'BYTES',sum(p.stat().st_size for p in ordered),flush=True)
    # Attachment was SHA256 hashed before the initial instruction read.
    assert sha(ATTACH).upper()=='AC72BED401322C5BA18AB2B603843B260A93A16BFB635AB6393273FDAAA6D98B'
    with (OUT/'MANIFEST_before.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for i,p in enumerate(ordered):
            w.writerow({'path':str(p),'size':p.stat().st_size,'sha256':sha(p)})
            if i%1000==0: f.flush(); print('HASHED',i,flush=True)
    print('COMPLETE',len(ordered),flush=True)
if __name__=='__main__': main()
