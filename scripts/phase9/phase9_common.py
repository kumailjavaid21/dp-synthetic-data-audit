# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_common.py --project-root D:\myproject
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
import csv,hashlib,json,re,time,math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(_bdma_paths.path(r'D:\myproject')); OUT=ROOT/'outputs_v3/phase9'; MASTER=20261127
def fresh(p):
    p=Path(p)
    if not p.exists(): return p
    i=2
    while p.with_name(p.stem+f'_v{i}'+p.suffix).exists(): i+=1
    return p.with_name(p.stem+f'_v{i}'+p.suffix)
def seed(*x): return int.from_bytes(hashlib.sha256('|'.join(map(str,(MASTER,)+x)).encode()).digest()[:4],'little')
def jout(x,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: json.dump(x,f,indent=2,default=str)
    return p
def cout(x,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8',newline='') as f: x.to_csv(f,index=False)
    return p
def mout(x,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: f.write(x)
    return p
def zout(p,**kw):
    with Path(p).open('xb') as f: np.savez_compressed(f,**kw)
def latest(p):
    p=Path(p); pp=[p] if p.exists() else []; pp+=list(p.parent.glob(p.stem+'_v*'+p.suffix))
    return max(pp,key=lambda x:int(re.search(r'_v(\d+)$',x.stem).group(1)) if re.search(r'_v(\d+)$',x.stem) else 1)
_known=None
def checked(p):
    global _known
    p=Path(p).resolve()
    if _known is None:
        with (OUT/'MANIFEST_before_v2.csv').open(encoding='utf-8',newline='') as f: _known={r['path'].lower() for r in csv.DictReader(f)}
    if OUT in p.parents or ROOT/'data_large' in p.parents: return p
    assert str(p).lower() in _known,f'NOT PRE-HASHED: {p}'
    return p
def readcsv(p,**kw): return pd.read_csv(checked(p),**kw)
def readj(p): return json.loads(checked(p).read_text(encoding='utf-8-sig'))
def arrays(p,keys=None):
    with np.load(checked(p),allow_pickle=False) as a: return {k:a[k] for k in (keys or a.files)}
def table(df):
    def f(x): return f'{x:.7g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','\\|')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(f(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))

def initialize_manifest():
    before=OUT/'MANIFEST_before.csv'
    with before.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    generated={str(ROOT/'outputs_v3/phase9_manifest.log').lower(),str(ROOT/'outputs_v3/phase9_manifest.err').lower()}
    keep=[r for r in rows if r['path'].lower() not in generated]
    with (OUT/'MANIFEST_before_v2.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader(); w.writerows(keep)
    jout({'authoritative_baseline':'MANIFEST_before_v2.csv','n_inputs':len(keep),'reason':'Original enumeration accidentally included the manifest process own newly created logs. They are outputs, not pre-existing inputs; original input digests are preserved without re-hashing or late acquisition.','new_output_path_exceptions':sorted(generated),'pre_read_timing_exceptions':[]},OUT/'MANIFEST_SCOPE.json')
if __name__=='__main__': initialize_manifest()
