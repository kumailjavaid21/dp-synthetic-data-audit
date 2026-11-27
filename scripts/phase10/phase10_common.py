# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_common.py --project-root D:\myproject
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
import csv,hashlib,json,math,time,re
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(_bdma_paths.path(r'D:\myproject')); OUT=ROOT/'outputs_v3/phase10'; OLD=ROOT/'outputs_v3/phase9'; MASTER=20261128
SEEDS=[101,202,303]; SIZES=[1000,2500,5000,10000,25000,50000,100000,113646]; FRACS=[.03,.05,.075,.10]; PAIRS=[('attribute','DIS'),('memorization','AGEP'),('memorization','DIS')]
OLD_CELLS=OLD/'T2_bigdata/T2_cells_v2.csv'
def fresh(p):
    p=Path(p)
    if not p.exists(): return p
    i=2
    while p.with_name(p.stem+f'_v{i}'+p.suffix).exists(): i+=1
    return p.with_name(p.stem+f'_v{i}'+p.suffix)
def latest(p):
    p=Path(p); values=([p] if p.exists() else [])+list(p.parent.glob(p.stem+'_v*'+p.suffix))
    return max(values,key=lambda x:int(re.search(r'_v(\d+)$',x.stem).group(1)) if re.search(r'_v(\d+)$',x.stem) else 1)
def cout(df,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8',newline='') as f: df.to_csv(f,index=False)
    return p
def jout(obj,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,default=str)
    return p
def mout(text,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: f.write(text)
    return p
def zout(p,**kw):
    with Path(p).open('xb') as f: np.savez_compressed(f,**kw)
_known=None
def checked(p):
    global _known
    p=Path(p).resolve()
    if _known is None:
        with (OUT/'MANIFEST_before.csv').open(encoding='utf-8',newline='') as f: _known={r['path'].lower() for r in csv.DictReader(f)}
    if OUT in p.parents: return p
    if p.parent==ROOT/'scripts/v3_revision' and p.name.startswith('phase10_'): return p
    assert str(p).lower() in _known,f'NOT PRE-HASHED: {p}'
    return p
def readcsv(p,**kw): return pd.read_csv(checked(p),**kw)
def readj(p): return json.loads(checked(p).read_text(encoding='utf-8-sig'))
def arrays(p,keys=None):
    with np.load(checked(p),allow_pickle=False) as a: return {k:a[k] for k in (a.files if keys is None else keys)}
def table(df):
    def fmt(x):
        if isinstance(x,(float,np.floating)): return 'NOT COMPUTED' if np.isnan(x) else f'{x:.7g}'
        return str(x).replace('|','\\|')
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
def floor(values,reject):
    g=values[reject]
    return float(g.f.min()) if len(g) else np.nan
