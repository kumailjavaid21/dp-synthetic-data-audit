# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_common.py --project-root D:\myproject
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
import hashlib
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from phase7_manifest import ROOT,OUT,fresh,sha
MASTER=20261127

def seed(*parts): return int.from_bytes(hashlib.sha256('|'.join(map(str,(MASTER,)+parts)).encode()).digest()[:4],'little')
def jout(obj,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,default=str,allow_nan=True)
    return p
def cout(df,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8',newline='') as f: df.to_csv(f,index=False)
    return p
def mout(s,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: f.write(s)
    return p
def zout(p,**arrays):
    with Path(p).open('xb') as f: np.savez_compressed(f,**arrays)
def latest(p):
    p=Path(p); files=([p] if p.exists() else [])+list(p.parent.glob(p.stem+'_v*'+p.suffix))
    return max(files,key=lambda x:int(re.search(r'_v(\d+)$',x.stem).group(1)) if re.search(r'_v(\d+)$',x.stem) else 1)
def table(df):
    def val(x):
        if isinstance(x,(float,np.floating)): return 'NOT COMPUTED' if not np.isfinite(x) else f'{x:.8g}'
        return str(x).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(val(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
def stat(S,P,m,eligible=None):
    correct=np.asarray(S)==np.asarray(P); km=np.unique(S[m]); kn=np.unique(S[~m])
    if eligible is not None: km=np.array([c for c in km if c in eligible]); kn=np.array([c for c in kn if c in eligible])
    if not len(km) or not len(kn): return float('nan')
    return float(np.mean([correct[m & (S==c)].mean() for c in km])-np.mean([correct[~m & (S==c)].mean() for c in kn]))
