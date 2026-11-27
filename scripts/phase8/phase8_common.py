# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_common.py --project-root D:\myproject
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
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from phase8_manifest import ROOT,OUT,fresh,sha
MASTER=20261128

def seed(*parts): return int.from_bytes(hashlib.sha256('|'.join(map(str,(MASTER,)+parts)).encode()).digest()[:4],'little')
def latest(p):
    p=Path(p); found=([p] if p.exists() else [])+list(p.parent.glob(p.stem+'_v*'+p.suffix))
    return max(found,key=lambda f:int(re.search(r'_v(\d+)$',f.stem).group(1)) if re.search(r'_v(\d+)$',f.stem) else 1)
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
def zout(p,**data):
    with Path(p).open('xb') as f: np.savez_compressed(f,**data)

_manifest=None
def checked(p):
    global _manifest
    p=Path(p)
    if _manifest is None:
        with (OUT/'MANIFEST_before.csv').open(encoding='utf-8',newline='') as f: _manifest={str(Path(r['path']).resolve()).lower() for r in csv.DictReader(f)}
    if OUT in p.resolve().parents: return p
    if str(p.resolve()).lower() not in _manifest: raise RuntimeError(f'INPUT NOT PRE-HASHED: {p}')
    return p
def readcsv(p,**kwargs): return pd.read_csv(checked(p),**kwargs)
def readj(p): return json.loads(checked(p).read_text(encoding='utf-8-sig'))
def arrays(p,keys=None):
    with np.load(checked(p),allow_pickle=False) as a: return {k:a[k] for k in (a.files if keys is None else keys)}

def combine(values):
    p=np.asarray(values,float)
    if not len(p) or not np.isfinite(p).all(): return np.nan,np.nan
    return min(1.,2*float(p.mean())),min(1.,len(p)*float(p.min()))

def adjust(values):
    p=np.asarray(values,float); n=len(p); order=np.argsort(p); s=p[order]
    h=np.minimum(1,np.maximum.accumulate((n-np.arange(n))*s)); by=np.minimum(1,np.minimum.accumulate((n*np.sum(1/np.arange(1,n+1))*s/np.arange(1,n+1))[::-1])[::-1]); hh=np.empty(n); yy=np.empty(n); hh[order]=h; yy[order]=by
    return hh,yy

def pvalue(draws,observed):
    count=int(np.sum((draws>observed)|np.isclose(draws,observed,atol=1e-12,rtol=0)))
    return (1+count)/(len(draws)+1),count

def stat(S,correct,member):
    S=np.asarray(S); correct=np.asarray(correct); member=np.asarray(member,bool)
    return float(np.mean([correct[member & (S==c)].mean() for c in np.unique(S[member])])-np.mean([correct[~member & (S==c)].mean() for c in np.unique(S[~member])]))

def masks(member,strata,rng,B):
    result=np.zeros((B,len(member)))
    for cl in np.unique(strata):
        ix=np.flatnonzero(strata==cl); nm=int(member[ix].sum())
        if not nm: continue
        if nm==len(ix): result[:,ix]=1.; continue
        order=np.argpartition(rng.random((B,len(ix))),nm-1,axis=1)[:,:nm]; result[np.arange(B)[:,None],ix[order]]=1.
    return result

def table(df):
    def fmt(x):
        if isinstance(x,(float,np.floating)): return 'NOT COMPUTED' if not np.isfinite(x) else f'{x:.8g}'
        return str(x).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
