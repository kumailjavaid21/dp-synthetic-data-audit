# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_common.py --project-root D:\myproject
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
from pathlib import Path
import hashlib
import json
import csv
import numpy as np
import pandas as pd
from phase5_manifest import fresh

ROOT = Path(_bdma_paths.path(r'D:\myproject'))
OUT = ROOT/'outputs_v3/phase5'
MASTER = 20261124

def seed(*parts):
    return int.from_bytes(hashlib.sha256(('20261124|'+'|'.join(map(str,parts))).encode()).digest()[:4],'little')

def csvout(df,path):
    dest=fresh(Path(path))
    with dest.open('x',newline='',encoding='utf-8') as f: df.to_csv(f,index=False)
    return dest

def jsonout(obj,path):
    dest=fresh(Path(path))
    with dest.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,default=str,allow_nan=True)
    return dest

def mdout(content,path):
    dest=fresh(Path(path))
    with dest.open('x',encoding='utf-8') as f: f.write(content)
    return dest

def npzout(path,**arrays):
    with Path(path).open('xb') as f: np.savez_compressed(f,**arrays)

def snapshot_new_files():
    return sorted(str(p) for base in [OUT,ROOT/'scripts/v3_revision'] for p in base.rglob('*') if p.is_file())

def adjust(p):
    p=np.asarray(p,dtype=float); m=len(p); order=np.argsort(p); s=p[order]
    holm=np.minimum(1,np.maximum.accumulate((m-np.arange(m))*s))
    by=np.minimum(1,np.minimum.accumulate((m*np.sum(1/np.arange(1,m+1))*s/np.arange(1,m+1))[::-1])[::-1])
    h=np.empty(m); y=np.empty(m); h[order]=holm; y[order]=by
    return h,y

def perm_adv(correct,labels,member,B,rng,block=250):
    # Exact within-class membership permutations reduced to sufficient counts.
    correct=np.asarray(correct,dtype=bool); labels=np.asarray(labels); member=np.asarray(member,dtype=bool)
    obs=0.; null=np.zeros(B); strata=np.unique(labels)
    for c in strata:
        ix=labels==c; n=int(ix.sum()); nm=int(member[ix].sum()); nn=n-nm
        if not nm or not nn: raise ValueError('Empty member/nonmember class')
        k=int(correct[ix].sum()); a=int(correct[ix & member].sum())
        obs+=(a/nm-(k-a)/nn)/len(strata)
        a0=rng.hypergeometric(k,n-k,nm,size=B)
        null+=(a0/nm-(k-a0)/nn)/len(strata)
    return obs,null
