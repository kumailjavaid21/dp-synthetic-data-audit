# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_validate_v2.py --project-root D:\myproject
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
import json
from phase7_common import *
from phase7_instruments import C,score,variant
from phase7_c import fresh_split

def main():
    # Validate an explicit within-stratum relabeling by direct macro recalls;
    # this is independent of the vectorized class-count implementation.
    items=json.loads((OUT/'B_reproduce/PRIMARY_ITEMS.json').read_text())['memorization']; rows=[]; rng=np.random.default_rng(seed('validation'))
    for r in items[:3]:
        with np.load(r['cache_path'],allow_pickle=False) as z: a={k:z[k] for k in z.files}
        m=a['member']; S=a['S']; P=a['P']; canonical=a['true_sensitive']; correct=(S==P).astype(float)
        for b in range(3):
            perm=np.zeros(len(S),bool)
            for cl in np.unique(canonical):
                ix=np.flatnonzero(canonical==cl); nm=int(m[ix].sum()); perm[rng.choice(ix,nm,replace=False)]=True
            direct=stat(S,P,perm); bm=0.; bn=0.; km=0; kn=0
            for cl in np.unique(S):
                ix=S==cl; nm=int(perm[ix].sum()); nn=int((~perm[ix]).sum()); hit=correct[ix & perm].sum(); total=correct[ix].sum()
                if nm: bm+=hit/nm; km+=1
                if nn: bn+=(total-hit)/nn; kn+=1
            vectorized=bm/km-bn/kn; rows.append({'cell_id':r['cell_id'],'draw':b,'direct':direct,'count_based':vectorized,'abs_error':abs(direct-vectorized)})
    cout(pd.DataFrame(rows),OUT/'B_reproduce/B_direct_validation.csv')
    # Re-reading generated CSVs must give the same primary instrument results
    # as the worker's in-memory evaluation. No generator is fitted here.
    new=pd.read_csv(latest(OUT/'C_replicate/C_new_seed_cells.csv')); new=new[new.synth_path.notna()].copy(); checks=[]
    for r in new.itertuples():
        ds,tr,te,m,n,*_=fresh_split(int(r.seed)); syn=pd.read_csv(r.synth_path); a=score(syn,m,n,r.target,r.instrument,int(r.seed)); err=abs(float(a.get('observed',np.nan))-float(r.observed))
        checks.append({'cell_id':r.cell_id,'in_memory_status':r.status,'csv_status':a['status'],'in_memory_advantage':r.observed,'csv_advantage':a.get('observed',np.nan),'abs_error':err,'status_match':a['status']==r.status})
    check=pd.DataFrame(checks); cout(check,OUT/'C_replicate/C_csv_roundtrip_validation.csv')
    ledgers=[]
    for _,r in new[['generator','epsilon','seed','ledger_path']].drop_duplicates().iterrows():
        ledger=json.loads(Path(r.ledger_path).read_text()); ledgers.append({'generator':r.generator,'epsilon':r.epsilon,'seed':int(r.seed),'ledger_epsilon':ledger.get('epsilon'),'ledger_delta':ledger.get('delta'),'epsilon_matches':abs(float(ledger['epsilon'])-float(r.epsilon))<1e-12})
    cout(pd.DataFrame(ledgers),OUT/'C_replicate/C_ledger_validation.csv')
    result={'direct_vs_count_max_error':float(pd.DataFrame(rows).abs_error.max()),'csv_roundtrip_max_error':float(check.abs_error.max()),'all_csv_statuses_match':bool(check.status_match.all()),'all_new_ledger_epsilons_match':bool(pd.DataFrame(ledgers).epsilon_matches.all()),'n_new_release_ledgers':len(ledgers),'n_scored_new_cells':len(new),'all_passed':bool(check.status_match.all() and check.abs_error.max()<1e-9 and pd.DataFrame(rows).abs_error.max()<1e-9 and pd.DataFrame(ledgers).epsilon_matches.all())}
    jout(result,OUT/'VALIDATION.json'); print(result,flush=True)
    if not result['all_passed']: raise RuntimeError('Final statistical reproduction checks failed')

if __name__=='__main__': main()
