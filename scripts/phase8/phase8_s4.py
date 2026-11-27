# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_s4.py --project-root D:\myproject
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
from phase8_common import *
from phase8_engine import conditional_means

def main():
    dest=OUT/'S4_replication'; ck=dest/'checkpoints'; ck.mkdir(exist_ok=True); source=latest(ROOT/'outputs_v3/phase7/C_replicate/C_new_seed_cells.csv'); oldpath=ROOT/'outputs_v3/phase7/C_replicate/C_replication_tests_v3.csv'; panel=readcsv(source); panel=panel[(panel.generator=='mst')&(panel.instrument=='attribute')&(panel.status=='evaluated')&(panel.target.isin(['Nacionality','Course']))]; old=readcsv(oldpath); seedrows=[]
    for (target,s),g in panel.groupby(['target','seed'],sort=True):
        s=int(s); cells=[]; strata=None
        for r in g.itertuples():
            a=arrays(r.cache_path,['S','P','member','true_sensitive','observed'])
            if strata is None: strata=a['true_sensitive']
            elif not np.array_equal(strata,a['true_sensitive']): raise RuntimeError('Fresh split alignment mismatch')
            cells.append({'config':target,'S':a['S'],'correct':a['S']==a['P'],'member':a['member'],'observed':float(a['observed'])})
        derived=seed('S4','uci_dropout',target,s); cfg,T,draws,identity,dynamic=conditional_means(cells,strata,20000,derived,ck/f'{target}_seed{s}.npz'); p,count=pvalue(draws[:,0],T[0]); seedrows.append({'target':target,'seed':s,'n_cells':len(g),'T_s':float(T[0]),'p_s':p,'ge_count':count,'B':20000,'master_seed':MASTER,'derived_seed':derived,'identity_T':float(identity[0]),'identity_abs_error':float(abs(identity[0]-T[0]))}); print('S4 completed',target,s,flush=True)
    seeds=pd.DataFrame(seedrows); cout(seeds,dest/'S4_seed_pvalues.csv'); rows=[]
    for target,g in seeds.groupby('target',sort=True):
        r=old[(old.instrument=='attribute')&(old.generator=='mst')&(old.target==target)].iloc[0]; am,bf=combine(g.p_s); T=float(np.average(g.T_s,weights=g.n_cells)); err=abs(T-r.T_obs)
        if err>=1e-9: raise RuntimeError('Fresh configuration observation differs from Phase7')
        row={'dataset':'uci_dropout','instrument':'attribute','generator':'mst','target':target,'S':len(g),'n_cells':int(g.n_cells.sum()),'T_obs':T,'phase7_T_obs':r.T_obs,'phase7_p':r.p_hat,'phase7_reject':bool(r.p_hat<=.05),'p_AM2':am,'p_Bonf':bf,'AM2_reject':am<=.05,'Bonf_reject':bf<=.05,'claim_check':'CONFIRMED' if (am<=.05)==(r.p_hat<=.05) else 'CHANGED','B_per_seed':20000,'master_seed':MASTER,'identity_max_abs_error':float(g.identity_abs_error.max()),'observed_abs_error':err,'old_source':str(oldpath),'status':'COMPUTED'}
        for x in g.itertuples(): row[f'p_seed{x.seed}']=x.p_s; row[f'T_seed{x.seed}']=x.T_s; row[f'n_cells_seed{x.seed}']=x.n_cells
        rows.append(row)
    result=pd.DataFrame(rows); cout(result,dest/'S4_tests.csv'); jout({'master_seed':MASTER,'B_per_seed':20000,'n_tests':len(result),'n_seed_tests':len(seeds),'max_identity_abs_error':float(seeds.identity_abs_error.max()),'max_phase7_observed_abs_error':float(result.observed_abs_error.max()),'scope':'Only MST Nacionality and Course, using the same Phase7 evaluated cells; no generation, retraining or attacker refitting'},dest/'S4_validation.json'); print(result.to_string(index=False),flush=True)

if __name__=='__main__': main()
