# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t2_manage_v2.py --project-root D:\myproject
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
from phase9_common import *
from phase9_table import table
from phase9_exact_v2 import norm
from scipy.stats import linregress,t
import subprocess
DEST=OUT/'T2_bigdata'; PY=ROOT/'venv_scratch_6i1/Scripts/python.exe'


def summarize():
    parts=[]; timing=[]
    for s in [101,202,303]:
        folder=DEST/f'seed{s}'
        if (folder/'cells.csv').exists(): parts.append(readcsv(folder/'cells.csv'))
        else:
            for p in folder.glob('*_n*.json'):
                r=readj(p)
                if 'n' in r: parts.append(pd.DataFrame([r]))
            for p in folder.glob('attribute_*.csv'): parts.append(readcsv(p))
        if (folder/'timing.csv').exists(): timing.append(readcsv(folder/'timing.csv'))
    cells=pd.concat(parts,ignore_index=True).drop_duplicates(['seed','f','n','instrument','target'],keep='first'); cout(cells,DEST/'T2_cells.csv'); evaluated=cells[cells.status=='COMPUTED']; combined=[]
    for (f,n,inst,target),g in evaluated.groupby(['f','n','instrument','target']):
        p=g.p_upper.to_numpy(); complete=len(g)==3
        combined.append({'f':f,'n':n,'instrument':inst,'target':target,'S':len(g),'p_AM2':min(1.,2*p.mean()) if complete else np.nan,'p_Bonf':min(1.,3*p.min()) if complete else np.nan,'AM2_reject':bool(min(1.,2*p.mean())<=.05) if complete else False,'Bonf_reject':bool(min(1.,3*p.min())<=.05) if complete else False,'status':'COMPUTED' if complete else 'NOT COMPUTED: incomplete seeds','mean_advantage':g.advantage.mean(),'mean_tau05':g.tau05.mean(),'mean_normal_tau05':g.normal_tau05.mean()})
    combined=pd.DataFrame(combined); cout(combined,DEST/'T2_detection_matrix.csv'); floors=[]
    for (inst,target,n),g in combined.groupby(['instrument','target','n']):
        hits=g[(g.f>0)&g.AM2_reject]; floors.append({'instrument':inst,'target':target,'n':n,'smallest_detected_f_AM2':hits.f.min() if len(hits) else np.nan})
    cout(pd.DataFrame(floors),DEST/'T2_detection_floor.csv'); tau=[]
    for (inst,target,s,f),g in evaluated.groupby(['instrument','target','seed','f']):
        positive=g[g.tau05>0]
        if len(positive)<3: continue
        fit=linregress(np.log(positive.n),np.log(positive.tau05)); width=t.ppf(.975,len(positive)-2)*fit.stderr
        tau.append({'instrument':inst,'target':target,'seed':s,'f':f,'slope':fit.slope,'ci95_low':fit.slope-width,'ci95_high':fit.slope+width,'R_squared':fit.rvalue**2,'n_sizes':len(positive),'profile_note':'Nested evaluation sets; regression SE is descriptive, not independent-size inference'})
    cout(pd.DataFrame(tau),DEST/'T2_tau_vs_n.csv'); times=pd.concat(timing,ignore_index=True) if timing else pd.DataFrame(); info=readj(DEST/'DATA.json'); times=pd.concat([pd.DataFrame([{'stage':'data_prep','seconds':info['data_prep_seconds']}]),times],ignore_index=True); cout(times,DEST/'T2_timing.csv')
    clean=combined[(combined.f==0)&(combined.status=='COMPUTED')]; compact=combined.pivot_table(index=['instrument','target','f'],columns='n',values='p_AM2',aggfunc='first').reset_index(); cout(compact,DEST/'T2_AM2_compact.csv')
    info2={'status':'COMPLETE' if len(cells)==432 else 'COMPLETE WITH EXCLUSIONS','n_rows':len(cells),'n_computed':len(evaluated),'n_combined_computed':int(combined.status.eq('COMPUTED').sum()),'clean_AM2_rejections':int(clean.AM2_reject.sum()),'clean_Bonf_rejections':int(clean.Bonf_reject.sum()),'n_clean_combined_tests':len(clean),'max_n':int(cells.n.max()),'wall_seconds_including_data':max((DEST/f'seed{s}/DONE.json').stat().st_ctime for s in [101,202,303])-(DEST/'data.log').stat().st_ctime,'master_seed':MASTER}; jout(info2,DEST/'T2_STATUS.json')
    mout('# T9.2 large ACS audit\n\nData: '+json.dumps(info)+'\n\n'+json.dumps(info2)+'\n\nThe recommended California 2018 file has 378,817 records, below 400k; this is reported as its actual size, not rounded up to a larger claim. Each seed redraws the unchanged 70/30 utility-stratified pool partition and samples 200,000 training members. Nested evaluation sizes reach 113,646 per side. The original OHE schema is reproduced exactly, and the old 50k processed split is reproduced with zero numeric error. The missing optional folktables package was not installed: the upstream ACSEmployment transform was reproduced and the existing _build_ohe function reused.\n\nMST uses get_generator("mst")() defaults, epsilon=1, delta=1e-5, the pre-existing public mst_domain, and fit/sample as run_cell.py:123-141. Global numpy/Python RNGs are seeded as in Phase7. Spike construction follows phase2d_frac.py:104-107: keep N-nleak uniformly sampled synthetic rows, concatenate nleak exact training copies, preserve release size.\n\nThe attribute instrument uses the unchanged primary Q->S profile-mode code for DIS. Memorization uses the unchanged chunked Euclidean 1-NN distance/tie code, with the synthetic/query size cap lifted to audit the full release; AGEP retains public bands. This change in computational cap is explicit. Predictions are cached at maximal reached n.\n\nAM2 combines conservative T1 p_upper values. B=2000 checks at 5k/100k use the sufficient-statistic implementation of the exact within-class permutation distribution. This is statistically equivalent to shuffling records, not a second independent scoring path.\n\nDetection AM2 p-values (<=.05 rejects):\n\n'+table(compact)+'\n\nDetection floors:\n\n'+table(pd.DataFrame(floors))+'\n\nTimings:\n\n'+table(times)+'\n\nAll empirical numbers source T2_cells.csv, T2_detection_matrix.csv, T2_tau_vs_n.csv and T2_timing.csv. Nested-size regression confidence intervals are descriptive because sizes reuse records.\n',DEST/'T2_summary.md'); print('T2_SUMMARY',info2,flush=True)


def main():
    # Seed101 continues from the existing worker. Only other seeds start here.
    processes=[]; handles=[]; deadline=(DEST/'data.log').stat().st_ctime+36000
    for s in [202,303]:
        if (DEST/f'seed{s}/DONE.json').exists(): continue
        log=fresh(DEST/'logs'/f'seed{s}_parallel.log'); handle=log.open('x',encoding='utf-8'); handles.append(handle)
        p=subprocess.Popen([str(PY),'-I','-B',str(ROOT/'scripts/v3_revision/phase9_t2_run.py'),'--seed',str(s)],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)); processes.append((s,p)); print('STARTED',s,p.pid,flush=True)
    while True:
        if all((DEST/f'seed{s}/DONE.json').exists() for s in [101,202,303]): break
        for s,p in processes:
            if p.poll() not in [None,0]: print('FAILED',s,p.returncode,flush=True)
        if time.time()>deadline:
            for s,p in processes:
                if p.poll() is None: p.terminate()
            break
        time.sleep(15)
    for h in handles: h.close()
    summarize()
if __name__=='__main__': main()
