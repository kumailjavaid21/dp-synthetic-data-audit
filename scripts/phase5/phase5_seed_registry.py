# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_seed_registry.py --project-root D:\myproject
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
import pandas as pd
from phase5_common import ROOT,OUT,MASTER,seed,csvout
from phase5_defs import load_defs

def main():
    a=pd.read_csv(OUT/'T2_attr_panel/T2_attr_panel_reproduced.csv'); a=a[a.quarantine_status=='evaluated']; rows=[]
    for r in a.itertuples(): rows.append({'dataset':r.dataset,'generator':r.generator,'epsilon':r.epsilon,'primary_seed':r.seed,'sensitive_attr':r.sensitive_attr,'master_seed':MASTER,'null_seed':seed('T2_null',r.dataset,r.generator,r.epsilon,r.seed,r.sensitive_attr),'B':2000})
    csvout(pd.DataFrame(rows),OUT/'T2_attr_panel/T2_null_seeds.csv')
    m=pd.read_csv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv'); t3=pd.concat([a[['dataset','sensitive_attr','seed']],m[['dataset','sensitive_attr','seed']]]).drop_duplicates(); t3['master_seed']=MASTER; t3['joint_seed']=[seed('T3_joint',r.dataset,r.sensitive_attr,int(r.seed)) for r in t3.itertuples()]; t3['B']=5000; csvout(t3,OUT/'T3_multiplicity/T3_joint_seeds.csv')
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); df=pd.read_csv(OUT/'T4_unsafe_v2/T4_per_release.csv'); rows=[]
    for r in df.itertuples():
        tag=f'{r.mode}_f{r.fraction:.2f}_{r.dataset}_eps{r.epsilon}_seed{r.seed}'
        for inst in ['mem','attr']:
            for spec in C['SENS'][r.dataset]: rows.append({'dataset':r.dataset,'mode':r.mode,'fraction':r.fraction,'epsilon':r.epsilon,'seed':r.seed,'instrument':inst,'target':spec,'null_seed':seed('T4_null',tag,inst,spec),'master_seed':MASTER,'B':2000,'utility_RF_GB_seed':0,'utility_LR':'lbfgs deterministic; no stochastic random state used'})
    csvout(pd.DataFrame(rows),OUT/'T4_unsafe_v2/T4_null_seeds.csv')

if __name__=='__main__': main()
