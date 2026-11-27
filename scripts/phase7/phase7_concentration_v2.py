# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_concentration_v2.py --project-root D:\myproject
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
from phase7_common import *

def main():
    A=OUT/'A_characterize'; df=pd.read_csv(A/'A_cells.csv'); df=df[df.status=='evaluated']; rows=[]
    for inst,g in df.groupby('instrument'):
        eps=g.groupby('epsilon')['observed'].agg(['sum','mean','size']); ss=g.groupby('seed')['observed'].agg(['sum','mean','size']); total=g['observed'].sum(); e=eps['sum'].idxmax(); s=ss['sum'].idxmax(); leave_seed=[g[g.seed!=k]['observed'].mean() for k in ss.index]; leave_eps=[g[g.epsilon!=k]['observed'].mean() for k in eps.index]
        rows.append({'instrument':inst,'n_cells':len(g),'n_epsilon_values':len(eps),'n_positive_epsilon_means':int((eps['mean']>0).sum()),'largest_epsilon_raw_contribution':e,'largest_epsilon_contribution_share':eps.loc[e,'sum']/total,'n_seed_clusters':len(ss),'n_positive_seed_means':int((ss['mean']>0).sum()),'largest_seed_raw_contribution':int(s),'largest_seed_contribution_share':ss.loc[s,'sum']/total,'largest_seed_n_cells':int(ss.loc[s,'size']),'min_leave_one_seed_out_mean':min(leave_seed),'min_leave_one_epsilon_out_mean':min(leave_eps)})
    cout(pd.DataFrame(rows),A/'A_concentration.csv'); print(rows,flush=True)

if __name__=='__main__': main()
