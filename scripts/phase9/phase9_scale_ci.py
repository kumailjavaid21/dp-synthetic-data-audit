# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_scale_ci.py --project-root D:\myproject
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
from scipy.stats import t


def main():
    dest=OUT/'T1_exact_null'; cells=readcsv(latest(dest/'T1_cells_exact.csv')); cells=cells[(cells.status=='COMPUTED')&(cells.tau05>0)]; frame=readcsv(latest(dest/'T1_scale_law.csv')); x=np.column_stack([np.ones(len(cells)),np.log(cells.n_eval_per_side)]); y=np.log(cells.tau05.to_numpy()); inverse=np.linalg.inv(x.T@x); beta=inverse@(x.T@y); residual=y-x@beta; meat=np.zeros((2,2)); groups=sorted(cells.dataset.unique())
    for ds in groups:
        ix=cells.dataset.to_numpy()==ds; score=x[ix].T@residual[ix]; meat+=np.outer(score,score)
    G=len(groups); n=len(cells); covariance=(G/(G-1))*((n-1)/(n-2))*inverse@meat@inverse; se=math.sqrt(covariance[1,1]); margin=t.ppf(.975,G-1)*se; overall=frame.group=='overall'; old=frame[overall].iloc[0]; assert abs(beta[1]-old.slope)<1e-12
    frame['ci95_naive_cell_low']=frame['ci95_low'] if 'ci95_low' in frame else np.nan; frame['ci95_naive_cell_high']=frame['ci95_high'] if 'ci95_high' in frame else np.nan; frame.loc[overall,'ci95_low']=beta[1]-margin; frame.loc[overall,'ci95_high']=beta[1]+margin; frame.loc[overall,'cluster_standard_error']=se; frame.loc[overall,'n_dataset_clusters']=G; frame.loc[overall,'ci95_method']='Exploratory dataset-cluster CR1 sandwich with t(G-1); six clusters, not a finite-sample coverage guarantee'; frame.loc[overall,'status']='DESCRIPTIVE: cross-cell association confounds size with class/prediction profiles; cluster CI allows arbitrary within-dataset cell dependence'
    path=cout(frame,dest/'T1_scale_law.csv'); information={'slope':float(beta[1]),'cluster_CI95_low':float(beta[1]-margin),'cluster_CI95_high':float(beta[1]+margin),'cluster_standard_error':se,'n_clusters':G,'clusters':groups,'old_naive_cell_CI95_low':float(old.ci95_low),'old_naive_cell_CI95_high':float(old.ci95_high),'n_positive_tau_cells':n,'n_nonpositive_tau_excluded':int((readcsv(latest(dest/'T1_cells_exact.csv')).query("status == 'COMPUTED'").tau05<=0).sum()),'source':str(path),'interpretation':'Exploratory six-dataset cluster interval; coefficient remains descriptive and does not identify a causal scale exponent'}; jout(information,dest/'T1_SCALE_CI.json')
    text=checked(latest(dest/'T1_summary.md')).read_text(encoding='utf-8'); text+='\n\nThe authoritative overall interval now accounts for shared records/correlated cells within each dataset using the CR1 sandwich and a t(G-1) reference with six dataset clusters. The earlier cell-independent interval is retained as a labeled diagnostic. With only six clusters, the revised interval is exploratory, not a guaranteed finite-sample confidence statement. Neither interval resolves cross-dataset profile confounding.\n\n'+table(frame)+'\n\nSource: '+str(path)+' and T1_SCALE_CI.json.\n'; mout(text,dest/'T1_summary.md'); print(information,flush=True)
if __name__=='__main__': main()
