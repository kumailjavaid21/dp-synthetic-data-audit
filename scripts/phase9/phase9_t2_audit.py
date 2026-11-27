# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t2_audit.py --project-root D:\myproject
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


def main():
    dest=OUT/'T2_bigdata'; cells=readcsv(latest(dest/'T2_cells.csv')); detections=readcsv(latest(dest/'T2_detection_matrix.csv')); rows=[]
    for (inst,target,n),g in detections.groupby(['instrument','target','n']):
        valid=g[(g.status=='COMPUTED')&(g.f>0)]; hits=valid[valid.AM2_reject]; rows.append({'instrument':inst,'target':target,'n':n,'smallest_detected_f_AM2':float(hits.f.min()) if len(hits) else np.nan,'n_evaluable_positive_f':len(valid),'n_requested_positive_f':5,'status':'DETECTED' if len(hits) else ('NO DETECTION AMONG EVALUABLE FRACTIONS' if len(valid) else 'NOT COMPUTED: no evaluable positive fraction'),'complete_positive_grid':len(valid)==5})
    cout(pd.DataFrame(rows),dest/'T2_detection_floor.csv'); details=[]
    for (inst,target),g in cells.groupby(['instrument','target']): details.append({'instrument':inst,'target':target,'n_planned_cells':len(g),'n_computed_cells':int(g.status.eq('COMPUTED').sum()),'max_evaluated_n':int(g[g.status=='COMPUTED'].n.max()) if g.status.eq('COMPUTED').any() else np.nan,'n_quarantined_or_capped':int(g.status.ne('COMPUTED').sum())})
    cout(pd.DataFrame(details),dest/'T2_coverage.csv'); jout({'golden_preprocess_error':readj(dest/'DATA.json')['golden_50k_max_abs_error'],'missing_detection_is_not_missing_calculation':True,'floor_status_columns_added':True,'n_cells':len(cells)},dest/'T2_AUDIT.json'); print(pd.DataFrame(details).to_string(index=False),flush=True)
if __name__=='__main__': main()
