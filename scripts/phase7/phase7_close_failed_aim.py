# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_close_failed_aim.py --project-root D:\myproject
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
from phase7_c import evaluate

def main():
    D=OUT/'C_replicate'; cfg=json.loads((D/'C_plan.json').read_text()); failures=[]; times=[]
    policy={'decision':'Full AIM independent-split replication is NOT COMPUTED because repeated numerical generator failures prevent completion of the fixed planned cohort with the unchanged generator','decision_before_partial_AIM_pvalues':True,'generator_or_seed_changes':'none; no retries or substitute seeds','partial_outputs':'preserved; any inference on successful AIM cells is explicitly descriptive','runtime_cap_exceeded':False,'stop_reason':'Repeated non-finite AIM marginal estimates leading to ValueError: probabilities contain NaN'}; jout(policy,D/'C_AIM_failure_policy.json')
    for gen in cfg['generators']:
        for eps in cfg['epsilon_values']:
            for s in cfg['new_split_seeds']:
                ck=D/'checkpoints'/f'{gen}_eps{eps}_seed{s}.json'
                if ck.exists():
                    data=json.loads(ck.read_text()); times.append({'generator':gen,'epsilon':eps,'seed':s,'completed_fit_wall_seconds':data['fit_wall_seconds']}); continue
                candidates=list((D/'logs').glob(f'{gen}_eps{eps}_seed{s}*.log')); log=max(candidates,key=lambda p:p.stat().st_mtime) if candidates else None; text=log.read_text(encoding='utf-8',errors='replace') if log else ''
                if 'probabilities contain NaN' in text: reason='Generator numerical failure: non-finite marginal estimates led to probabilities contain NaN'; kind='numerical_failure'
                elif log: reason='Current fit interrupted when the AIM stage was stopped after repeated numerical generator failures'; kind='interrupted'
                else: reason='Not attempted after unchanged AIM was unable to complete the fixed replication cohort'; kind='not_attempted'
                failures.append({'generator':gen,'epsilon':eps,'seed':s,'status':'NOT COMPUTED','reason':reason,'failure_kind':kind,'attempted':bool(log),'log_path':str(log) if log else None})
    cout(pd.DataFrame(failures),D/'C_failures.csv'); cout(pd.DataFrame(times),D/'C_worker_times.csv'); jout({'failure_kinds':pd.Series([r['failure_kind'] for r in failures]).value_counts().to_dict(),'completed_release_counts':pd.Series([r['generator'] for r in times]).value_counts().to_dict()},D/'C_generation_summary.json'); evaluate()
    tests=pd.read_csv(latest(D/'C_replication_tests.csv')); ix=tests.generator=='dp_aim'
    for col in ['p_hat','T_obs','MC_SE']:
        tests.loc[ix,'descriptive_partial_'+col]=tests.loc[ix,col]; tests.loc[ix,col]=np.nan
    tests.loc[ix,'status']='NOT COMPUTED'; tests.loc[ix,'verdict']='NOT COMPUTED'; tests.loc[ix,'reason']=policy['decision']; cout(tests,D/'C_replication_tests.csv'); print(policy,flush=True)

if __name__=='__main__': main()
