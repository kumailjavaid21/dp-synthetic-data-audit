# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t4_joint_v4.py --project-root D:\myproject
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
from phase9_t4_joint_v2 import stat
from phase5_defs import load_defs
from t4_evaluate import mem,attr
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import analysis_10e as AE
DEST=OUT/'T4_jointtest'; B=4999


def eligible(P,mi,ni):
    return np.count_nonzero(np.bincount(P[mi],minlength=int(P.max())+1)+np.bincount(P[ni],minlength=int(P.max())+1))>1


def main():
    rates=readcsv(latest(OUT/'T3_nullsim/T3_rejection_rates.csv')); gate=rates[rates.method=='joint_design'].copy(); gatepass=bool(gate.gate_pass.all() and len(gate)==192); gate['overall_gate_pass']=gatepass; cout(gate,DEST/'T4_calibration.csv')
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); old=readcsv(ROOT/'outputs_v3/phase8/S3_injection/S3_group_pvalues.csv'); metadata=readcsv(latest(ROOT/'outputs_v3/phase6/CELL_SCORES.csv')); plan=readcsv(ROOT/'outputs_v3/phase6/RELEASE_PLAN.csv'); ck=DEST/'outcomes_v4'; ck.mkdir(exist_ok=True); nullfolder=DEST/'nulls_v4'; nullfolder.mkdir(exist_ok=True); outputs=[]; reproduction=[]
    for ds,dsplan in plan.groupby('dataset',sort=True):
        tr=readcsv(ROOT/f'data/processed/{ds}/train.csv'); te=readcsv(ROOT/f'data/processed/{ds}/test.csv'); pool=pd.concat([tr,te],ignore_index=True); nt=len(tr); ne=len(te); n=min(5000,nt,ne); ids=np.arange(len(pool)); labels=pool[readj(ROOT/f'data/processed/{ds}/meta.json')['label_col']].to_numpy(); cells=[]; started=time.perf_counter(); invalid_groups=set(); identity={}
        original_selections={s:(tr.sample(n=n,random_state=s).index.to_numpy(),nt+te.sample(n=n,random_state=s).index.to_numpy()) for s in [11,22,33]}
        for r in dsplan.itertuples():
            syn=None
            for inst in ['mem','attr']:
                if inst=='attr' and ds=='uci_heart_disease': continue
                for target in C['SENS'][ds]:
                    cid=r.release_id+'__'+inst+'__'+target; cp=ck/(cid+'.npz'); reference=metadata[metadata.cell_id==cid]; was_eligible=len(reference)>0
                    if cp.exists(): a=arrays(cp,['S','P','correct','identity_observed','identity_eligible'])
                    else:
                        if syn is None: syn=readcsv(r.synth_path)
                        with threadpool_limits(limits=2): values=mem(AE,ds,target,syn,tr,te,int(r.seed)) if inst=='mem' else attr(C,ds,target,syn,tr,te)
                        if values is None:
                            reproduction.append({'cell_id':cid,'status':'PERMANENT SYNTHETIC-LABEL QUARANTINE','previously_eligible':was_eligible,'abs_error':np.nan})
                            if was_eligible: invalid_groups.add((r.group_id,inst))
                            continue
                        ym,pm,yn,pn=values; S=np.r_[ym,yn]; P=np.r_[pm,pn]; _,Scode=np.unique(S,return_inverse=True); _,Pcode=np.unique(P,return_inverse=True); correct=S==P; mi,ni=original_selections[int(r.seed)]; identity_eligible=eligible(Pcode,mi,ni); ob=stat(Scode,correct,mi,ni); zout(cp,S=Scode.astype(np.int16),P=Pcode.astype(np.int16),correct=correct,identity_observed=ob,identity_eligible=identity_eligible); a={'S':Scode,'P':Pcode,'correct':correct,'identity_observed':ob,'identity_eligible':identity_eligible}
                    same_eligibility=bool(a['identity_eligible'])==was_eligible; error=abs(float(a['identity_observed'])-reference.observed.iloc[0]) if was_eligible else 0.; valid=same_eligibility and error<1e-9
                    reproduction.append({'cell_id':cid,'status':'COMPUTED' if valid else 'NOT COMPUTED: original target eligibility/statistic not reproduced','previously_eligible':was_eligible,'identity_eligible':bool(a['identity_eligible']),'abs_error':error})
                    if not valid: invalid_groups.add((r.group_id,inst))
                    cells.append({'id':cid,'group':r.group_id,'instrument':inst,'seed':int(r.seed),'S':a['S'],'P':a['P'],'correct':a['correct'],'observed':float(a['identity_observed']),'identity_eligible':bool(a['identity_eligible'])})
                print('T4_FULL_POOL_SCORED',cid,round(time.perf_counter()-started,1),flush=True)
        groups=sorted({(c['group'],c['instrument']) for c in cells}); positions={g:j for j,g in enumerate(groups)}; npath=nullfolder/(ds+'.npz'); derived=seed('T4_joint_pool',ds)
        if npath.exists(): a=arrays(npath,['groups','draws']); assert a['groups'].tolist()==[g+'/'+i for g,i in groups]; draws=a['draws']
        else:
            draws=np.full((B,len(groups)),-np.inf); valid_releases=np.zeros((B,len(groups)),np.int8); draw_seeds=np.empty(B,np.uint32); evalpos={s:(np.random.RandomState(s).choice(nt,n,replace=False),np.random.RandomState(s).choice(ne,n,replace=False)) for s in [11,22,33]}
            for b in range(B):
                rs=seed('T4_pool_draw',ds,b); draw_seeds[b]=rs
                if ds=='uci_adult': perm=np.random.default_rng(rs).permutation(ids); tm=perm[:nt]; tn=perm[nt:]
                else: tm,tn=train_test_split(ids,train_size=nt,test_size=ne,stratify=labels,random_state=rs)
                selections={s:(tm[ix],tn[jx]) for s,(ix,jx) in evalpos.items()}; maxima={}
                for c in cells:
                    mi,ni=selections[c['seed']]
                    if not eligible(c['P'],mi,ni): continue
                    value=stat(c['S'],c['correct'],mi,ni); key=(c['group'],c['instrument'],c['seed']); maxima[key]=max(maxima.get(key,-np.inf),value)
                for (group,inst),j in positions.items():
                    values=[maxima[(group,inst,s)] for s in [11,22,33] if (group,inst,s) in maxima]; valid_releases[b,j]=len(values)
                    if len(values)==3: draws[b,j]=np.mean(values)
                if b%250==0: print('T4_DRAW',ds,b,round(time.perf_counter()-started,1),flush=True)
            zout(npath,groups=np.array([g+'/'+i for g,i in groups]),draws=draws,B=B,derived_seed=derived,draw_seeds=draw_seeds,n_valid_releases_by_draw=valid_releases,eligibility_replayed=True)
        for r in old[old.dataset==ds].itertuples():
            row={'group_id':r.group_id,'dataset':ds,'instrument':r.instrument,'mode':r.mode,'fraction':r.fraction,'epsilon':r.epsilon,'phase8_AM2':r.p_AM2,'phase8_Bonf':r.p_Bonf,'gate_pass':gatepass,'B':B,'derived_seed':derived,'master_seed':MASTER,'target_eligibility_replayed':True}; key=(r.group_id,r.instrument)
            if r.status!='COMPUTED' or key in invalid_groups or key not in positions:
                outputs.append(dict(row,status='NOT COMPUTED',reason=r.reason if r.status!='COMPUTED' else 'Full-pool target eligibility/statistic reproduction failed')); continue
            chosen=[c for c in cells if (c['group'],c['instrument'])==key and c['identity_eligible']]; values=[max(c['observed'] for c in chosen if c['seed']==s) for s in [11,22,33]]; obs=float(np.mean(values)); assert abs(obs-r.T_obs)<1e-9
            null=draws[:,positions[key]]; count=int(np.sum((null>obs)|np.isclose(null,obs,atol=1e-12,rtol=0))); p=(1+count)/(B+1); outputs.append(dict(row,status='ACCEPTED' if gatepass else 'EXPLORATORY: CALIBRATION GATE FAILED',T_obs=obs,p_joint=p,joint_reject=p<=.05,AM2_reject=r.p_AM2<=.05,Bonf_reject=r.p_Bonf<=.05,reason='',ge_count=count,n_null_draws_all_releases_evaluable=int(np.isfinite(null).sum())))
    result=pd.DataFrame(outputs); cout(result,DEST/'T4_injection.csv'); cout(pd.DataFrame(reproduction),DEST/'T4_reproduction.csv'); cout(pd.DataFrame([{'status':'NOT COMPUTED','reason':'Optional 131-configuration application not run; required calibration and injection tasks prioritized'}]),DEST/'T4_configs.csv'); jout({'gate_pass':gatepass,'n_gate_rows':len(gate),'n_failed_rows':int((~gate.gate_pass).sum()),'n_group_rows':len(result),'B':B,'master_seed':MASTER,'eligibility_replayed':True},DEST/'T4_STATUS.json')
    mout('# T9.4 joint design test\n\nGate: '+('PASS' if gatepass else 'FAIL')+'. Source: T4_calibration.csv. The sharp null fixes every record/release prediction under reassigned membership, a stronger assumption than zero average advantage. ACS/Heart replay the original utility-stratified pool split conditional on integer pool sizes. Adult code reads an official fixed split; unstratified random allocation conditional on complete-case sizes is an explicit assumption, with provenance in UCI adult.names. No claim is made to recover its original random seed.\n\nEvery candidate primary target is scored on the full dataset, including targets quarantined on the original evaluation union. On each draw, constant-predictor eligibility is recomputed on the new union and maxima are reselected. Permanent synthetic-label degeneracy and the requested Heart attribute quarantine remain fixed. If any release has no eligible target, that group draw is assigned statistic -infinity, defining a non-rejection outcome consistently with not conducting an unavailable test. Original eligible sets and statistics must reproduce within 1e-9.\n\n'+table(result)+'\n\nSource tables: T4_injection.csv, T4_reproduction.csv and nulls_v4/*.npz (including every SHA-derived pool-draw seed and draw eligibility). AM2 remains primary regardless of the gate; failed-gate joint results are exploratory. Optional configuration application NOT COMPUTED.\n',DEST/'T4_summary.md'); print('T4_COMPLETE',gatepass,len(result),flush=True)
if __name__=='__main__': main()
