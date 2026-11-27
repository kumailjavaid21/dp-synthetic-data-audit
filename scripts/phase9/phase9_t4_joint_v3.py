# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t4_joint_v3.py --project-root D:\myproject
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
from phase5_defs import load_defs
from t4_evaluate import mem,attr
from threadpoolctl import threadpool_limits
from sklearn.model_selection import train_test_split
import analysis_10e as AE
DEST=OUT/'T4_jointtest'; B=4999


def stat(S,c,mi,ni):
    k=int(S.max())+1; mm=np.bincount(S[mi],minlength=k); nn=np.bincount(S[ni],minlength=k); cm=np.bincount(S[mi],weights=c[mi],minlength=k); cn=np.bincount(S[ni],weights=c[ni],minlength=k)
    return float(np.mean(cm[mm>0]/mm[mm>0])-np.mean(cn[nn>0]/nn[nn>0]))


def main():
    rates=readcsv(latest(OUT/'T3_nullsim/T3_rejection_rates.csv')); gate=rates[rates.method=='joint_design'].copy(); gate['overall_gate_pass']=bool(gate.gate_pass.all() and len(gate)==192); cout(gate,DEST/'T4_calibration.csv'); gatepass=bool(gate.gate_pass.all() and len(gate)==192)
    # Gate is prespecified; failed-gate applications remain exploratory.
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); metadata=readcsv(latest(ROOT/'outputs_v3/phase6/CELL_SCORES.csv')); plan=readcsv(ROOT/'outputs_v3/phase6/RELEASE_PLAN.csv'); old=readcsv(ROOT/'outputs_v3/phase8/S3_injection/S3_group_pvalues.csv'); ck=DEST/'outcomes'; ck.mkdir(exist_ok=True); nullfolder=DEST/'nulls'; nullfolder.mkdir(exist_ok=True); outputs=[]; reproduction=[]
    for ds,dsmeta in metadata.groupby('dataset',sort=True):
        tr=readcsv(ROOT/f'data/processed/{ds}/train.csv'); te=readcsv(ROOT/f'data/processed/{ds}/test.csv'); pool=pd.concat([tr,te],ignore_index=True); nt=len(tr); ne=len(te); n=min(5000,nt,ne); indexes=np.arange(len(pool)); labels=pool[readj(ROOT/f'data/processed/{ds}/meta.json')['label_col']].to_numpy(); cells=[]; started=time.perf_counter()
        for r in dsmeta.itertuples():
            cp=ck/(r.cell_id+'.npz')
            if cp.exists(): a=arrays(cp,['S','correct','identity_observed'])
            else:
                pr=plan[plan.release_id==r.release_id].iloc[0]; syn=readcsv(pr.synth_path)
                with threadpool_limits(limits=2): values=mem(AE,ds,r.target,syn,tr,te,int(r.seed)) if r.instrument=='mem' else attr(C,ds,r.target,syn,tr,te)
                if values is None: raise RuntimeError('Previously eligible full-pool target cannot be scored: '+r.cell_id)
                ym,pm,yn,pn=values; S=np.r_[ym,yn]; _,codes=np.unique(S,return_inverse=True); correct=np.r_[ym==pm,yn==pn]; mi=tr.sample(n=n,random_state=int(r.seed)).index.to_numpy(); ni=nt+te.sample(n=n,random_state=int(r.seed)).index.to_numpy(); observed=stat(codes,correct,mi,ni)
                if abs(observed-r.observed)>=1e-9:
                    reproduction.append({'cell_id':r.cell_id,'status':'NOT COMPUTED','reason':'Full-pool scoring does not reproduce the original sampled-pool statistic; likely label-coding support dependence','abs_error':abs(observed-r.observed)}); continue
                zout(cp,S=codes.astype(np.int16),correct=correct,identity_observed=observed); a={'S':codes,'correct':correct,'identity_observed':observed}
            reproduction.append({'cell_id':r.cell_id,'status':'COMPUTED','abs_error':abs(float(a['identity_observed'])-r.observed)}); cells.append({'id':r.cell_id,'group':r.group_id,'instrument':r.instrument,'seed':int(r.seed),'S':a['S'],'correct':a['correct'],'observed':float(a['identity_observed'])})
        groups=sorted({(x['group'],x['instrument']) for x in cells}); npath=nullfolder/(ds+'.npz'); derived=seed('T4_joint_pool',ds)
        if npath.exists(): cached=arrays(npath,['groups','draws']); assert cached['groups'].tolist()==[g+'/'+i for g,i in groups]; draws=cached['draws']
        else:
            draws=np.zeros((B,len(groups))); rng=np.random.default_rng(derived); evalpos={s:(np.random.RandomState(s).choice(nt,n,replace=False),np.random.RandomState(s).choice(ne,n,replace=False)) for s in [11,22,33]}
            positions={g:j for j,g in enumerate(groups)}
            recorded_draw_seeds=np.empty(B,dtype=np.uint32)
            for b in range(B):
                rs=seed('T4_pool_draw',ds,b); recorded_draw_seeds[b]=rs
                # ACS/Heart preprocessors use a utility-stratified 70/30 split.
                # Adult loads an official split: random allocation conditional on
                # complete-case pool sizes is an explicit external assumption.
                if ds=='uci_adult': perm=np.random.default_rng(rs).permutation(indexes); tm=perm[:nt]; tn=perm[nt:]
                else: tm,tn=train_test_split(indexes,train_size=nt,test_size=ne,stratify=labels,random_state=rs)
                selections={s:(tm[ix],tn[jx]) for s,(ix,jx) in evalpos.items()}; maxima={}
                for c in cells:
                    mi,ni=selections[c['seed']]; value=stat(c['S'],c['correct'],mi,ni); key=(c['group'],c['instrument'],c['seed']); maxima[key]=max(maxima.get(key,-np.inf),value)
                for (group,inst),j in positions.items():
                    values=[maxima[(group,inst,s)] for s in [11,22,33] if (group,inst,s) in maxima]; draws[b,j]=np.mean(values)
                if b%250==0: print('T4_DRAWS',ds,b,'seconds',round(time.perf_counter()-started,1),flush=True)
            zout(npath,groups=np.array([g+'/'+i for g,i in groups]),draws=draws,B=B,derived_seed=derived,draw_seeds=recorded_draw_seeds)
        for r in old[old.dataset==ds].itertuples():
            row={'group_id':r.group_id,'dataset':ds,'instrument':r.instrument,'mode':r.mode,'fraction':r.fraction,'epsilon':r.epsilon,'phase8_AM2':r.p_AM2,'phase8_Bonf':r.p_Bonf,'gate_pass':gatepass,'B':B,'derived_seed':derived,'master_seed':MASTER}
            matching=[c for c in cells if c['group']==r.group_id and c['instrument']==r.instrument]; wanted=dsmeta[(dsmeta.group_id==r.group_id)&(dsmeta.instrument==r.instrument)]
            if r.status!='COMPUTED' or len(matching)!=len(wanted) or len({c['seed'] for c in matching})!=3:
                outputs.append(dict(row,status='NOT COMPUTED',reason=r.reason if r.status!='COMPUTED' else 'Full-record scoring reproduction failed for an eligible target')); continue
            obs=np.mean([max(c['observed'] for c in matching if c['seed']==s) for s in [11,22,33]]); assert abs(obs-r.T_obs)<1e-9
            j=groups.index((r.group_id,r.instrument)); count=int(np.sum((draws[:,j]>obs)|np.isclose(draws[:,j],obs,atol=1e-12,rtol=0))); p=(1+count)/(B+1); outputs.append(dict(row,status='ACCEPTED' if gatepass else 'EXPLORATORY: CALIBRATION GATE FAILED',T_obs=obs,p_joint=p,joint_reject=p<=.05,AM2_reject=r.p_AM2<=.05,Bonf_reject=r.p_Bonf<=.05,reason='',ge_count=count))
    result=pd.DataFrame(outputs); cout(result,DEST/'T4_injection.csv'); cout(pd.DataFrame(reproduction),DEST/'T4_reproduction.csv'); cout(pd.DataFrame([{'status':'NOT COMPUTED','reason':'Optional 131-configuration application not run; required injection and calibration tasks prioritized within the stated scope'}]),DEST/'T4_configs.csv'); jout({'gate_pass':gatepass,'n_gate_rows':len(gate),'n_failed_rows':int((~gate.gate_pass).sum()),'n_group_rows':len(result),'B':B,'master_seed':MASTER},DEST/'T4_STATUS.json')
    mout('# T9.4 design-based joint randomization\n\nThe statistic holds all record/release predictions fixed under a sharp membership-invariance null. Every draw re-randomizes the common pool allocation, then replays each seed evaluation sampler and reselects target maxima within each release. This is a stronger sharp null than a zero average advantage; outcomes are imputed from their observed fixed record/release values under that assumption.\n\nACS and Heart preprocessing calls train_test_split with utility stratification and 70/30 allocation (fetch_acs_pums.py and fetch_uci_heart_disease.py). Replays preserve observed integer pool sizes. Adult preprocessing loads the official adult.data/adult.test split and does not randomize it; unconditional random allocation of complete cases conditional on pool sizes is an explicit assumption, supported only by UCI documentation describing the original random split. Adult is not utility-stratified here.\n\nCalibration gate: '+('PASS' if gatepass else 'FAIL')+'. The gate checks every T3 design/target/instrument at both requested alpha levels; failed-gate applications are exploratory and cannot replace AM2.\n\n'+table(result)+'\n\nSources: T4_calibration.csv, T4_injection.csv, T4_reproduction.csv and null checkpoints. AM2 and Bonferroni remain reported regardless of the gate. Optional configuration application: NOT COMPUTED.\n',DEST/'T4_summary.md')
if __name__=='__main__': main()
