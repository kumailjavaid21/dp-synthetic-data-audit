# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_s3.py --project-root D:\myproject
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
    dest=OUT/'S3_injection'; ck=dest/'checkpoints'; ck.mkdir(exist_ok=True); original=readcsv(ROOT/'outputs_v3/phase6/phase6_group_pvalues.csv'); metadata=readcsv(latest(ROOT/'outputs_v3/phase6/CELL_SCORES.csv')); seedrows=[]
    for (ds,s),g in metadata.groupby(['dataset','seed'],sort=True):
        s=int(s); oldjoint=arrays(ROOT/'outputs_v3/phase6/joint_nulls'/f'{ds}_seed{s}.npz',['strata','member']); cells=[]; reference_ids=None
        for r in g.itertuples():
            a=arrays(r.perrecord_path,['S','correct','member','observed','record_id'])
            if not np.array_equal(a['member'],oldjoint['member']): raise RuntimeError('Injection member alignment mismatch')
            if reference_ids is None: reference_ids=a['record_id']
            elif not np.array_equal(reference_ids,a['record_id']): raise RuntimeError('Injection shared-record order mismatch')
            cells.append({'config':r.cell_id,'S':a['S'],'correct':a['correct'],'member':a['member'],'observed':float(a['observed'])})
        derived=seed('S3',ds,s,'joint_profile'); ids,observed,draws,identity,dynamic=conditional_means(cells,oldjoint['strata'],10000,derived,ck/f'{ds}_seed{s}.npz'); positions={c:i for i,c in enumerate(ids)}
        for (group_id,inst),release in g.groupby(['group_id','instrument']):
            ix=[positions[c] for c in release.cell_id]; T=float(np.max(observed[ix])); TI=float(np.max(identity[ix])); null=np.max(draws[:,ix],axis=1); p,count=pvalue(null,T)
            if abs(T-TI)>=1e-9: raise RuntimeError('Injection max-statistic identity gate failed')
            seedrows.append({'group_id':group_id,'instrument':inst,'dataset':ds,'seed':s,'mode':release['mode'].iloc[0],'fraction':release.fraction.iloc[0],'epsilon':release.epsilon.iloc[0],'n_eligible_targets':len(release),'T_s':T,'identity_T':TI,'identity_abs_error':abs(T-TI),'p_s':p,'ge_count':count,'B':10000,'master_seed':MASTER,'derived_seed':derived,'strata':'same cached joint sensitive profile as phase6','target_selection':'maximum reselected in every draw'})
        print('S3 completed split',ds,s,flush=True)
    seeds=pd.DataFrame(seedrows); cout(seeds,dest/'S3_seed_pvalues.csv'); rows=[]
    for r in original.itertuples():
        row={'group_id':r.group_id,'instrument':r.instrument,'mode':r.mode,'fraction':r.fraction,'dataset':r.dataset,'epsilon':r.epsilon,'phase6_p':r.p_hat_exact,'phase6_T_obs':r.T_group_obs,'phase6_verdict':bool(r.p_hat_exact<=.05) if r.status=='COMPUTED' else 'NOT COMPUTED','B_per_seed':10000,'master_seed':MASTER}
        if r.status!='COMPUTED': row.update(status='NOT COMPUTED',reason=r.reason,p_AM2=np.nan,p_Bonf=np.nan,S=0,AM2_verdict='NOT COMPUTED',Bonf_verdict='NOT COMPUTED'); rows.append(row); continue
        g=seeds[(seeds.group_id==r.group_id)&(seeds.instrument==r.instrument)].sort_values('seed')
        if len(g)!=3: row.update(status='NOT COMPUTED',reason='Missing a seed-level injection statistic',p_AM2=np.nan,p_Bonf=np.nan,S=len(g),AM2_verdict='NOT COMPUTED',Bonf_verdict='NOT COMPUTED'); rows.append(row); continue
        am,bf=combine(g.p_s); T=float(g.T_s.mean()); err=abs(T-r.T_group_obs)
        if err>=1e-9: raise RuntimeError('Injection group observed statistic differs from phase6')
        row.update(status='COMPUTED',reason='',S=len(g),T_obs=T,observed_abs_error=err,p_AM2=am,p_Bonf=bf,AM2_verdict=am<=.05,Bonf_verdict=bf<=.05,AM2_agrees_phase6=(am<=.05)==(r.p_hat_exact<=.05),identity_max_abs_error=float(g.identity_abs_error.max()))
        for x in g.itertuples(): row[f'p_seed{x.seed}']=x.p_s; row[f'T_seed{x.seed}']=x.T_s
        rows.append(row)
    result=pd.DataFrame(rows); cout(result,dest/'S3_group_pvalues.csv'); computed=result[result.status=='COMPUTED']; claim=[]; floors=[]; assertions=readcsv(ROOT/'outputs_v3/phase6/CLAIM_CHECK.csv')
    for ds in sorted(result.dataset.unique()):
        part=computed[(computed.dataset==ds)&(computed['mode']=='M1')]; at25=part[part.fraction==.25]; positive=part[part.p_AM2<=.05]; old=assertions[assertions.dataset==ds].iloc[0]
        claim.append({'dataset':ds,'fraction':.25,'some_instrument_rejects_AM2':bool((at25.p_AM2<=.05).any()),'all_validity_assertions_pass':bool(old.all_assertions_pass),'mem_AM2':float(at25[at25.instrument=='mem'].p_AM2.iloc[0]) if (at25.instrument=='mem').any() else np.nan,'attr_AM2':float(at25[at25.instrument=='attr'].p_AM2.iloc[0]) if (at25.instrument=='attr').any() else np.nan})
        anypositive=computed[(computed.dataset==ds)&(computed['mode']!='control')&(computed.p_AM2<=.05)]
        floors.append({'dataset':ds,'smallest_M1_f_AM2':float(positive.fraction.min()) if len(positive) else np.nan,'smallest_any_injection_f_AM2':float(anypositive.fraction.min()) if len(anypositive) else np.nan,'old_phase6_smallest_M1_f':.1})
    cout(pd.DataFrame(claim),dest/'S3_claim_f025.csv'); cout(pd.DataFrame(floors),dest/'S3_detection_floors.csv'); controls=computed[computed['mode']=='control']; adult=controls[(controls.dataset=='uci_adult')&(controls.epsilon==2.)&(controls.instrument=='mem')].iloc[0]
    summary={'n_group_instrument_rows':len(result),'n_computed':len(computed),'n_quarantined':len(result)-len(computed),'n_evaluable_controls':len(controls),'n_control_rejections_AM2':int((controls.p_AM2<=.05).sum()),'n_control_rejections_Bonf':int((controls.p_Bonf<=.05).sum()),'n_datasets_flagged_f025_AM2':int(pd.DataFrame(claim).some_instrument_rejects_AM2.sum()),'f025_every_dataset_flagged_AM2':bool(pd.DataFrame(claim).some_instrument_rejects_AM2.all()),'adult_eps2_mem_AM2':adult.p_AM2,'adult_eps2_mem_Bonf':adult.p_Bonf,'adult_eps2_phase6_p':adult.phase6_p,'adult_eps2_still_rejects_AM2':bool(adult.p_AM2<=.05),'n_AM2_decision_changes_vs_phase6':int((~computed.AM2_agrees_phase6.astype(bool)).sum()),'max_identity_abs_error':float(seeds.identity_abs_error.max()),'max_phase6_observed_abs_error':float(computed.observed_abs_error.max()),'master_seed':MASTER,'B_per_seed':10000}; jout(summary,dest/'S3_summary.json'); print(result[['mode','fraction','dataset','epsilon','instrument','p_AM2','p_Bonf','phase6_p','AM2_verdict']].to_string(index=False),flush=True); print(summary,flush=True)

if __name__=='__main__': main()
