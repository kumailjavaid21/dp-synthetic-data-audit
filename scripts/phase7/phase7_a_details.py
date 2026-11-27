# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_a_details.py --project-root D:\myproject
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
from phase7_instruments import C

def main():
    dest=OUT/'A_characterize'; cells=pd.read_csv(dest/'A_cells.csv'); count=pd.read_csv(dest/'A_actual_class_counts.csv',dtype={'Nacionality':str}); contrib=pd.read_csv(dest/'A_class_contributions.csv',dtype={'scored_class':str}); codes=[]; centered=[]; support=[]; allm=set(); alln=set()
    for s in sorted(cells.seed.unique()):
        tr,te=C['splits']('uci_dropout',int(s)); rawtr,rawte=C['_cache']['uci_dropout']; mi=rawtr.sample(n=len(tr),random_state=int(s)).index; ni=rawte.sample(n=len(te),random_state=int(s)).index; allm.update(map(int,mi)); alln.update(map(int,ni)); S=np.asarray(C['label_str'](tr,'Nacionality'),dtype=str); N=np.asarray(C['label_str'](te,'Nacionality'),dtype=str); cm=dict(zip(*np.unique(S,return_counts=True))); cn=dict(zip(*np.unique(N,return_counts=True))); rare=[c for c in np.unique(np.r_[S,N]) if cm.get(c,0)<5]
        support.append({'seed':int(s),'n_members':len(S),'n_nonmembers':len(N),'n_member_classes':len(cm),'n_nonmember_classes':len(cn),'n_real_union_classes':len(np.unique(np.r_[S,N])),'majority_member_share':max(cm.values())/len(S),'majority_nonmember_share':max(cn.values())/len(N),'n_member_records_in_classes_lt5_members':int(np.isin(S,rare).sum()),'n_nonmember_records_in_classes_lt5_members':int(np.isin(N,rare).sum()),'majority_member_category':max(cm,key=cm.get),'majority_nonmember_category':max(cn,key=cn.get)})
    cout(pd.DataFrame(support),dest/'A_split_support.csv'); jout({'n_distinct_original_member_evaluation_records':len(allm),'n_distinct_original_nonmember_evaluation_records':len(alln),'test_records_shared_across_every_primary_seed':True,'primary_member_pool_size':len(rawtr),'primary_nonmember_pool_size':len(rawte),'n_seeds':len(support)},dest/'A_distinct_records.json')
    for r in cells.itertuples():
        if r.status!='evaluated': continue
        with np.load(r.cache_path,allow_pickle=False) as z: a={k:z[k] for k in z.files}
        m=a['member']; S=a['S']; P=a['P']; raw=a['true_sensitive']; sem=a['semantic_prediction']
        for name,lab,vals in [('member_truth',S[m],raw[m]),('nonmember_truth',S[~m],raw[~m]),('synthetic_prediction',P,sem)]:
            pairs=pd.DataFrame({'code':lab,'actual_value':vals}).drop_duplicates()
            for v in pairs.itertuples(): codes.append({'instrument':r.instrument,'epsilon':r.epsilon,'seed':r.seed,'cell_id':r.cell_id,'dictionary':name,'scored_label':v.code,'actual_Nacionality':v.actual_value})
        if r.instrument=='attribute':
            km=len(np.unique(S[m])); kn=len(np.unique(S[~m])); correct=S==P
            for cl in np.unique(S):
                ix=S==cl; nm=int(m[ix].sum()); nn=int((~m[ix]).sum()); recall=correct[ix].mean(); expected=recall*((1/km if nm else 0)-(1/kn if nn else 0)); cc=contrib[(contrib.cell_id==r.cell_id)&(contrib.scored_class==cl)].iloc[0]
                centered.append({'cell_id':r.cell_id,'epsilon':r.epsilon,'seed':r.seed,'Nacionality':cl,'n_members':nm,'n_nonmembers':nn,'raw_advantage_contribution':cc.advantage_contribution,'expected_null_contribution':expected,'excess_over_null_contribution':cc.advantage_contribution-expected})
    cout(pd.DataFrame(codes),dest/'A_encoding_dictionaries.csv'); centered=pd.DataFrame(centered); cout(centered,dest/'A_attribute_class_null_centres.csv'); n=int((cells.instrument.eq('attribute')&cells.status.eq('evaluated')).sum()); agg=centered.groupby('Nacionality')[['raw_advantage_contribution','expected_null_contribution','excess_over_null_contribution']].sum()/n; cout(agg.reset_index().sort_values('excess_over_null_contribution',ascending=False),dest/'A_attribute_centered_class_contributions.csv')
    summaries=[]
    for inst,g in cells.groupby('instrument'):
        good=g[g.status=='evaluated']; path=OUT/'B_reproduce'/f'B_null_{inst}.npz'
        with np.load(path,allow_pickle=False) as z: null=z['draws']
        summaries.append({'instrument':inst,'planned_cells':len(g),'evaluated_cells':len(good),'quarantined_cells':int(g.status.ne('evaluated').sum()),'raw_mean_advantage':good.observed.mean(),'null_mean':null.mean(),'excess_over_MC_null_mean':good.observed.mean()-null.mean(),'semantic_recoded_mean_advantage':good.semantic_observed.mean(),'total_false_coded_matches_across_evaluation_cells':int(good.n_false_coded_matches.sum()),'min_n_synth_classes':int(good.n_synth_classes.min()),'max_n_synth_classes':int(good.n_synth_classes.max()),'n_synthetic_labels_dropped_by_primary_public_filter':int(good.n_actual_labels_dropped_by_primary_schema.sum())})
    cout(pd.DataFrame(summaries),dest/'A_key_metrics.csv'); print(summaries,flush=True)

if __name__=='__main__': main()
