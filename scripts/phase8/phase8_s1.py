# Produces: outputs_v3/phase8/; original algorithms retained.
# Run: python scripts/phase8/phase8_s1.py --project-root D:\myproject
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
import itertools
from phase8_common import *
from phase5_defs import load_defs,COPIES
from dp_tabaudit.datasets import get_dataset
import analysis_10e as AE

def jaccard(a,b): return len(a&b)/len(a|b) if a|b else 1.

def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); P4=load_defs('phase4.py','if "--smoke" in sys.argv'); panel=readcsv(ROOT/'outputs_v3/phase5/T2_attr_panel/T2_attr_panel_reproduced.csv'); datasets=sorted(panel.dataset.unique()); primaryseeds=sorted(map(int,panel.seed.unique())); raw={}
    for ds in datasets:
        d=get_dataset(ds); raw[ds]=(d.load_train(),d.load_test())
    records={}; metadata=[]
    def sample_ids(ds,s,fn):
        tr,te=raw[ds]; m,n=fn(ds,s); rm=tr.sample(n=len(m),random_state=s).reset_index(drop=True); rn=te.sample(n=len(n),random_state=s).reset_index(drop=True)
        if not rm.equals(m) or not rn.equals(n): raise RuntimeError('Original split reconstruction mismatch')
        mi=tr.sample(n=len(m),random_state=s).index.to_numpy(); ni=te.sample(n=len(n),random_state=s).index.to_numpy()+len(tr)
        return set(map(int,mi)),set(map(int,ni))
    for ds in datasets:
        for s in primaryseeds:
            ids=sample_ids(ds,s,C['splits']); mem=sample_ids(ds,s,AE.load_splits)
            if ids!=mem: raise RuntimeError('Primary instruments use different evaluation IDs')
            records[('primary',ds,s)]=ids
            metadata.append({'cohort':'primary','dataset':ds,'seed':s,'n_member_eval':len(ids[0]),'n_nonmember_eval':len(ids[1]),'train_pool_n':len(raw[ds][0]),'test_pool_n':len(raw[ds][1]),'primary_instruments_same_records':True})
    broken=readcsv(ROOT/'outputs_v3/phase4/broken_instruments.csv')
    for ds,s in broken[['dataset','seed']].drop_duplicates().itertuples(index=False,name=None):
        s=int(s); ids=sample_ids(ds,s,P4['splits']); records[('phase4_broken_and_controls',ds,s)]=ids; metadata.append({'cohort':'phase4_broken_and_controls','dataset':ds,'seed':s,'n_member_eval':len(ids[0]),'n_nonmember_eval':len(ids[1]),'train_pool_n':len(raw[ds][0]),'test_pool_n':len(raw[ds][1])})
    cells=readcsv(latest(ROOT/'outputs_v3/phase6/CELL_SCORES.csv'))
    for (ds,s),g in cells.groupby(['dataset','seed']):
        s=int(s); expected=sample_ids(ds,s,C['splits']); ref=None
        for path in g.perrecord_path:
            a=arrays(path,['record_id','member']); rid=a['record_id']; m=a['member']; ids=[]
            for group in [m,~m]: ids.append(set(int(str(v).split(':')[1])+(len(raw[ds][0]) if str(v).startswith('test:') else 0) for v in rid[group]))
            ids=tuple(ids)
            if ids!=expected: raise RuntimeError('Injection cached IDs disagree with source sampler')
            if ref is None: ref=ids
            elif ids!=ref: raise RuntimeError('Injection releases sharing seed disagree on records')
        records[('phase5_6_injection_and_controls',ds,s)]=ref; metadata.append({'cohort':'phase5_6_injection_and_controls','dataset':ds,'seed':s,'n_member_eval':len(ref[0]),'n_nonmember_eval':len(ref[1]),'train_pool_n':len(raw[ds][0]),'test_pool_n':len(raw[ds][1])})
    plan=readj(ROOT/'outputs_v3/phase7/C_replicate/C_plan.json')
    for s in plan['new_split_seeds']:
        a=arrays(ROOT/'outputs_v3/phase7/C_replicate/splits'/f'seed{s}.npz',['evaluation_member_ids','evaluation_nonmember_ids','member_pool_record_ids','nonmember_pool_record_ids']); ids=(set(map(int,a['evaluation_member_ids'])),set(map(int,a['evaluation_nonmember_ids']))); records[('phase7_fresh','uci_dropout',int(s))]=ids; metadata.append({'cohort':'phase7_fresh','dataset':'uci_dropout','seed':s,'n_member_eval':len(ids[0]),'n_nonmember_eval':len(ids[1]),'train_pool_n':len(a['member_pool_record_ids']),'test_pool_n':len(a['nonmember_pool_record_ids'])})
    rows=[]; summaries=[]; meta=pd.DataFrame(metadata)
    for (cohort,ds),g in meta.groupby(['cohort','dataset']):
        group=[]
        for s,t in itertools.combinations(sorted(g.seed.astype(int)),2):
            ma,na=records[(cohort,ds,s)]; mb,nb=records[(cohort,ds,t)]; row={'cohort':cohort,'dataset':ds,'seed_a':s,'seed_b':t,'member_jaccard':jaccard(ma,mb),'nonmember_jaccard':jaccard(na,nb),'member_intersection':len(ma&mb),'nonmember_intersection':len(na&nb),'members_identical':ma==mb,'heldout_identical':na==nb}; rows.append(row); group.append(row)
        summaries.append({'cohort':cohort,'dataset':ds,'n_seeds':len(g),'n_eval_members':int(g.n_member_eval.iloc[0]),'n_eval_nonmembers':int(g.n_nonmember_eval.iloc[0]),'train_pool_n':int(g.train_pool_n.iloc[0]),'test_pool_n':int(g.test_pool_n.iloc[0]),'heldout_identical_across_seeds':all(r['heldout_identical'] for r in group),'min_member_jaccard':min(r['member_jaccard'] for r in group),'max_member_jaccard':max(r['member_jaccard'] for r in group),'min_nonmember_jaccard':min(r['nonmember_jaccard'] for r in group),'max_nonmember_jaccard':max(r['nonmember_jaccard'] for r in group)})
    cross=[]
    for s in primaryseeds:
        for t in plan['new_split_seeds']:
            ma,na=records[('primary','uci_dropout',s)]; mb,nb=records[('phase7_fresh','uci_dropout',int(t))]; cross.append({'dataset':'uci_dropout','primary_seed':s,'fresh_seed':t,'member_jaccard':jaccard(ma,mb),'nonmember_jaccard':jaccard(na,nb),'heldout_identical':na==nb,'nonmember_intersection':len(na&nb)})
    dest=OUT/'S1_split_audit'; cout(pd.DataFrame(rows),dest/'S1_overlap.csv'); cout(pd.DataFrame(summaries),dest/'S1_cohorts.csv'); cout(pd.DataFrame(cross),dest/'S1_fresh_vs_primary.csv'); cout(meta,dest/'S1_split_metadata.csv')
    quotes=[]
    for file,needles in [(COPIES/'phase2c_C.py',['def splits(ds,seed):','tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))','tr.sample(n=n,random_state=seed)']),(ROOT/'scripts/analysis_10e.py',['def load_splits','train.sample(n=min(n_target']),(ROOT/'scripts/v3_revision/phase7_c.py',['def fresh_split','tr,te=train_test_split','C[\'_cache\'][\'uci_dropout\']'])]:
        lines=checked(file).read_text(encoding='utf-8').splitlines()
        for needle in needles:
            found=[i for i,l in enumerate(lines) if needle in l]
            if found: quotes.append({'path':str(file),'line':found[0]+1,'code':lines[found[0]].strip()})
    cout(pd.DataFrame(quotes),dest/'S1_code_locations.csv')
    text='# S1 split audit\n\n'+table(pd.DataFrame(summaries))+'\n\nSource: `'+str(dest/'S1_cohorts.csv')+'`; all pairwise values: `'+str(dest/'S1_overlap.csv')+'`.\n\nThe primary grid loads fixed preprocessed training and test files. A release seed samples balanced evaluation sets from those fixed pools; it does not reassign record membership. When a pool fits below the evaluation cap, all of its records recur at every seed, in a different order. Larger pools produce overlapping seeded subsamples. The phase4 broken/control and phase5/6 injection/control cohorts use the same type of sampler. Phase7 instead redrew the underlying utility-stratified membership partition, then reused the unchanged evaluation sampler within the new pools. Its held-out sets overlap but are not identical to each other or to the primary holdout; shared source observations should not be described as disjoint independent data.\n\nFresh versus primary comparisons: `'+str(dest/'S1_fresh_vs_primary.csv')+'`. Thus an identical held-out set cannot explain the Phase7 Course result; the robust combination is still applied as requested.\n\nSource code locations:\n\n'+table(pd.DataFrame(quotes))+'\n'
    mout(text,dest/'S1_summary.md'); jout({'datasets':datasets,'primary_seeds':primaryseeds,'n_pairwise_rows':len(rows),'fresh_reuses_identical_primary_holdout':any(r['heldout_identical'] for r in cross),'max_primary_instrument_record_difference':0,'n_missing_perrecord_inputs':0},dest/'S1_summary.json'); print(pd.DataFrame(summaries).to_string(index=False),flush=True); print('S1 COMPLETE',flush=True)

if __name__=='__main__': main()
