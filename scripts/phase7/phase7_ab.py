# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_ab.py --project-root D:\myproject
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
import warnings
warnings.filterwarnings('ignore')
from phase7_common import *
from phase7_instruments import C,score,joint_test,bootstrap
from phase5_common import adjust

def main():
    dest=OUT/'A_characterize'; ck=dest/'perrecord'; ck.mkdir(exist_ok=True)
    panel=pd.read_csv(ROOT/'outputs_v3/phase5/T2_attr_panel/T2_attr_panel_reproduced.csv'); panel=panel[panel.dataset=='uci_dropout']
    oldattrpath=latest(ROOT/'outputs_v3/phase5/T3_multiplicity/T3_config_pvalues_attribute.csv'); oldmempath=latest(ROOT/'outputs_v3/phase5/T3_multiplicity/T3_config_pvalues_memorization.csv')
    oldattr=pd.read_csv(oldattrpath); oldmem=pd.read_csv(oldmempath); negative=oldattr[(oldattr.dataset=='uci_dropout')&(oldattr.generator=='mst')&(oldattr.sensitive_attr!='Nacionality')].copy(); negative['distance_from_half']=(negative.p_raw-.5).abs(); neg=negative.sort_values('distance_from_half').iloc[0]
    jout({'target':neg.sensitive_attr,'old_T3_p':neg.p_raw,'old_T3_T_obs':neg.T_obs,'source':str(oldattrpath)},OUT/'C_replicate/NEGATIVE_CONTROL_PLAN.json')
    configs=[('attribute','mst'),('memorization','dp_aim')]; allcells=[]; classrows=[]; rawrows=[]; aliases=[]; items_by={}; seedrows=[]
    for inst,gen in configs:
        familyref=oldattr if inst=='attribute' else oldmem; ref=familyref[(familyref.dataset=='uci_dropout')&(familyref.generator==gen)&(familyref.sensitive_attr=='Nacionality')].iloc[0]
        items=[]
        for r in panel[(panel.generator==gen)&(panel.sensitive_attr=='Nacionality')].itertuples():
            tr,te=C['splits']('uci_dropout',int(r.seed)); path=ROOT/'outputs_v2/grid/uci_dropout'/gen/f'eps{r.epsilon}'/f'seed{r.seed}'/'synth.csv'; cell_id=f'{inst}_{gen}_eps{r.epsilon}_seed{r.seed}'; row={'instrument':inst,'generator':gen,'target':'Nacionality','epsilon':r.epsilon,'seed':int(r.seed),'cell_id':cell_id,'synth_path':str(path),'n_members':len(tr),'n_nonmembers':len(te)}
            if not path.exists(): row['status']='skipped_release'; allcells.append(row); continue
            syn=pd.read_csv(path); cache=ck/(cell_id+'.npz')
            if cache.exists():
                with np.load(cache,allow_pickle=False) as z: data={k:z[k] for k in z.files}
                a={k:(v.item() if v.ndim==0 else v) for k,v in data.items()}
            else:
                a=score(syn,tr,te,'Nacionality',inst,int(r.seed)); zout(cache,**a)
            row.update({k:a[k] for k in ['status','observed','n_pred_classes','n_synth_classes','n_synth_outside_real_schema','n_false_coded_matches','semantic_observed'] if k in a}); row['cache_path']=str(cache)
            sm=np.asarray(C['label_str'](tr,'Nacionality'),dtype=str); sn=np.asarray(C['label_str'](te,'Nacionality'),dtype=str); ss=np.asarray(C['label_str'](syn,'Nacionality'),dtype=str); raw=np.r_[sm,sn]; member=np.arange(len(raw))<len(sm); real_classes=np.unique(raw)
            cm=dict(zip(*np.unique(sm,return_counts=True))); cn=dict(zip(*np.unique(sn,return_counts=True))); rare=[c for c in real_classes if cm.get(c,0)<5]
            row.update(n_real_classes=len(real_classes),n_member_classes=len(cm),n_nonmember_classes=len(cn),majority_member_share=max(cm.values())/len(sm),majority_nonmember_share=max(cn.values())/len(sn),majority_synth_share=float(pd.Series(ss).value_counts(normalize=True).max()),rare_lt5_member_records=int(np.isin(sm,rare).sum()),rare_lt5_nonmember_records=int(np.isin(sn,rare).sum()),n_actual_labels_merged_by_primary_schema=0,n_actual_labels_dropped_by_primary_schema=0)
            for c in np.unique(np.r_[raw,ss]): rawrows.append({**{k:row[k] for k in ['instrument','generator','epsilon','seed','cell_id']},'Nacionality':c,'n_members':cm.get(c,0),'n_nonmembers':cn.get(c,0),'n_synthetic':int((ss==c).sum()),'fewer_than_5_members':cm.get(c,0)<5})
            if a['status']=='evaluated':
                S=a['S']; P=a['P']; m=a['member']; correct=S==P; km=len(np.unique(S[m])); kn=len(np.unique(S[~m])); total=0.
                for c in np.unique(S):
                    im=m&(S==c); inn=(~m)&(S==c); nm=int(im.sum()); nn=int(inn.sum()); rm=float(correct[im].mean()) if nm else np.nan; rn=float(correct[inn].mean()) if nn else np.nan; contrib=(rm/km if nm else 0)-(rn/kn if nn else 0); total+=contrib
                    classrows.append({**{k:row[k] for k in ['instrument','generator','epsilon','seed','cell_id']},'scored_class':c,'real_member_categories':','.join(np.unique(raw[im])),'real_nonmember_categories':','.join(np.unique(raw[inn])),'n_members':nm,'n_nonmembers':nn,'recall_member':rm,'recall_nonmember':rn,'member_macro_classes':km,'nonmember_macro_classes':kn,'advantage_contribution':contrib,'rare_member_class':nm<5,'rare_nonmember_class':nn<5})
                if abs(total-a['observed'])>1e-9: raise RuntimeError('Class decomposition gate failed')
                item={**row,'observed':float(a['observed'])}; items.append(item)
                pairs=pd.DataFrame({'scored_label':S,'true_label':raw,'member':m}).drop_duplicates()
                for x in pairs.itertuples(index=False): aliases.append({**{k:row[k] for k in ['instrument','generator','epsilon','seed','cell_id']},'scored_label':x.scored_label,'true_label':x.true_label,'group':'member' if x.member else 'nonmember'})
            allcells.append(row)
        result,draws,cellp,seeds=joint_test(items,B=20000,stream='B_primary'); seedrows.extend(seeds); result.update(instrument=inst,generator=gen,target='Nacionality',old_T3_p=float(ref.p_raw),old_T3_T_obs=float(ref.T_obs),observed_reproduction_error=abs(result['T_obs']-float(ref.T_obs)),old_T3_source=str(oldattrpath if inst=='attribute' else oldmempath));
        if result['observed_reproduction_error']>=1e-9: raise RuntimeError('T3 observed configuration gate failed')
        if inst=='attribute':
            repl=oldattr.copy(); ix=(repl.dataset=='uci_dropout')&(repl.generator=='mst')&(repl.sensitive_attr=='Nacionality'); repl.loc[ix,'p_raw']=result['p_hat']; repl['Holm_updated'],_=adjust(repl.p_raw); cout(repl,OUT/'B_reproduce/B_attribute_family_updated.csv'); result['Holm_adjusted_family']=float(repl.loc[ix,'Holm_updated'].iloc[0]); result['Holm_significant_005']=result['Holm_adjusted_family']<=.05
        ci,b=bootstrap(items,'original_'+inst); result.update({'original_'+k:v for k,v in ci.items()}); zout(OUT/'B_reproduce'/f'B_null_{inst}.npz',draws=draws,observed=result['T_obs']); jout(result,OUT/'B_reproduce'/f'B_{inst}_checkpoint.json')
        for row in allcells:
            if row['instrument']==inst and row['cell_id'] in cellp: row['per_cell_p']=cellp[row['cell_id']]['p_hat']
        variants=[]
        for v in ['merge_lt5','common_ge5','semantic_primary','semantic_merge_lt5','semantic_common_ge5']:
            rr,nd,_,sd=joint_test(items,B=20000,variant_name=v,stream='B_primary'); rr.update(instrument=inst,generator=gen,target='Nacionality',interpretation='descriptive sensitivity only; primary result unchanged'); variants.append(rr); seedrows.extend(sd)
        cout(pd.DataFrame(variants),dest/f'A_sensitivity_{inst}.csv'); items_by[inst]=items; print('FINISHED',inst,result,flush=True)
    cells=pd.DataFrame(allcells); cout(cells,dest/'A_cells.csv'); cout(pd.DataFrame(rawrows),dest/'A_actual_class_counts.csv'); cout(pd.DataFrame(classrows),dest/'A_class_contributions.csv'); cout(pd.DataFrame(aliases),dest/'A_encoding_aliases.csv'); cout(pd.DataFrame(seedrows),OUT/'B_reproduce/B_seeds.csv')
    bb=[json.loads((OUT/'B_reproduce'/f'B_{i}_checkpoint.json').read_text()) for i,_ in configs]; cout(pd.DataFrame(bb),OUT/'B_reproduce/B_pvalues.csv')
    for axis in ['epsilon','seed']:
        cout(cells[cells.status=='evaluated'].groupby(['instrument',axis]).agg(n_cells=('observed','size'),mean_advantage=('observed','mean'),mean_semantic_advantage=('semantic_observed','mean')).reset_index(),dest/f'A_by_{axis}.csv')
    contrib=pd.DataFrame(classrows); contrib['config_contribution']=contrib.advantage_contribution/contrib.instrument.map({i:len(items_by[i]) for i in items_by}); cout(contrib.groupby(['instrument','scored_class']).agg(mean_advantage_contribution=('config_contribution','sum'),min_member_count=('n_members','min'),max_member_count=('n_members','max')).reset_index(),dest/'A_configuration_class_contributions.csv')
    jout(items_by,OUT/'B_reproduce/PRIMARY_ITEMS.json'); print('AB DONE',flush=True)

if __name__=='__main__': main()
