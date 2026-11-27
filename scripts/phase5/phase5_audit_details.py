# Produces: outputs_v3/phase5/; original algorithms retained.
# Run: python scripts/phase5/phase5_audit_details.py --project-root D:\myproject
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
import json
import numpy as np
import pandas as pd
from phase5_common import ROOT,OUT,MASTER,csvout,jsonout,mdout
from phase5_defs import load_defs,COPIES

def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    published=pd.read_csv(ROOT/'outputs_v3/phase2c/C_grid_cells.csv'); rep=pd.read_csv(OUT/'T2_attr_panel/T2_attr_panel_reproduced.csv')
    keys=['dataset','generator','epsilon','seed','sensitive_attr']; plan=[]
    for ds in published.dataset.unique():
        targets=published[published.dataset==ds].sensitive_attr.unique()
        for gen,eps,s,spec in itertools.product(sorted(published.generator.unique()),sorted(published.epsilon.unique()),sorted(published.seed.unique()),targets):
            p=ROOT/'outputs_v2/grid'/ds/gen/f'eps{eps}'/f'seed{s}'/'synth.csv'
            plan.append({'dataset':ds,'generator':gen,'epsilon':eps,'seed':s,'sensitive_attr':spec,'synth_path':str(p),'synth_exists':p.exists()})
    df=pd.DataFrame(plan).merge(rep,on=keys,how='outer',validate='one_to_one',indicator=True)
    if not (df['_merge']=='both').all(): raise RuntimeError('Plan does not match published keys')
    if not ((df.quarantine_status=='skipped_release')==~df.synth_exists).all(): raise RuntimeError('Disk missing releases disagree')
    csvout(df.drop(columns='_merge'),OUT/'T1_denominators/T1a_attr_cells_classified.csv')
    csvout(df.groupby(['quarantine_status','dataset','generator']).size().rename('n').reset_index(),OUT/'T1_denominators/T1a_counts.csv')
    miss=df[~df.synth_exists].groupby(['dataset','generator']).agg(target_cells=('seed','size'),n_releases=('synth_path','nunique')).reset_index(); csvout(miss,OUT/'T1_denominators/T1a_missing_releases.csv')
    old=pd.read_csv(ROOT/'outputs_v3/phase4/taskA_recon_fidelity.csv'); old['abs_difference']=(old.recon_adv-old.pub_adv).abs()
    roll=old.groupby('generator').agg(n_loaded=('seed','size'),exact_1e6=('abs_difference',lambda s:int((s<1e-6).sum())),max_abs_error=('abs_difference','max')).reset_index(); csvout(roll,OUT/'T2_attr_panel/T2_old_reconstruction_by_generator.csv')
    # The committed group artifact differs from the preserved evaluator source.
    br=pd.read_csv(ROOT/'outputs_v3/phase4/broken_instruments.csv'); contrast=pd.read_csv(ROOT/'outputs_v3/phase4/broken_contrast.csv')
    groups=br.groupby(['dataset','variant']).agg(mem_adv_mean=('mem_adv','mean'),mem_tau_mean=('mem_tau05','mean'),attr_adv_mean=('attr_adv','mean'),attr_tau_mean=('attr_tau05','mean'),mem_any_release=('mem_exceeds','max'),attr_any_release=('attr_exceeds','max')).reset_index()
    groups=groups.merge(contrast[['dataset','variant','mem_adv','mem_tau','attr_adv','attr_tau','mem_exc','attr_exc']],on=['dataset','variant'])
    for inst in ['mem','attr']:
        groups[f'{inst}_recomputed_group_flag']=groups[f'{inst}_adv_mean']>groups[f'{inst}_tau_mean']
        groups[f'{inst}_adv_artifact_error']=(groups[f'{inst}_adv']-groups[f'{inst}_adv_mean']).abs()
        groups[f'{inst}_tau_artifact_error']=(groups[f'{inst}_tau']-groups[f'{inst}_tau_mean']).abs()
    csvout(groups,OUT/'T1_denominators/T1c_group_recomputed.csv')
    detail=[]
    for name,lo,hi in [('phase2c_C.py',35,125),('phase4.py',75,123),('phase4.py',157,181),('taskA_memperm_phase2c.py',77,107),('taskA_memperm_phase2c.py',123,137),('phase2_A.py',69,86),('phase2_A.py',119,144),('broken_eval.py',87,107),('broken_eval.py',182,191),('broken_eval.py',221,234),('broken_gen.py',66,85)]:
        lines=(COPIES/name).read_text(encoding='utf-8').splitlines(); detail.append(f'File: {COPIES/name}\n'+ '\n'.join(f'{i+1}: {lines[i]}' for i in range(lo-1,min(hi,len(lines)))))
    mdout('# Code evidence\n\n'+ '\n\n'.join('```text\n'+d+'\n```' for d in detail),OUT/'CODE_EVIDENCE.md')
    import analysis_10e as AE
    mempanel=pd.read_csv(ROOT/'outputs_v3/phase2/A_full_measured_panel.csv'); coding=[]
    for (ds,spec),g in mempanel.groupby(['dataset','sensitive_attr']):
        for s in sorted(g.seed.unique()):
            tr,te=C['splits'](ds,int(s))
            if (ds,spec) in {('acs_pums','AGEP'),('uci_bank_marketing','age'),('uci_heart_disease','age')}: continue
            real=np.r_[C['label_str'](tr,spec),C['label_str'](te,spec)]; encoded=np.r_[AE._resolve_attr(tr,spec)[0],AE._resolve_attr(te,spec)[0]]
            pairs=pd.DataFrame({'real':real,'encoded':encoded}).drop_duplicates()
            aligned=pairs['real'].nunique()==pairs['encoded'].nunique()==len(pairs)
            coding.append({'dataset':ds,'sensitive_attr':spec,'seed':s,'real_classes':pairs['real'].nunique(),'encoded_classes':pairs.encoded.nunique(),'one_to_one':aligned})
    csvout(pd.DataFrame(coding),OUT/'T3_multiplicity/T3_label_coding_diagnostic.csv')
    jsonout({'T1a_plan_keys_exact':True,'T1a_disk_missing_exact':True,'T1a_bucket_counts':df.quarantine_status.value_counts().to_dict(),'original_reconstruction_exact':int((old.abs_difference<1e-6).sum()),'original_reconstruction_loaded':len(old),'original_reconstruction_max_error':old.abs_difference.max(),'broken_group_artifact_matches_mean_comparator':bool((groups.mem_recomputed_group_flag==groups.mem_exc).all() and (groups.attr_recomputed_group_flag==groups.attr_exc).all()),'broken_group_source_matches_artifact':False,'coding_failures':int((~pd.DataFrame(coding).one_to_one).sum()),'master_seed':MASTER},OUT/'AUDIT_DETAILS.json')

if __name__=='__main__': main()
