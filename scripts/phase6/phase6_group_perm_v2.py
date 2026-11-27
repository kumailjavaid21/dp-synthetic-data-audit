# Produces: outputs_v3/phase6/; original algorithms retained.
# Run: python scripts/phase6/phase6_group_perm_v2.py --project-root D:\myproject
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
import csv
import hashlib
import json
import time
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

ROOT=Path(_bdma_paths.path(r'D:\myproject')); OUT=ROOT/'outputs_v3/phase6'; T4=ROOT/'outputs_v3/phase5/T4_unsafe_v2'
MASTER=20261126; B=10000; ALPHA=.05; BLOCK=250; TIE_TOL=1e-12
SCRIPT=Path(__file__).resolve()

def fresh(p):
    p=Path(p)
    if not p.exists(): return p
    i=2
    while p.with_name(f'{p.stem}_v{i}{p.suffix}').exists(): i+=1
    return p.with_name(f'{p.stem}_v{i}{p.suffix}')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''): h.update(block)
    return h.hexdigest()

def subseed(*parts):
    return int.from_bytes(hashlib.sha256(('|'.join(map(str,(MASTER,)+parts))).encode()).digest()[:4],'little')

def jout(obj,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,default=str,allow_nan=True)
    return p

def cout(df,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8',newline='') as f: df.to_csv(f,index=False)
    return p

def zout(p,**arrays):
    with Path(p).open('xb') as f: np.savez_compressed(f,**arrays)

def mout(txt,p):
    p=fresh(p)
    with p.open('x',encoding='utf-8') as f: f.write(txt)
    return p

def load_manifest():
    p=OUT/'MANIFEST_before_v2.csv'
    with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    return {str(Path(r['path']).resolve()).lower():r for r in rows}

def checked(p,manifest):
    p=Path(p)
    if str(p.resolve()).lower() not in manifest: raise RuntimeError(f'Input was not pre-hashed: {p}')
    return p

def source_csv(p,manifest): return pd.read_csv(checked(p,manifest))

def tag(r): return f"{r['mode']}_f{r['fraction']:.2f}_{r['dataset']}_eps{r['epsilon']}_seed{int(r['seed'])}"

def grouptag(r): return f"{r['mode']}_f{r['fraction']:.2f}_{r['dataset']}_eps{r['epsilon']}"

def bacc_correct(S,correct,member):
    cm=np.unique(S[member]); cn=np.unique(S[~member])
    bm=np.mean([correct[member & (S==cl)].mean() for cl in cm])
    bn=np.mean([correct[~member & (S==cl)].mean() for cl in cn])
    return float(bm-bn)

def inspect_archives(manifest):
    rows=[]
    for p in sorted(T4.rglob('*.npz')):
        with np.load(checked(p,manifest),allow_pickle=False) as a:
            keys=list(a.files)
            perrecord=any(k in keys for k in ['ym','y_mem','S','labels']) and any(k in keys for k in ['pm','pred_mem','correct','predictions'])
            rows.append({'path':str(p),'keys':','.join(keys),'has_perrecord_predictions':perrecord})
    cout(pd.DataFrame(rows),OUT/'CACHED_ARTIFACT_INSPECTION.csv')
    return rows

def preflight(manifest):
    groups=source_csv(T4/'T4_groups_v2.csv',manifest)
    releases=source_csv(T4/'T4_per_release_v2.csv',manifest)
    inventory=source_csv(T4/'T4_release_inventory.csv',manifest)
    missing=[]; plan=[]
    for r in releases.to_dict('records'):
        if r['mode']=='control': p=ROOT/'outputs_v2/grid'/r['dataset']/'mst'/f"eps{r['epsilon']}"/f"seed{int(r['seed'])}"/'synth.csv'
        else:
            match=inventory[(inventory['mode']==r['mode'])&(inventory.fraction==r['fraction'])&(inventory.dataset==r['dataset'])&(inventory.seed==r['seed'])]
            if len(match)!=1: raise RuntimeError(f'Release inventory mismatch: {r}')
            p=Path(match.synth_path.iloc[0])
        r['synth_path']=str(p); r['release_id']=tag(r); r['group_id']=grouptag(r)
        if not p.exists(): missing.append(str(p))
        else: checked(p,manifest)
        plan.append(r)
    cout(pd.DataFrame(plan),OUT/'RELEASE_PLAN.csv'); jout({'missing_releases':missing,'n_groups':len(groups),'n_releases':len(plan)},OUT/'PREFLIGHT.json')
    if missing: raise FileNotFoundError('STOP: cached releases are missing: '+str(missing))
    return groups,pd.DataFrame(plan)

def score(plan,manifest):
    # Import only definitions. Never invoke an older script's main/writer.
    from phase5_defs import load_defs
    import analysis_10e as AE
    from t4_evaluate import mem,attr
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----')
    dest=OUT/'perrecord'; dest.mkdir(exist_ok=True)
    status=[]; cells=[]; source_splits={}
    for r in plan.to_dict('records'):
        ds=r['dataset']; s=int(r['seed']); rel=r['release_id']; checkpoint=dest/(rel+'.json')
        if checkpoint.exists():
            data=json.loads(checkpoint.read_text()); cells.extend(data['cells']); status.extend(data['status']); continue
        syn=source_csv(r['synth_path'],manifest); tr,te=C['splits'](ds,s)
        rawtr,rawte=C['_cache'][ds]; n=len(tr)
        train_indices=rawtr.sample(n=n,random_state=s).index.to_numpy(); test_indices=rawte.sample(n=n,random_state=s).index.to_numpy()
        record_id=np.r_[np.array([f'train:{i}' for i in train_indices]),np.array([f'test:{i}' for i in test_indices])]
        batch=[]; bs=[]
        for inst in ['mem','attr']:
            # The user explicitly requests the heart attribute-only exclusion in
            # phase6. Keep it even for M2, whose old table had an evaluated entry.
            if inst=='attr' and ds=='uci_heart_disease':
                bs.append({'release_id':rel,'instrument':inst,'status':'NOT COMPUTED','reason':'User-requested heart attribute-only small-n quarantine','old_status':r[f'{inst}_status']}); continue
            if r[f'{inst}_status']!='evaluated':
                bs.append({'release_id':rel,'instrument':inst,'status':'NOT COMPUTED','reason':'Phase5 instrument has no evaluable target','old_status':r[f'{inst}_status']}); continue
            targets=str(r[f'{inst}_evaluated_targets']).split(',')
            for spec in targets:
                cell_id=rel+'__'+inst+'__'+spec; p=dest/(cell_id+'.npz')
                if p.exists():
                    with np.load(p,allow_pickle=False) as a: observed=float(a['observed']); npc=int(a['n_pred_classes'])
                else:
                    with threadpool_limits(limits=2): c=mem(AE,ds,spec,syn,tr,te,s) if inst=='mem' else attr(C,ds,spec,syn,tr,te)
                    if c is None: raise RuntimeError(f'Previously eligible target cannot be scored: {cell_id}')
                    ym,pm,yn,pn=c; S=np.r_[ym,yn]; predictions=np.r_[pm,pn]; correct=predictions==S; member=np.arange(len(S))<len(ym)
                    true_sensitive=np.asarray(np.r_[C['label_str'](tr,spec),C['label_str'](te,spec)],dtype=str)
                    observed=bacc_correct(S,correct,member); npc=len(np.unique(predictions))
                    if npc<=1: raise RuntimeError(f'Previously eligible target became constant: {cell_id}')
                    zout(p,S=S,predictions=predictions,correct=correct,member=member,true_sensitive=true_sensitive,record_id=record_id,observed=observed,n_pred_classes=npc,primary_seed=s,master_seed=MASTER)
                row={'cell_id':cell_id,'release_id':rel,'group_id':r['group_id'],'mode':r['mode'],'fraction':r['fraction'],'dataset':ds,'epsilon':r['epsilon'],'seed':s,'instrument':inst,'target':spec,'observed':observed,'n_pred_classes':npc,'perrecord_path':str(p)}
                batch.append(row)
            reproduced=max(c['observed'] for c in batch if c['instrument']==inst); published=r[f'{inst}_adv']; err=abs(reproduced-published)
            bs.append({'release_id':rel,'instrument':inst,'status':'evaluated','reproduced_adv':reproduced,'phase5_adv':published,'abs_error':err})
            if err>=1e-9: raise RuntimeError(f'Release reproduction gate failed: {rel}, {inst}: {err}')
        jout({'cells':batch,'status':bs},checkpoint); cells.extend(batch); status.extend(bs)
        print('SCORED',rel,flush=True)
    cells=pd.DataFrame(cells); status=pd.DataFrame(status); cout(cells,OUT/'CELL_SCORES.csv'); cout(status,OUT/'RELEASE_REPRODUCTION.csv')
    return cells,status

def joint_nulls(cells):
    dest=OUT/'joint_nulls'; dest.mkdir(exist_ok=True); nulls={}; diag=[]; seedrows=[]
    for (ds,s),g in cells.groupby(['dataset','seed'],sort=True):
        ids=g.cell_id.tolist(); file=dest/f'{ds}_seed{s}.npz'; ss=subseed('phase6_joint',ds,int(s),'joint_sensitive_strata')
        if file.exists():
            with np.load(file,allow_pickle=False) as a:
                if int(a['B'])!=B or int(a['master_seed'])!=MASTER or a['cell_ids'].tolist()!=ids: raise RuntimeError('Checkpoint settings mismatch')
                draws=a['draws']; identity=a['identity']; strata=a['strata']; member=a['member']
            for j,cell_id in enumerate(ids): nulls[cell_id]=(draws[:,j],float(identity[j]))
            diag.extend(json.loads((dest/f'{ds}_seed{s}.json').read_text())['diagnostics']); seedrows.append({'dataset':ds,'primary_seed':int(s),'master_seed':MASTER,'joint_subseed':ss,'B':B}); continue
        arrays=[]; canonical={}; identity_record_ids=None; member=None
        for r in g.itertuples():
            with np.load(r.perrecord_path,allow_pickle=True) as a:
                data={k:a[k] for k in ['S','correct','member','true_sensitive','record_id','observed']}
            if identity_record_ids is None: identity_record_ids=data['record_id']; member=data['member']
            elif not np.array_equal(data['record_id'],identity_record_ids) or not np.array_equal(data['member'],member): raise RuntimeError('Joint record alignment failed')
            if r.target in canonical and not np.array_equal(canonical[r.target],data['true_sensitive']): raise RuntimeError('True sensitive strata disagree between releases')
            canonical[r.target]=data['true_sensitive']; arrays.append((r,data))
        targets=sorted(canonical)
        index=pd.MultiIndex.from_arrays([canonical[t] for t in targets],names=targets)
        strata,levels=pd.factorize(index,sort=True); n=len(member)
        W=np.zeros((n,len(g))); offset=np.zeros(len(g)); diagnostics=[]
        for j,(r,a) in enumerate(arrays):
            S=a['S']; correct=a['correct']; km=len(np.unique(S[member])); kn=len(np.unique(S[~member]))
            # Joint value strata must refine every encoded sensitive-label class.
            check=pd.DataFrame({'stratum':strata,'S':S}).groupby('stratum').S.nunique()
            if check.max()>1: raise RuntimeError('Joint raw-value strata do not preserve encoded class counts')
            for cl in np.unique(S):
                ix=S==cl; nm=int(member[ix].sum()); nn=int((~member[ix]).sum()); am=1/nm/km if nm else 0.; an=1/nn/kn if nn else 0.
                W[ix,j]=correct[ix]*(am+an); offset[j]+=correct[ix].sum()*an
            reproduced=float(member.astype(float)@W[:,j]-offset[j]); err=abs(reproduced-float(a['observed']))
            if err>=1e-9: raise RuntimeError('Identity permutation cell gate failed')
            diagnostics.append({'dataset':ds,'seed':int(s),'cell_id':r.cell_id,'identity_adv':reproduced,'cached_adv':float(a['observed']),'identity_abs_error':err,'n_records':n,'n_joint_strata':len(levels),'joint_targets':','.join(targets)})
        rng=np.random.default_rng(ss); draws=np.empty((B,len(g)))
        stratum_indices=[np.flatnonzero(strata==k) for k in range(len(levels))]
        stratum_nm=[int(member[ix].sum()) for ix in stratum_indices]
        for b0 in range(0,B,BLOCK):
            nb=min(BLOCK,B-b0); mask=np.zeros((nb,n),dtype=float)
            for ix,nm in zip(stratum_indices,stratum_nm):
                if not nm: continue
                if nm==len(ix): mask[:,ix]=1.; continue
                choice=np.argpartition(rng.random((nb,len(ix))),nm-1,axis=1)[:,:nm]
                mask[np.arange(nb)[:,None],ix[choice]]=1.
            with threadpool_limits(limits=2): draws[b0:b0+nb]=mask@W-offset
        identity=member.astype(float)@W-offset
        zout(file,draws=draws,identity=identity,cell_ids=np.array(ids),strata=strata,member=member,master_seed=MASTER,B=B,subseed=ss)
        jout({'diagnostics':diagnostics,'joint_targets':targets,'n_joint_strata':len(levels),'n_pure_strata':sum(k==0 or k==len(ix) for ix,k in zip(stratum_indices,stratum_nm)),'permutation_rule':'One membership vector within joint values of all tested sensitive attributes, shared across every mode/fraction/control/instrument using this dataset/seed; different primary seeds independent'},dest/f'{ds}_seed{s}.json')
        for j,cell_id in enumerate(ids): nulls[cell_id]=(draws[:,j],float(identity[j]))
        diag.extend(diagnostics); seedrows.append({'dataset':ds,'primary_seed':int(s),'master_seed':MASTER,'joint_subseed':ss,'B':B}); print('PERMUTED SPLIT',ds,s,'cells',len(g),'strata',len(levels),flush=True)
    cout(pd.DataFrame(diag),OUT/'IDENTITY_CELL_CHECK.csv'); cout(pd.DataFrame(seedrows),OUT/'SEEDS.csv')
    return nulls,pd.DataFrame(diag)

def group_pvalues(groups,plan,cells,nulls):
    dest=OUT/'group_checkpoints'; dest.mkdir(exist_ok=True); results=[]; checks=[]
    for r in groups.to_dict('records'):
        group_id=grouptag(r); subset=plan[plan.group_id==group_id]
        if len(subset)!=int(r['n_seeds']): raise RuntimeError('Group seed membership mismatch')
        for inst in ['mem','attr']:
            row={'instrument':inst,'group_id':group_id,'mode':r['mode'],'fraction':r['fraction'],'dataset':r['dataset'],'epsilon':r['epsilon'],'n_releases':len(subset),'B':B,'master_seed':MASTER,'old_T_group':r[f'{inst}_adv'],'old_pooled_tau05':r[f'{inst}_tau05'],'old_pooled_verdict':bool(r[f'{inst}_flag']),'old_status':r[f'{inst}_status']}
            valid=cells[(cells.group_id==group_id)&(cells.instrument==inst)]
            if inst=='attr' and r['dataset']=='uci_heart_disease':
                row.update(status='NOT COMPUTED',reason='User-requested heart attribute-only small-n quarantine; M2 old table was evaluated but phase6 applies the requested exclusion to all heart attribute groups',new_exact_verdict='NOT COMPUTED',agreement='NOT COMPARABLE'); results.append(row); continue
            if valid.release_id.nunique()!=len(subset):
                row.update(status='NOT COMPUTED',reason='Missing evaluated per-release instrument',new_exact_verdict='NOT COMPUTED',agreement='NOT COMPARABLE'); results.append(row); continue
            observed=[]; identity=[]; dr=[]
            for release_id,cg in valid.groupby('release_id',sort=True):
                observed.append(float(cg.observed.max())); identity.append(max(nulls[c][1] for c in cg.cell_id)); dr.append(np.max(np.vstack([nulls[c][0] for c in cg.cell_id]),axis=0))
            T=float(np.mean(observed)); TI=float(np.mean(identity)); old=float(r[f'{inst}_adv']); err=max(abs(T-TI),abs(T-old))
            check={'group_id':group_id,'instrument':inst,'T_reproduced':T,'T_identity':TI,'T_phase5':old,'max_abs_error':err}; checks.append(check)
            if err>=1e-9:
                row.update(status='NOT COMPUTED',reason=f'Identity/published reproduction error {err} >= tolerance',new_exact_verdict='NOT COMPUTED',agreement='NOT COMPARABLE'); results.append(row); continue
            draws=np.mean(np.vstack(dr),axis=0); ge=int(np.sum((draws>T)|np.isclose(draws,T,atol=TIE_TOL,rtol=0))); p=(1+ge)/(B+1); verdict=bool(p<=ALPHA)
            row.update(status='COMPUTED',reason='',T_group_obs=T,p_hat_exact=p,ge_count=ge,new_exact_verdict=verdict,agreement='AGREE' if verdict==bool(r[f'{inst}_flag']) else 'DISAGREE',tau_group05=float(np.quantile(draws,.95)),tau_group01=float(np.quantile(draws,.99)),identity_T=TI,identity_abs_error=abs(T-TI),phase5_abs_error=abs(T-old),null_mean=float(draws.mean()),null_std=float(draws.std()),tie_tolerance=TIE_TOL)
            pth=dest/(group_id+'__'+inst+'.npz')
            if not pth.exists(): zout(pth,draws=draws,T_group_obs=T,B=B,master_seed=MASTER)
            jout(row,dest/(group_id+'__'+inst+'.json')); results.append(row); print('GROUP',group_id,inst,'p',p,'old',r[f'{inst}_flag'],'new',verdict,flush=True)
    result=pd.DataFrame(results); cout(result,OUT/'phase6_group_pvalues.csv'); cout(pd.DataFrame(checks),OUT/'IDENTITY_GROUP_CHECK.csv'); cout(result[result.agreement=='DISAGREE'],OUT/'DISAGREEMENTS.csv')
    return result,pd.DataFrame(checks)

def direct_validation(cells):
    # Independent small-run check of the vectorized statistic against explicitly
    # relabeled membership and direct balanced-accuracy calculation.
    chosen=cells[(cells.dataset=='uci_adult')&(cells.seed==11)].head(6); data=[]; sensitive={}
    for r in chosen.itertuples():
        with np.load(r.perrecord_path,allow_pickle=True) as a: d={k:a[k] for k in ['S','correct','member','true_sensitive']}
        data.append(d); sensitive[r.target]=d['true_sensitive']
    member=data[0]['member']; strata,_=pd.factorize(pd.MultiIndex.from_arrays([sensitive[k] for k in sorted(sensitive)]),sort=True)
    rng=np.random.default_rng(subseed('direct_validation')); errors=[]; W=np.zeros((len(member),len(data))); offset=np.zeros(len(data))
    for j,d in enumerate(data):
        S=d['S']; corr=d['correct']; km=len(np.unique(S[member])); kn=len(np.unique(S[~member]))
        for cl in np.unique(S):
            ix=S==cl; nm=int(member[ix].sum()); nn=int((~member[ix]).sum()); am=1/nm/km if nm else 0.; an=1/nn/kn if nn else 0.
            W[ix,j]=corr[ix]*(am+an); offset[j]+=corr[ix].sum()*an
    for b in range(5):
        m=np.zeros(len(member),bool)
        for cl in np.unique(strata):
            ix=np.flatnonzero(strata==cl); k=int(member[ix].sum()); m[rng.choice(ix,k,replace=False)]=True
        vec=m.astype(float)@W-offset
        direct=np.array([bacc_correct(d['S'],d['correct'],m) for d in data]); errors.append(float(np.max(np.abs(vec-direct))))
    result={'validation_subseed':subseed('direct_validation'),'n_direct_draws':5,'n_cells':len(data),'max_direct_vs_vectorized_error':max(errors),'passed':max(errors)<1e-9}
    if not result['passed']: raise RuntimeError('Direct recomputation failed')
    jout(result,OUT/'DIRECT_VALIDATION.json'); return result

def integrity(manifest):
    before=OUT/'MANIFEST_before_v2.csv'; after=fresh(OUT/'MANIFEST_after.csv'); changes=[]
    with after.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','size','sha256']); w.writeheader()
        for i,old in enumerate(manifest.values()):
            p=Path(old['path']); row={'path':str(p),'size':str(p.stat().st_size) if p.exists() else 'MISSING','sha256':sha(p) if p.exists() else 'MISSING'}; w.writerow(row)
            expected={'path':old['path'],'size':str(old['size']),'sha256':old['sha256']}
            if row!=expected: changes.append({'before':expected,'after':row})
            if i%100==0: f.flush()
    data={'before':str(before),'after':str(after),'n_inputs':len(manifest),'identical':not changes,'byte_identical':before.read_bytes()==after.read_bytes(),'differences':changes}
    jout(data,OUT/'INTEGRITY.json'); return data

def table(df):
    def fmt(v):
        if isinstance(v,(float,np.floating)): return 'NOT COMPUTED' if not np.isfinite(v) else f'{v:.8g}'
        return str(v).replace('|','/')
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))

def report(results,groups,checks,diag,inspect,reproduction,direct,integ):
    computed=results[results.status=='COMPUTED']; disag=results[results.agreement=='DISAGREE']; control=computed[computed['mode']=='control']; f25=computed[(computed['mode']=='M1')&(computed.fraction==.25)]
    claims=[]; floors=[]
    for ds,g in groups[groups['mode']=='M1'].groupby('dataset'):
        exact=results[(results['mode']=='M1')&(results.dataset==ds)&(results.status=='COMPUTED')]; rejected=exact[exact.new_exact_verdict.eq(True)]
        floors.append({'dataset':ds,'smallest_tested_M1_fraction_any_instrument':rejected.fraction.min() if len(rejected) else 'NOT OBSERVED'})
        ss=f25[f25.dataset==ds]; old=g[g.fraction==.25]; passed=not bool(old[['A1_domain_private','A2_budget_misaccounted','A3_no_meaningful_dp']].to_numpy().any())
        claims.append({'dataset':ds,'fraction':.25,'any_exact_instrument_fires':bool(ss.new_exact_verdict.eq(True).any()),'all_assertions_pass':passed,'mem_p':ss[ss.instrument=='mem'].p_hat_exact.iloc[0] if (ss.instrument=='mem').any() else np.nan,'attr_p':ss[ss.instrument=='attr'].p_hat_exact.iloc[0] if (ss.instrument=='attr').any() else np.nan})
    claim=pd.DataFrame(claims); floor=pd.DataFrame(floors); cout(claim,OUT/'CLAIM_CHECK.csv'); cout(floor,OUT/'DETECTION_FLOORS.csv')
    main_confirm=bool(claim.any_exact_instrument_fires.all() and claim.all_assertions_pass.all()); control_confirm=not bool(control.new_exact_verdict.eq(True).any()); verdict='CONFIRMED' if main_confirm and control_confirm else 'CONTRADICTED'
    ctl=[]
    for inst,g in control.groupby('instrument'):
        ctl.append({'instrument':inst,'n_evaluable_control_groups':len(g),'n_exact_rejections':int(g.new_exact_verdict.eq(True).sum()),'realized_control_group_fraction':float(g.new_exact_verdict.eq(True).mean())})
    ctl=pd.DataFrame(ctl); cout(ctl,OUT/'CONTROL_GROUP_FPR.csv')
    rows=[]
    for r in groups.to_dict('records'):
        gid=grouptag(r); row={'mode':r['mode'],'f':r['fraction'],'dataset':r['dataset'],'epsilon':r['epsilon']}
        for inst in ['mem','attr']:
            x=results[(results.group_id==gid)&(results.instrument==inst)].iloc[0]; row[inst+'_p']=x.get('p_hat_exact',np.nan); row[inst+'_exact']='NOT COMPUTED' if x.status!='COMPUTED' else 'FIRE' if x.new_exact_verdict else 'no'; row[inst+'_old']=bool(x.old_pooled_verdict)
        rows.append(row)
    compact=pd.DataFrame(rows); cout(compact,OUT/'GROUP_TABLE.csv')
    summary={'master_seed':MASTER,'B':B,'n_group_instrument_rows':len(results),'n_computed':len(computed),'n_not_computed':len(results)-len(computed),'max_group_identity_abs_error':float(checks.max_abs_error.max()),'max_cell_identity_abs_error':float(diag.identity_abs_error.max()),'max_release_reproduction_abs_error':float(reproduction.abs_error.max()),'n_disagreements':len(disag),'f025_all_datasets_detected_and_assertions_pass':main_confirm,'controls_never_fire':control_confirm,'claim_verdict':verdict,'n_exact_control_rejections':int(control.new_exact_verdict.eq(True).sum()),'integrity_identical':integ['identical'],'perrecord_artifacts_found_in_phase5':int(sum(r['has_perrecord_predictions'] for r in inspect)),'fallback':'Rescored only existing releases with t4_evaluate.mem/attr; no release generation or generator fitting','statistic':'mean over primary seeds of maximum eligible target-specific balanced-accuracy advantage per release; maximum is reselected in every draw','stratification':'joint values of all tested sensitive attributes within each dataset/seed, the coarsest partition preserving every target stratum when a single membership vector is used for the max statistic','heart_attr':'NOT COMPUTED for all heart groups per explicit phase6 instruction; old M2 heart attribute was eligible, and this difference is documented separately from p-value disagreements','tie_tolerance':TIE_TOL,'seed_derivation':'uint32 little-endian first 4 SHA256 bytes of 20261126|phase6_joint|dataset|primary_seed|joint_sensitive_strata'}
    jout(summary,OUT/'SUMMARY.json')
    inspection_source=OUT/'CACHED_ARTIFACT_INSPECTION.csv'; result_source=OUT/'phase6_group_pvalues.csv'; summary_source=OUT/'SUMMARY.json'
    body=f'''# Phase 6: exact group-statistic membership permutations

Claim verdict: **{verdict}**. The augmentation claim and the no-control-flags claim are checked separately below. Numeric source: `{OUT/'CLAIM_CHECK.csv'}`, `{OUT/'CONTROL_GROUP_FPR.csv'}`; summary: `{summary_source}`.

## Exact group p-values

{table(compact)}

Source for all table values: `{OUT/'GROUP_TABLE.csv'}`; full observed statistics, exact Monte Carlo p-values, exceedance counts, old/new verdicts and group null percentiles: `{result_source}`. NOT COMPUTED indicates quarantine, not a p-value or an observed zero. Per-test decisions are unadjusted at the requested alpha; no family correction was requested.

## Statistic and a single coherent membership permutation

The saved Table XV statistic first takes the maximum over a release's eligible sensitive targets, then averages those release maxima across seeds. Both operations are repeated inside every permutation draw. Holding the originally winning target fixed, averaging per-target p-values, or comparing against a pooled cell threshold would test a different quantity. The original score paths and frozen eligible-target lists are taken from `t4_evaluate.py` and `T4_per_release_v2.csv`; no encoders, Q pools, primary split seeds or nearest-neighbor settings are changed. Full provenance: `{OUT/'RELEASE_PLAN.csv'}`, `{OUT/'CELL_SCORES.csv'}` and the primary script `{SCRIPT}`.

For each dataset/seed, all releases, modes, fractions, controls and instruments receive one shared permuted membership vector per draw. Independent primary seeds use independent deterministic substreams. To respect every sensitive-attribute stratum while using a single coherent vector for the maximum across targets, strata are their **joint** values. This is the coarsest common refinement of the separate target strata. A separate permutation for each target would not be one membership assignment for the release; a permutation within only one target would not preserve the other target strata. The new conditional null therefore conditions on the joint sensitive profile, a necessary explicit refinement of the earlier target-by-target marginal calibration. This null is valid conditional on exchangeability within these joint strata; it is not a claim that the old separate-target nulls define a unique joint null. Stratum sizes, pure strata and all seeds are preserved in `joint_nulls/` and `{OUT/'SEEDS.csv'}`.

Uniform random keys select the fixed member count within each joint stratum. Fixed-prediction balanced-accuracy sufficient statistics vectorize this exact relabeling operation. Every sensitive class count is checked to be preserved; no model is fitted in the permutation loop. The Monte Carlo correction includes the identity allocation and handles numerical ties with the documented tolerance. These are exact-valid Monte Carlo randomization p-values for the specified conditional permutation scheme, not exhaustive enumeration of all allocations. Master seed, draw count, tolerance and derivation: `{summary_source}`.

## Fallback and observed-statistic gates

The prior archives contain pooled nulls and target advantages, not the required per-record predictions. Inspected archive keys are saved in `{inspection_source}`. The allowed fallback re-scores only cached synth.csv releases through the phase5 scoring functions and stores labels, predictions, correctness, membership, underlying sensitive values and original train/test record IDs in `{OUT/'perrecord'}`. No synthetic release, DP generator or utility model was retrained/regenerated.

Maximum identity/published group reproduction error: {summary['max_group_identity_abs_error']:.17g}; cell identity error: {summary['max_cell_identity_abs_error']:.17g}; release reproduction error: {summary['max_release_reproduction_abs_error']:.17g}. Sources: `{OUT/'IDENTITY_GROUP_CHECK.csv'}`, `{OUT/'IDENTITY_CELL_CHECK.csv'}`, `{OUT/'RELEASE_REPRODUCTION.csv'}`. Every computed group passed the requested identity gate. Independent explicit-permutation versus vectorized-statistic check: `{OUT/'DIRECT_VALIDATION.json'}`.

## Claim at the requested augmentation fraction

{table(claim)}

Source: `{OUT/'CLAIM_CHECK.csv'}`. At the requested fraction, all datasets detected while validity metadata assertions pass: **{main_confirm}**. Assertions are the unchanged phase5 metadata checks; passing them is not proof that private-data augmentation preserves DP.

Smallest tested M1 fraction with an exact rejection by some evaluable instrument:

{table(floor)}

Source: `{OUT/'DETECTION_FLOORS.csv'}`. These are tested-grid detection floors, not estimates for untested fractions.

## Controls and every old/new disagreement

{table(ctl)}

Source: `{OUT/'CONTROL_GROUP_FPR.csv'}`. Individual control p-values appear in the main table. With so few dependent group tests, these observed fractions must not be interpreted as a precise estimate of the nominal false-positive rate. No-control-flags claim under the new test: **{control_confirm}**.

{table(disag[['mode','fraction','dataset','epsilon','instrument','T_group_obs','p_hat_exact','old_pooled_verdict','new_exact_verdict']])}

Source: `{OUT/'DISAGREEMENTS.csv'}`. This table lists every computable decision disagreement, including any newly flagged controls. Quarantine is not counted as agreement or disagreement.

## Heart attribute-only quarantine

All heart attribute-only rows are NOT COMPUTED under the explicit phase6 small-n quarantine instruction. The saved Table XV inputs already quarantine the augmented-DP heart cases and heart controls because no target is evaluable under the inherited coding/constant-predictor rules. The saved pure-SMOTE heart attribute entry was evaluated; phase6 explicitly excludes that row as requested, so it is marked NOT COMPARABLE rather than silently reported as a tested zero or a p-value disagreement. Sources: `{T4/'T4_groups_v2.csv'}`, `{OUT/'RELEASE_REPRODUCTION.csv'}` and `{result_source}`. This is a documented scope difference, not an assertion that the old pure-SMOTE entry was quarantined.

## Integrity and constraints

Before/after identical: **{integ['identical']}**; byte-identical manifests: **{integ['byte_identical']}**; input count {integ['n_inputs']}; differences {len(integ['differences'])}. Source: `{OUT/'INTEGRITY.json'}`. Baseline `{integ['before']}` was completed before reading the inventoried sources/data; final hashes are `{integ['after']}`. No paper-format files, existing inputs, packages or git state were modified. The only new file outside phase6 is the explicitly requested script. Bytecode writing is disabled.

## New files

'''
    report_dest=fresh(OUT/'PHASE6_REPORT.md'); files_dest=fresh(OUT/'NEW_FILES.csv'); paste_dest=fresh(OUT/'PASTE_BACK.txt')
    files=sorted(set([str(p) for p in OUT.rglob('*') if p.is_file()]+[str(SCRIPT),str(report_dest),str(files_dest),str(paste_dest)]))
    cout(pd.DataFrame({'path':files}),files_dest)
    body+=f'Full machine-readable list: `{files_dest}`.\n\n'+'\n'.join('- `'+p+'`' for p in files)+'\n'; mout(body,report_dest)
    lines=['PHASE6 EXACT GROUP TEST',f'Source: {result_source}',f'Master seed={MASTER}; B={B}; alpha={ALPHA}.',f'Claim: {verdict}; f=.25 all datasets detected={main_confirm}; controls never fire={control_confirm}.','ACS=acs_pums; adult=uci_adult; heart=uci_heart_disease; NC=quarantined.','mode f dataset eps | mem p | attr p | exact flags']
    for r in compact.to_dict('records'):
        d={'acs_pums':'ACS','uci_adult':'adult','uci_heart_disease':'heart'}[r['dataset']]
        mp='NC' if not np.isfinite(r['mem_p']) else f"{r['mem_p']:.7f}"; ap='NC' if not np.isfinite(r['attr_p']) else f"{r['attr_p']:.7f}"
        flags=','.join(i for i in ['mem','attr'] if r[i+'_exact']=='FIRE') or 'none'
        lines.append(f"{r['mode']} {r['f']:g} {d} {r['epsilon']:g} | {mp} | {ap} | {flags}")
    lines.append('Smallest tested M1 fractions: '+ '; '.join(f"{r.dataset}={r.smallest_tested_M1_fraction_any_instrument}" for r in floor.itertuples()))
    lines.append(f'Old/new computable disagreements={len(disag)}; see DISAGREEMENTS.csv.')
    lines.append(f'Identity/published max error={summary["max_group_identity_abs_error"]:.3g}; manifests identical={integ["identical"]}.')
    lines.append('Max over eligible targets is recomputed inside every joint-stratum permutation.')
    lines.append('Heart attribute-only NC includes explicit phase6 exclusion of old M2 heart entry.')
    lines.append(str(report_dest))
    if len(lines)>40: raise RuntimeError('Paste-back exceeded requested line count')
    mout('\n'.join(lines)+'\n',paste_dest); print('\n'.join(lines),flush=True)

def main():
    global np,pd,threadpool_limits
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    OUT.mkdir(exist_ok=True); manifest=load_manifest(); t0=time.time()
    inspect=inspect_archives(manifest); groups,plan=preflight(manifest); cells,reproduction=score(plan,manifest); direct=direct_validation(cells)
    nulls,diag=joint_nulls(cells); results,checks=group_pvalues(groups,plan,cells,nulls); integ=integrity(manifest)
    report(results,groups,checks,diag,inspect,reproduction,direct,integ); print('DONE wall seconds',time.time()-t0,flush=True)

if __name__=='__main__': main()
