# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_t2_data.py --project-root D:\myproject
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
from phase9_manifest import sha
import ast,urllib.request,zipfile,traceback
from sklearn.model_selection import train_test_split


def main():
    dest=OUT/'T2_bigdata'; t0=time.perf_counter(); large=ROOT/'data_large'; large.mkdir(exist_ok=True)
    source=ROOT/'data/raw/acs_pums_cache/2018/1-Year/psam_p06.csv'; rawN=sum(1 for _ in checked(source).open('rb'))-1
    url='https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip'; downloaded=False; archive=None
    if rawN<400000:
        archive=fresh(large/'acs2018_ca_person.zip')
        with urllib.request.urlopen(url,timeout=60) as response, archive.open('xb') as f:
            while True:
                b=response.read(4*1024*1024)
                if not b: break
                f.write(b)
        print('DOWNLOADED',archive.stat().st_size,sha(archive),flush=True)
        with zipfile.ZipFile(archive) as z:
            names=[n for n in z.namelist() if n.lower().endswith('.csv') and 'psam' in n.lower()]
            assert len(names)==1,names
            source=fresh(large/'acs2018_ca_person.csv')
            with z.open(names[0]) as f,source.open('xb') as g:
                while True:
                    b=f.read(4*1024*1024)
                    if not b: break
                    g.write(b)
        downloaded=True
    # Exact ACSEmployment definition from upstream acs.py lines 95-119:
    # all ages; 16 features; ESR==1; np.nan_to_num(x,-1) has copy=-1,
    # hence default nan=0. No folktables installation is needed or performed.
    features=['AGEP','SCHL','MAR','RELP','DIS','ESP','CIT','MIG','MIL','ANC','NATIVITY','DEAR','DEYE','DREM','SEX','RAC1P']
    raw=readcsv(source,usecols=features+['ESR']); df=pd.DataFrame(np.nan_to_num(raw[features].to_numpy(),copy=True),columns=features); df['employed']=(raw.ESR==1).astype(np.int64).to_numpy()
    fnpath=checked(ROOT/'dp_tabaudit/datasets/_fetch_scripts/fetch_acs_pums.py'); tree=ast.parse(fnpath.read_text(encoding='utf-8')); tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_build_ohe']; env={'pd':pd,'np':np,'LABEL':'employed','CAT_COLS':features[1:],'Tuple':tuple,'List':list}; exec(compile(tree,str(fnpath),'exec'),env); build=env['_build_ohe']
    # Golden reproduction on the old 50k sample validates the package-free transform.
    sample=df.sample(n=50000,random_state=42).reset_index(drop=True); tr,te=train_test_split(sample,test_size=1.-.7,stratify=sample.employed,random_state=42); tr,te,_=build(tr.reset_index(drop=True),te.reset_index(drop=True))
    oldtr=readcsv(ROOT/'data/processed/acs_pums/train.csv'); oldte=readcsv(ROOT/'data/processed/acs_pums/test.csv')
    assert list(tr)==list(oldtr) and list(te)==list(oldte)
    error=max(float(np.max(np.abs(tr.to_numpy(float)-oldtr.to_numpy(float)))),float(np.max(np.abs(te.to_numpy(float)-oldte.to_numpy(float))))); assert error<1e-9,error
    # Build OHE on the entire public source, as the original preprocessing does.
    encoded,_,names=build(df.iloc[:len(df)-1].reset_index(drop=True),df.iloc[-1:].reset_index(drop=True)); last,_,_=build(df,df.iloc[:0]); encoded=last
    # Require exactly the original feature schema. New full-data category levels
    # would need a declared schema expansion rather than silent column dropping.
    schema_extra=[c for c in encoded if c not in oldtr]; schema_missing=[c for c in oldtr if c not in encoded]
    if schema_extra or schema_missing: raise RuntimeError(f'Full ACS schema differs: extra={schema_extra}, missing={schema_missing}; refusing silent change')
    encoded=encoded[list(oldtr)]; poolpath=cout(encoded,large/'acs2018_ca_processed.csv')
    info={'status':'READY','source_path':str(source),'source_url':url,'source_size':source.stat().st_size,'source_sha256':sha(source),'archive_path':str(archive) if archive else None,'archive_size':archive.stat().st_size if archive else None,'archive_sha256':sha(archive) if archive else None,'downloaded':downloaded,'preexisting_local_raw_rows':rawN,'N_final':len(encoded),'processed_path':str(poolpath),'n_features':len(encoded.columns)-1,'golden_50k_max_abs_error':error,'schema_extra':schema_extra,'schema_missing':schema_missing,'data_prep_seconds':time.perf_counter()-t0,'preprocessing_reference':'dp_tabaudit/datasets/_fetch_scripts/fetch_acs_pums.py: _build_ohe unchanged, 70/30 stratified split; ACSEmployment upstream definition reproduced because folktables absent in venv','upstream_definition':'https://raw.githubusercontent.com/socialfoundations/folktables/main/folktables/acs.py','master_seed':MASTER}
    jout(info,dest/'DATA.json'); print(info,flush=True)
if __name__=='__main__':
    try: main()
    except Exception as e:
        jout({'status':'NOT COMPUTED','stage':'data','reason':str(e),'traceback':traceback.format_exc(),'master_seed':MASTER},OUT/'T2_bigdata/DATA_FAILURE.json'); raise
