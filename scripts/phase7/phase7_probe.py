# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_probe.py --project-root D:\myproject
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
import importlib
import traceback
from phase7_common import ROOT,OUT,jout,mout,table,pd,np
from phase5_defs import load_defs,COPIES
from dp_tabaudit.datasets import get_dataset

def main():
    C=load_defs('phase2c_C.py','# ---- main grid pass + null ----'); d=get_dataset('uci_dropout'); tr=d.load_train(); te=d.load_test(); meta=d.meta()
    panel=pd.read_csv(ROOT/'outputs_v3/phase5/T2_attr_panel/T2_attr_panel_reproduced.csv'); p=panel[panel.dataset=='uci_dropout']
    rows=[]
    for s in sorted(p.seed.unique()):
        m,n=C['splits']('uci_dropout',int(s)); rawtr,rawte=C['_cache']['uci_dropout']; mi=rawtr.sample(n=len(m),random_state=int(s)).index; ni=rawte.sample(n=len(n),random_state=int(s)).index
        rows.append({'seed':int(s),'n_members_eval':len(m),'n_nonmembers_eval':len(n),'train_pool_n':len(rawtr),'test_pool_n':len(rawte),'membership_pool_redrawn':False,'all_test_records_used':len(n)==len(rawte)})
    deps=[]
    for name in ['mbi','mst','aim','cdp2adp']:
        try:
            mod=importlib.import_module(name); deps.append({'module':name,'available':True,'source':getattr(mod,'__file__',None)})
        except Exception as e: deps.append({'module':name,'available':False,'error':str(e),'traceback':traceback.format_exc()})
    # Import package wrapper first to expose the vendor mechanisms path, then retry.
    from dp_tabaudit.generators import get_generator
    for name in ['mst','dp_aim']:
        try: obj=get_generator(name)(); deps.append({'module':'wrapper:'+name,'available':True,'settings':{k:v for k,v in vars(obj).items() if not k.startswith('_')}})
        except Exception as e: deps.append({'module':'wrapper:'+name,'available':False,'error':str(e)})
    for name in ['mbi','mst','aim','cdp2adp']:
        try: mod=importlib.import_module(name); deps.append({'module':'after_wrapper:'+name,'available':True,'source':getattr(mod,'__file__',None)})
        except Exception as e: deps.append({'module':'after_wrapper:'+name,'available':False,'error':str(e),'traceback':traceback.format_exc()})
    jout({'dependencies':deps,'primary_split_rows':rows,'raw_train_Nacionality_classes':int(tr.Nacionality.nunique()),'raw_test_Nacionality_classes':int(te.Nacionality.nunique()),'raw_joint_Nacionality_classes':int(pd.concat([tr.Nacionality,te.Nacionality]).nunique()),'label_col':d.label_col},OUT/'PROBE.json')
    def location(needle):
        file=COPIES/'phase2c_C.py'; lines=file.read_text(encoding='utf-8').splitlines(); i=next(i for i,l in enumerate(lines) if needle in l); return f'{file}:{i+1} — {lines[i].strip()}'
    text='# Phase 7 inventory\n\nSource panel: `'+str(ROOT/'outputs_v3/phase5/T2_attr_panel/T2_attr_panel_reproduced.csv')+'`.\n\nGenerator folders: '+str(sorted(x.name for x in (ROOT/'outputs_v2/grid/uci_dropout').iterdir() if x.is_dir()))+'\n\nPrimary seeds: '+str(sorted(p.seed.unique().tolist()))+'; epsilon values: '+str(sorted(p.epsilon.unique().tolist()))+'.\n\nExact target: `Nacionality`. Q specifications: '+str(C['q_for']('uci_dropout','Nacionality'))+'. The age component is public-band encoded; direct categorical components retain the producer string encoding.\n\n'+location('def splits(ds,seed):')+'\n\n'+location('tr,te=_cache[ds]; n=min(CAP,len(tr),len(te))')+'\n\n'+location('tr.sample(n=n,random_state=seed)')+'\n\nThe seed only subsamples the existing train/test pools; it does NOT redraw membership. Reusing this function on the original pools is not an independent membership-split replication.\n\n'+table(pd.DataFrame(rows))+'\n\nSource for pool sizes, classes and dependency checks: `'+str(OUT/'PROBE.json')+'`.\n'
    mout(text,OUT/'INVENTORY.md'); print(deps,flush=True); print(rows,flush=True)

if __name__=='__main__': main()
