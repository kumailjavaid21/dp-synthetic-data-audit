# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_prepare_final.py --project-root D:\myproject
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
from phase7_common import ROOT

def main():
    base=ROOT/'scripts/v3_revision'
    source=(base/'phase7_validate.py').read_text(encoding='utf-8')
    source=source.replace("new=pd.read_csv(latest(OUT/'C_replicate/C_new_seed_cells.csv')); checks=[]", "new=pd.read_csv(latest(OUT/'C_replicate/C_new_seed_cells.csv')); new=new[new.synth_path.notna()].copy(); checks=[]")
    with (base/'phase7_validate_v2.py').open('x',encoding='utf-8') as f: f.write(source)
    source=(base/'phase7_report_v4.py').read_text(encoding='utf-8')
    source=source.replace('gen=r["configuration"].split("/")[2]', 'gen=r["configuration"].split("/")[2]; gen_label="published coded-label "+gen if gen=="dp_aim" else gen')
    source=source.replace('f"the {gen} Nacionality result {action}', 'f"the {gen_label} Nacionality result {action}')
    source=source.replace("f'The {inst} {gen}/Nacionality effect", "f'The {\"published coded-label \" if inst==\"memorization\" else \"\"}{inst} {gen}/Nacionality effect")
    source=source.replace("int(newcells[['generator','epsilon','seed']].drop_duplicates().shape[0])", "int(newcells[newcells.synth_path.notna()][['generator','epsilon','seed']].drop_duplicates().shape[0])")
    source=source.replace("'new_ci95_low','new_ci95_high','status'", "'new_ci95_low','new_ci95_high','n_generated_releases','n_generation_failures','status'")
    needle='Completed release identities, ledger paths, model times and quarantine decisions:'
    replacement='Generator-failure cells are explicitly NOT COMPUTED. Configuration tests retain only evaluated releases under the unchanged skipped-release/quarantine rule. A runtime/dependency cap that prevents the remaining plan from being attempted is distinguished from isolated failed cells, and blocks a full replication verdict. The exact completion and failure denominators are in `D:\\myproject\\outputs_v3\\phase7\\C_replicate\\C_completion_check.csv`.\n\n'+needle
    source=source.replace(needle,replacement)
    with (base/'phase7_report_v5.py').open('x',encoding='utf-8') as f: f.write(source)

if __name__=='__main__': main()
