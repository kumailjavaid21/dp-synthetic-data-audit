# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_final_publication_pack.py --project-root D:\myproject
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


def main():
    scripts=ROOT/'scripts/v3_revision'; code=(scripts/'phase9_report_v7.py').read_text(encoding='utf-8')
    code=code.replace("sections.append('# Figures and source code", "figure_index=load_json('figures/SCALE_FINAL_FILES.json'); sections.append('# Final scale figure\\n\\n'+json.dumps(figure_index,indent=2)+'\\n\\nThis final revision displays all three instrument/target detection matrices, including the observed AGEP detections; it preserves all earlier figure files. The scale panel is centered at the exact null mean, with raw thresholds retained in its source CSV.\\n')\n    if len(slopes2):\n        clean_slopes=slopes2[slopes2.f==0]\n        paste.append('T2 clean-profile slopes: '+f(clean_slopes.slope.min())+' to '+f(clean_slopes.slope.max())+'; minimum R2='+f(clean_slopes.R_squared.min())+' (nested-size descriptive fits).')\n    sections.append('# Figures and source code")
    code=code.replace('The authoritative input-only manifests are MANIFEST_before_v2.csv and MANIFEST_after_v2.csv.', 'The authoritative input-only manifest paths are recorded explicitly in the final INTEGRITY.json: MANIFEST_before_v2.csv and MANIFEST_after_inputs.csv.')
    code=code.replace("if failures: sections.append", "sections.append('# Preserved development artifacts\\n\\n'+json.dumps(load_json('EXPERIMENTAL_SOURCE_NOTES.json'),indent=2)+'\\n\\nOne superseded, never-executed pipeline construction has an indentation error and is explicitly excluded from authoritative-source syntax checks; it is preserved under the no-overwrite rule. Optimized tail alternatives were checked for numerical agreement but were not adopted because a timing benefit was not demonstrated; the running computations and completed checkpoints were retained.\\n')\n    if failures: sections.append")
    with (scripts/'phase9_report_v8.py').open('x',encoding='utf-8') as f: f.write(code)
    code=(scripts/'phase9_integrity.py').read_text(encoding='utf-8').replace("rawafter=fresh(OUT/'MANIFEST_after.csv')","rawafter=fresh(OUT/'MANIFEST_after_raw.csv')").replace("correctedafter=fresh(OUT/'MANIFEST_after_v2.csv')","correctedafter=fresh(OUT/'MANIFEST_after_inputs.csv')")
    with (scripts/'phase9_integrity_v2.py').open('x',encoding='utf-8') as f: f.write(code)
    print('FINAL_PUBLICATION_PACK_READY',flush=True)
if __name__=='__main__': main()
