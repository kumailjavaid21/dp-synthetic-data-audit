# Produces: outputs_v3/phase7/; original algorithms retained.
# Run: python scripts/phase7/phase7_prepare_publish.py --project-root D:\myproject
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
    source=(ROOT/'scripts/v3_revision/phase7_publish.py').read_text(encoding='utf-8')
    source=source.replace('This was planned before the primary fresh-cohort p-values were evaluated.','This encoding diagnostic was planned before the AIM fresh-cohort p-values were evaluated.')
    source=source.replace('the separately labeled AIM semantic-alignment sensitivity yielded','the separately labeled partial-cohort AIM semantic-alignment sensitivity yielded')
    source=source.replace('because the planned cohort could not be completed; available partial-cohort estimates are reported separately.','because repeated non-finite marginal/probability failures prevented completion of the fixed cohort; available partial-cohort estimates are reported separately.')
    source=source.replace('replication remained uncomputed\'','replication remained uncomputed because of generator numerical failures\'')
    with (ROOT/'scripts/v3_revision/phase7_publish_v2.py').open('x',encoding='utf-8') as f: f.write(source)

if __name__=='__main__': main()
