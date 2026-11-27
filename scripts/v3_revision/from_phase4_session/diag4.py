# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/diag4.py --project-root D:\myproject
"""Diagnose which attacker/cell hangs in Phase 4. Times each attacker on one real
cell per (dataset,spec), reports class count K, profile count P, one-hot width."""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import sys, time, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
SCRATCH=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
spec_mod=importlib.util.spec_from_file_location("phase4", SCRATCH/"phase4.py")
m=importlib.util.module_from_spec(spec_mod)
# prevent phase4 main from running: it runs on import since no guard. Guard via argv.
sys.argv=["diag","--smoke-noop"]
# phase4 runs PART 1 at import unless --smoke. We can't use --smoke (it sys.exit). So
# instead import by executing only the defs: read source up to the PART 1 marker.
src=(SCRATCH/"phase4.py").read_text(encoding="utf-8")
cut=src.index("if \"--smoke\" in sys.argv")
exec(compile(src[:cut], "phase4_defs", "exec"), m.__dict__)
g=m.__dict__

SENS=g["SENS"]; q_for=g["q_for"]; load_cell=g["load_cell"]; run_attacker=g["run_attacker"]
for ds in SENS:
    for spec in SENS[ds]:
        qi=q_for(ds,spec)
        # first available real cell
        c=None
        for gen in g["GENS"]:
            for eps in g["EPS"]:
                c=load_cell(ds,spec,gen,eps,11,qi)
                if c is not None: break
            if c is not None: break
        if c is None:
            print(f"{ds:20s}/{spec:16s} NO CELL"); continue
        K=len(c["lv"]); P=len(c["pv"]); W=c["Xs"].shape[1]
        line=f"{ds:20s}/{spec:16s} K={K:3d} P={P:5d} ohe_w={W:4d} | "
        for a in ["CM","GBM","LOGIT"]:
            t0=time.time()
            try:
                run_attacker(a,c,11); dt=time.time()-t0; line+=f"{a}={dt*1000:7.0f}ms "
            except Exception as e:
                line+=f"{a}=ERR({type(e).__name__}) "
        print(line, flush=True)
print("done")
