# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/cohort2.py --project-root D:\myproject
"""Cohort-2 (stronger-attacker attribute-only re-run) reconciliation.
Counting unit = (dataset, target, generator, epsilon, seed), seeds={11,22,33}.
Plan = 12 (dataset,target) configs x 6 gen x 5 eps x 3 seed = 1080.
Classifies each planned-but-not-evaluated cell by reason using the SAME schema
logic as phase4.py (public QI + public label schema; out-of-schema synth rows dropped).
Prints the reconciliation and the summary table. Does not edit any file here."""
from __future__ import annotations
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import warnings; warnings.filterwarnings("ignore")
import sys
from pathlib import Path
import numpy as np, pandas as pd
try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
SCRATCH=Path(_bdma_paths.path(r"C:\Users\Kumail\AppData\Local\Temp\claude\680b45e8bf79f1ad\16c93cf4-35b8-4293-8d6c-6e1d9000a49f\scratchpad"))
src=(SCRATCH/"phase4.py").read_text(encoding="utf-8"); cut=src.index('if "--smoke" in sys.argv')
G={}; exec(compile(src[:cut],"phase4_defs","exec"),G)
SENS=G["SENS"]; q_for=G["q_for"]; GENS=G["GENS"]; EPS=G["EPS"]; SEEDS=G["SEEDS"]
GRID=G["GRID"]; splits=G["splits"]; read_syn=G["read_syn"]; label_str=G["label_str"]
build_Q=G["build_Q"]
REPO=Path(_bdma_paths.path(r"D:\myproject")); OUT=REPO/"outputs_v3"/"phase4"

configs=[(ds,sp) for ds in SENS for sp in SENS[ds]]      # 12 (dataset,target)
planned=[(ds,sp,gen,eps,seed) for (ds,sp) in configs for gen in GENS for eps in EPS for seed in SEEDS]
res=pd.read_csv(OUT/"part1_cells.csv")
evaluated=set((r.dataset,r.spec,r.generator,float(r.epsilon),int(r.seed)) for r in res.itertuples())

def classify(ds,sp,gen,eps,seed):
    spth=GRID/ds/gen/f"eps{eps}"/f"seed{seed}"/"synth.csv"
    if not spth.exists():
        return ("no_synth_structural" if (gen=="pate_gan" and ds=="uci_heart_disease") else "no_synth_other")
    tr,te=splits(ds,seed); synth=read_syn(spth)
    ss=label_str(synth,sp); sm=label_str(tr,sp); sn=label_str(te,sp)
    if ss is None or sm is None or sn is None: return "label_missing"
    lv=set(pd.unique(np.concatenate([sm,sn])))
    keep=np.isin(ss,list(lv))
    if keep.sum()<2 or len(np.unique(ss[keep]))<2:
        return "schema_ineligible" if keep.sum()==0 else "degenerate_inschema"
    b=build_Q(synth,tr,te,q_for(ds,sp))
    if b is None: return "qi_unavailable"
    return "SHOULD_HAVE_EVAL"

excl=[]
for cell in planned:
    if cell in evaluated: continue
    excl.append((*cell,classify(*cell)))
E=pd.DataFrame(excl,columns=["dataset","target","generator","epsilon","seed","reason"])

print("="*96)
print(f"COHORT 2 — stronger-attacker attribute-only re-run (Phase 4 Part 1)")
print("="*96)
print(f"counting unit          : (dataset, target, generator, epsilon, seed)")
print(f"configs (dataset,target): {len(configs)}  -> {sorted(set(configs))}")
print(f"seeds                  : {SEEDS}  (3 seeds; primary grid uses 5)")
print(f"planned  = {len(configs)} x {len(GENS)} gen x {len(EPS)} eps x {len(SEEDS)} seed = {len(planned)}")
print(f"evaluated (part1_cells): {len(evaluated)}")
print(f"excluded               : {len(planned)-len(evaluated)}  (== {len(excl)})")
print("\nEXCLUSIONS BY REASON:")
print(E.reason.value_counts().to_string())
print("\nEXCLUSIONS BY (reason, generator, target-group):")
E["group"]=E.apply(lambda r: f"{r.generator} x {r.dataset}/{r.target}",axis=1)
roll=E.groupby(["reason","generator"]).agg(cells=("seed","size")).reset_index()
print(roll.to_string(index=False))
print("\nEXCLUSION DETAIL per (generator,dataset,target) [cells & reason]:")
det=E.groupby(["generator","dataset","target","reason"]).size().reset_index(name="cells")
print(det.to_string(index=False))

# evaluated coverage per generator (sanity)
print("\nEVALUATED cells per generator:")
print(res.generator.value_counts().to_string())
# save detail for reference
E.to_csv(OUT/"cohort2_exclusions.csv",index=False)
print(f"\nwrote {OUT/'cohort2_exclusions.csv'}")
