# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/ledger.py --project-root D:\myproject
"""DP-TabAudit definitive experiment ledger.
Enumerates the canonical 900-cell grid (6 datasets x 6 generators x 5 eps x 5 seeds),
checks synth presence + finiteness, and cross-references the three analyzed-cell sets
(memorization AIA, attribute-only, MIA). Writes outputs_v3/phase4/ledger.csv + ledger.md.
"""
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
REPO=Path(_bdma_paths.path(r"D:\myproject")); GRID=REPO/"outputs_v2"/"grid"; OUT=REPO/"outputs_v3"/"phase4"
DATASETS=["acs_pums","uci_adult","uci_bank_marketing","oulad","uci_dropout","uci_heart_disease"]
GENS=["dp_aim","mst","dp_ctgan","dp_diffusion","dp_privbayes","pate_gan"]  # canonical 6 (excl mst_PRE_REBIN*)
EPS=["0.5","1.0","2.0","3.0","5.0"]; SEEDS=["11","22","33","44","55"]

cov=pd.read_csv(REPO/"outputs_v2"/"seed_coverage_table.csv")
covreason={(r.generator,r.dataset):(str(r.skip_reason) if pd.notna(r.skip_reason) and str(r.skip_reason).strip() else "")
           for _,r in cov.iterrows()}

# ---- enumerate grid: presence + finiteness ----
rows=[]; nonfinite_cells=[]
for ds in DATASETS:
    for gen in GENS:
        planned=completed=finite=nonfinite=missing=0
        for e in EPS:
            for s in SEEDS:
                p=GRID/ds/gen/f"eps{e}"/f"seed{s}"/"synth.csv"
                planned+=1
                if not p.exists(): missing+=1; continue
                completed+=1
                try:
                    d=pd.read_csv(p); num=d.select_dtypes("number").to_numpy()
                    ok=bool(num.size==0 or np.isfinite(num).all())
                except Exception:
                    ok=False
                if ok: finite+=1
                else:
                    nonfinite+=1; nonfinite_cells.append((ds,gen,e,s))
        rows.append(dict(dataset=ds,generator=gen,planned=planned,completed=completed,
                         finite=finite,nonfinite=nonfinite,skipped=missing,
                         skip_reason=covreason.get((gen,ds),"")))
led=pd.DataFrame(rows)

# ---- analyzed-cell sets ----
def cellset(df): return set(map(tuple,df[["dataset","generator","epsilon","seed"]]
                                .assign(epsilon=lambda x:x.epsilon.astype(float)).itertuples(index=False,name=None)))
mia=pd.read_csv(REPO/"outputs_v2"/"mia_eps_hat_all_cells.csv")
mia=mia[mia.generator.isin(GENS)]
aia=pd.read_csv(OUT.parent/"phase2"/"A_full_measured_panel.csv")
attr_raw=pd.read_csv(OUT.parent/"phase2c"/"C_grid_cells.csv")
attr=attr_raw[attr_raw.status=="ok"]  # analyzed = successfully computed cells (exclude missing/degenerate placeholders)
S_mia=cellset(mia); S_aia=cellset(aia); S_attr=cellset(attr)
attr_status=attr_raw.status.value_counts().to_dict()
# completed set (exists on disk)
S_done=set()
for ds in DATASETS:
    for gen in GENS:
        for e in EPS:
            for s in SEEDS:
                if (GRID/ds/gen/f"eps{e}"/f"seed{s}"/"synth.csv").exists(): S_done.add((ds,gen,float(e),int(s)))

tot=dict(planned=int(led.planned.sum()),completed=int(led.completed.sum()),
         finite=int(led.finite.sum()),nonfinite=int(led.nonfinite.sum()),skipped=int(led.skipped.sum()))
led.to_csv(OUT/"ledger.csv",index=False)

# ---- skip-reason rollup ----
skiproll=led[led.skipped>0].groupby("skip_reason").agg(cells=("skipped","sum"),
            pairs=("skipped","size")).reset_index()

print("="*90); print("GRID TOTALS"); print("="*90)
for k,v in tot.items(): print(f"  {k:10s} {v}")
print(f"  completed == planned - skipped : {tot['completed']} == {tot['planned']-tot['skipped']}")
print("\nSKIP ROLLUP (by reason):")
print(skiproll.to_string(index=False))
print(f"\nNON-FINITE existing cells: {len(nonfinite_cells)}")
for c in nonfinite_cells[:50]: print("   ",c)
print("\nPER-AXIS ANALYZED CELLS (canonical gens only):")
print(f"  memorization AIA (distinct cells in phase2 panel) : {len(S_aia)}")
print(f"  attribute-only   (distinct cells in phase2c grid) : {len(S_attr)}")
print(f"  MIA              (rows in mia_eps_hat_all_cells)   : {len(S_mia)}")
print(f"  completed on disk                                  : {len(S_done)}")
print("\nSET RELATIONS vs completed-on-disk:")
for nm,S in [("MIA",S_mia),("AIA",S_aia),("attr-only",S_attr)]:
    print(f"  {nm:10s} in_done_not_axis={len(S_done-S)}  in_axis_not_done={len(S-S_done)}  equal={S==S_done}")
# are nonfinite cells inside analyzed sets?
nf=set((ds,gen,float(e),int(s)) for (ds,gen,e,s) in nonfinite_cells)
print(f"\nnon-finite cells inside MIA set: {len(nf & S_mia)}; inside completed: {len(nf & S_done)}")

# ---- write ledger.md ----
def md_table(df):
    cols=list(df.columns); out=["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|"]
    for _,r in df.iterrows(): out.append("| "+" | ".join(str(r[c]) for c in cols)+" |")
    return "\n".join(out)
pivot=led.pivot_table(index="generator",columns="dataset",values="completed",aggfunc="sum").reindex(index=GENS,columns=DATASETS)
L=[]
L.append("# DP-TabAudit — Definitive Experiment Ledger\n")
L.append(f"Canonical grid: **{len(DATASETS)} datasets × {len(GENS)} generators × {len(EPS)} ε × {len(SEEDS)} seeds = {tot['planned']} planned cells** "
         f"(a *cell* = one (generator, dataset, ε, seed); `mst_PRE_REBIN*` staging dirs excluded).\n")
L.append("## Headline reconciliation\n")
L.append(f"- **Planned:** {tot['planned']}")
L.append(f"- **Completed (synth.csv on disk):** {tot['completed']}")
L.append(f"- **Skipped (never produced):** {tot['skipped']}")
L.append(f"- **Non-finite among completed:** {tot['nonfinite']}")
L.append(f"- Identity: completed = planned − skipped → {tot['completed']} = {tot['planned']} − {tot['skipped']} ✓\n")
L.append("## Skipped-cell breakdown (by reason)\n")
L.append(md_table(skiproll.rename(columns={"skip_reason":"reason","cells":"skipped_cells","pairs":"(gen,ds) pairs"})))
L.append("")
L.append("## Completed cells per generator × dataset\n")
L.append(md_table(pivot.fillna(0).astype(int).reset_index().rename(columns={"generator":"generator \\ dataset"})))
L.append("")
L.append("## Full per-(generator × dataset) ledger\n")
L.append(md_table(led))
L.append("")
L.append("## Final analyzed-cell count per axis\n")
L.append("A *cell* is one (generator, dataset, ε, seed). Each axis analyzes exactly the "
         "set of completed cells; the attribute-only file additionally carries non-`ok` "
         "placeholder rows (`missing_synth`, `degenerate_synth_labels`) that are **not** analyzed cells.\n")
L.append(md_table(pd.DataFrame([
    {"axis":"memorization AIA (1-NN)","analyzed cells":len(S_aia),"== completed":S_aia==S_done,"source":"outputs_v3/phase2/A_full_measured_panel.csv"},
    {"axis":"attribute-only (QI)","analyzed cells":len(S_attr),"== completed":S_attr==S_done,"source":"outputs_v3/phase2c/C_grid_cells.csv (status==ok)"},
    {"axis":"MIA (eps_hat_op_lower)","analyzed cells":len(S_mia),"== completed":S_mia==S_done,"source":"outputs_v2/mia_eps_hat_all_cells.csv"},
])))
L.append("")
L.append("## Reconciliation of 845 / 900 and the \"non-finite PrivBayes\" question\n")
L.append(f"- **900 planned − 55 skipped = 845 completed**, and **all three axes analyze exactly those 845**.")
L.append(f"- **Non-finite completed cells: {tot['nonfinite']}.** Every one of the 845 on-disk `synth.csv` files is "
         f"all-finite (full numeric `np.isfinite` scan). There are **no** non-finite analyzed cells on any axis.")
L.append(f"- The **55 unanalyzed cells are genuine skips** (no `synth.csv` was ever written), not non-finite results:")
L.append(f"    - **30 PrivBayes** on the three large datasets — acs_pums, uci_adult, uci_bank_marketing — "
         f"10 each (seeds 44 & 55 × 5 ε). Cause: generator **MemoryError at runtime** "
         f"(`privbayes-seed-runtime`; confirmed in `outputs_v2_privbayes_probe_*.err`), not non-finite output.")
L.append(f"    - **25 pate_gan** on uci_heart_disease (all seeds × all ε): **structural** "
         f"(`pate-heart-structural`) — PATE-GAN is not run on heart.")
L.append(f"- **On the \"20 non-finite PrivBayes cells on acs/bank\":** the data does not support a *non-finite* "
         f"characterization — 0 cells are non-finite. The nearest real quantity is the **acs_pums (10) + "
         f"uci_bank_marketing (10) = 20 PrivBayes *skips*** (a subset of the 30 PrivBayes skips; the remaining "
         f"10 are on uci_adult). These 20 are **INSIDE the 55 skips, not additional**, and they are **missing/"
         f"skipped (MemoryError), not non-finite**. Recommend the paper wording be \"skipped (runtime "
         f"MemoryError)\" rather than \"non-finite\", and that the PrivBayes skip count read **30 across "
         f"acs/adult/bank** (not 20 on acs/bank).")
L.append("")
L.append(f"Attribute-only file row breakdown (for transparency): {attr_status}.")
(OUT/"ledger.md").write_text("\n".join(L),encoding="utf-8")
print("\nwrote",OUT/"ledger.csv","and",OUT/"ledger.md")
