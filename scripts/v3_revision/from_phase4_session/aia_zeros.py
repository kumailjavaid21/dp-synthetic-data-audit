# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/aia_zeros.py --project-root D:\myproject
"""READ-ONLY: characterise the exact-zero cells."""
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)

BASE = _bdma_paths.path(r"D:\myproject\outputs_v2\exhibits_8b")
FLAGGED = ["uci_bank_marketing", "acs_pums", "uci_dropout", "uci_heart_disease"]
e = pd.read_csv(BASE + r"\10E_dp_grid_aia.csv").rename(columns={"n_classes_synth":"n_classes"})
a = pd.read_csv(BASE + r"\11TA_dp_grid_aia.csv")
cols = ["dataset","generator","epsilon","seed","sensitive_attr","bal_mem","bal_non","aia_advantage","n_classes"]
df = pd.concat([e[cols], a[cols]], ignore_index=True)
df = df[df["dataset"].isin(FLAGGED)].copy()
df["is_zero"] = df["aia_advantage"] == 0.0

print(">>> Among EXACT-ZERO cells: is bal_mem==bal_non==0.0 ?")
z = df[df.is_zero]
print("  zero cells total:", len(z))
print("  of those, bal_mem==0.0 AND bal_non==0.0 :", int(((z.bal_mem==0.0)&(z.bal_non==0.0)).sum()))
print("  of those, bal_mem==bal_non but !=0      :", int((z.bal_mem!=0.0).sum()))
print()

print(">>> Zero-rate by (dataset, sensitive_attr), with median n_classes and median bal_mem")
g = df.groupby(["dataset","sensitive_attr"]).agg(
        n=("is_zero","size"), n_zero=("is_zero","sum"),
        med_nclass=("n_classes","median"),
        med_bal_mem=("bal_mem","median"),
        frac_bal0=("bal_mem", lambda s:(s==0.0).mean())).reset_index()
g["zero_rate"] = (g.n_zero/g.n).round(3)
print(g.to_string(index=False))
print()

print(">>> Zero-rate by (dataset, generator)")
g2 = df.groupby(["dataset","generator"]).agg(n=("is_zero","size"), n_zero=("is_zero","sum")).reset_index()
g2["zero_rate"]=(g2.n_zero/g2.n).round(3)
print(g2.to_string(index=False))
print()

print(">>> For high-cardinality attrs (n_classes>=1000): bal_mem / bal_non stats")
hc = df[df.n_classes>=1000]
print("  n cells:", len(hc), " frac exact-zero:", round((hc.aia_advantage==0).mean(),3))
print("  bal_mem: ", hc.bal_mem.describe()[["min","50%","max"]].to_dict())
print("  bal_non: ", hc.bal_non.describe()[["min","50%","max"]].to_dict())
print("  frac bal_mem==0:", round((hc.bal_mem==0).mean(),3), " frac bal_non==0:", round((hc.bal_non==0).mean(),3))
print()

print(">>> Low-card binary attrs (n_classes==2): zero rate & whether bal==0.5-type ties")
bc = df[df.n_classes==2]
print("  n cells:", len(bc), " frac exact-zero:", round((bc.aia_advantage==0).mean(),3))
print("  bal_mem unique sample:", sorted(bc.bal_mem.round(4).unique())[:12], "...")
