# Produces: a key-number verification table from committed immutable results.
# Run: python scripts/verify_bdma_results.py --output results/verification/key_numbers.csv
"""Verify the manuscript's requested headline numbers without editing results."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode=True
import argparse,csv,hashlib,json
import numpy as np
import pandas as pd


def verify(root=None):
    root=Path(root) if root else Path(__file__).resolve().parents[1]; rows=[]
    def read(path): return pd.read_csv(root/path,float_precision='round_trip')
    def add(claim,expected,value,source,calculation):
        rows.append({'claim':claim,'expected':expected,'observed':value,'status':'MATCH' if str(value)==str(expected) else 'MISMATCH','source':source,'column_or_calculation':calculation})
    path='results/phase9/T5_runtime/T5_runtime.csv'; r=read(path); t=r[(r.profile=='acs_binary')&(r.n_per_side==1000000)].set_index('method').seconds
    add('Speedup at 1e6 per side','4587',str(round(t.naive_record_permutation/t.exact_convolution)),path,'round(naive_record_permutation seconds / exact_convolution seconds); ACS binary')
    path='results/phase9/T1_exact_null/T1_validation_v3.csv'; v=read(path).set_index('family')
    add('Attribute threshold correlation','0.9997',f'{v.loc["attribute","tau_correlation"]:.4f}',path,'tau_correlation; family=attribute')
    add('Memorization threshold correlation','0.9998',f'{v.loc["memorization","tau_correlation"]:.4f}',path,'tau_correlation; family=memorization')
    add('Validated fixed cells','2706',str(int(v.n_fixed_cells.sum())),path,'sum(n_fixed_cells); 986 attribute + 1720 memorization')
    path='results/phase9/T3_nullsim/T3_rejection_rates.csv'; f=read(path); f=f[f.alpha==.05]
    for method,expected in [('independent_seed_mean','0.187'),('AM2','0.003'),('Bonferroni','0.057')]:
        add(method+' maximum FPR at .05',expected,f'{f[f.method==method].rejection_rate.max():.3f}',path,'max(rejection_rate); alpha=.05 across all existing cases and designs')
    path='results/phase9/figures/fig_scale_law_source_v2.csv'; s=read(path)
    for series,expected in [('memorization/AGEP','-0.499'),('attribute/DIS','-0.501')]:
        g=s[(s.panel=='scale')&(s.series==series)&(s.method=='convolution_median_three_seeds')].sort_values('n')
        slope=float(np.polyfit(np.log(g.n),np.log(g.centered_tau05),1)[0]); add(series+' plotted scale-law slope',expected,f'{slope:.3f}',path,'log-log slope of existing centered_tau05 median-curve points; verification only')
    path='results/phase10/P10_combined.csv'; c=read(path); clean=c[(c.f==0)&(c.status=='COMPUTED')]
    add('AM2 clean-release rejections','0/24',f'{int(clean.AM2_reject.sum())}/{len(clean)}',path,'sum(AM2_reject) / count; f=0')
    path='results/phase10/P10_floors.csv'; d=read(path)
    for n,expected in [(5000,'0.075'),(50000,'0.02')]:
        value=d[(d.instrument=='memorization')&(d.target=='AGEP')&(d.n==n)].AM2_floor.iloc[0]; add(f'AGEP AM2 floor at n={n}',expected,f'{value:g}',path,'AM2_floor; instrument=memorization, target=AGEP')
    manifest=read('results/SOURCE_MANIFEST.csv')
    for row in manifest.itertuples(): assert hashlib.sha256((root/row.file).read_bytes()).hexdigest()==row.sha256,row.file
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path); args=parser.parse_args(); result=verify()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8',newline='') as f: result.to_csv(f,index=False)
    print(result.to_string(index=False)); raise SystemExit(0 if result.status.eq('MATCH').all() else 1)
