# Produces: a toy identity-control cell and a published DP-cell null replay.
# Run: python scripts/smoke_grid_cell.py
"""Small end-to-end scoring/calibration check; no public records are used.

The generated cell is explicitly a nonprivate identity positive control,
not a claimed DP release. A stored MST cell is independently replayed from
published sufficient counts, without regenerating its release or records.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode=True
import argparse,json,warnings
import numpy as np
import pandas as pd
from dp_tabaudit.inference import exact_null,am2,bonferroni
from dp_tabaudit import _exact_null_phase9 as phase9


def balanced_accuracy(y,p):
    return float(np.mean([np.mean(p[y==k]==k) for k in np.unique(y)]))


def run():
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message=r'\[dp_tabaudit.generators\] failed to import')
        from dp_tabaudit.generators.identity import IdentityGenerator
    rng=np.random.default_rng(20261128); size=40
    train=pd.DataFrame({'Q':np.arange(size),'S':rng.integers(0,2,size=size)})
    test=pd.DataFrame({'Q':np.arange(size,2*size),'S':rng.integers(0,2,size=size)})
    generator=IdentityGenerator().fit(train,meta={},epsilon=1.,delta=1e-5,seed=11)
    synth=generator.sample(size); query=pd.concat([train,test],ignore_index=True); actual=query.S.to_numpy(); member=np.arange(2*size)<size
    distances=(query.Q.to_numpy()[:,None]-synth.Q.to_numpy()[None,:])**2
    memory=synth.S.to_numpy()[np.argmin(distances,axis=1)]
    lookup=synth.groupby('Q').S.agg(lambda x:int(x.mode().iloc[0])); attribute=query.Q.map(lookup).fillna(int(synth.S.mode().iloc[0])).to_numpy(int)
    controls={}
    for instrument,prediction in [('memorization',memory),('attribute',attribute)]:
        advantage=balanced_accuracy(actual[member],prediction[member])-balanced_accuracy(actual[~member],prediction[~member]); counts=phase9.profile(actual,prediction==actual,member)
        r=exact_null(counts[:,0],counts[:,2],counts[:,1],advantage)
        assert advantage>0 and r.p_upper<=.05
        controls[instrument]={'advantage':advantage,'p_upper':r.p_upper,'AM2_single_split':am2([r.p_upper]),'Bonferroni_single_split':bonferroni([r.p_upper]),'method':r.method}
    root=Path(__file__).resolve().parents[1]; cells=pd.read_csv(root/'results/phase9/T1_exact_null/T1_cells_exact_v3.csv',float_precision='round_trip'); classes=pd.read_csv(root/'results/phase9/T1_exact_null/T1_class_variance_v2.csv',float_precision='round_trip')
    row=cells[(cells.status=='COMPUTED')&(cells.generator=='mst')].iloc[0]; c=classes[classes.cell_id==row.cell_id].sort_values('class_index'); assert len(c)>0
    r=exact_null(c.N,c.n_member,c.C,row.observed)
    comparisons={'p_lower':abs(r.p_lower-row.p_lower),'p_upper':abs(r.p_upper-row.p_upper),'tau_alpha':abs(r.tau_alpha-row.tau05),'null_mean':abs(r.null_mean-row.null_mean),'null_var':abs(r.null_var-row.null_variance)}
    assert max(comparisons.values())<1e-12,comparisons
    return {'passed':True,'toy_generator':'identity (nonprivate positive control)','toy_seed':20261128,'toy_n_per_side':size,'toy_two_instrument_results':controls,'published_DP_cell':row.cell_id,'published_sufficient_counts_replayed':len(c),'published_statistic_absolute_errors':comparisons,'raw_or_synthetic_records_written':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--output',type=Path); args=parser.parse_args(); result=run(); text=json.dumps(result,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as f: f.write(text+'\n')
    print(text)
