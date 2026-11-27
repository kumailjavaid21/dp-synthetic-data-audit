# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_scale_final.py --project-root D:\myproject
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
import os
os.environ['MPLCONFIGDIR']=str(OUT/'figures/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm


def main():
    dest=OUT/'figures'; cells=readcsv(latest(OUT/'T2_bigdata/T2_cells.csv')); cells=cells[(cells.status=='COMPUTED')&(cells.f==0)]; matrix=readcsv(latest(OUT/'T2_bigdata/T2_detection_matrix.csv')); runtime=readcsv(latest(OUT/'T5_runtime/T5_runtime.csv')); colors=['#0072B2','#D55E00','#009E73']; fig,axes=plt.subplots(1,2,figsize=(12,6.6),gridspec_kw={'width_ratios':[1,1.3]}); source=[]
    for color,(inst,target) in zip(colors,[('attribute','DIS'),('memorization','AGEP')]):
        g=cells[(cells.instrument==inst)&(cells.target==target)].copy(); g['centered_tau']=g.tau05-g.null_mean; g['normal_centered_tau']=g.normal_tau05-g.null_mean; median=g.groupby('n')[['centered_tau','normal_centered_tau','tau05','null_mean']].median().reset_index(); label=inst+'/'+target
        axes[0].plot(median.n,median.centered_tau,'o-',ms=4,color=color,label=label+': convolution'); axes[0].plot(median.n,median.normal_centered_tau,'--',color=color,label=label+': closed form')
        check=g[g.check_tau05.notna()].assign(value=lambda x:x.check_tau05-x.null_mean).groupby('n').value.median(); axes[0].scatter(check.index,check,marker='x',s=55,color=color)
        for r in median.itertuples(): source.append({'panel':'scale','series':label,'method':'convolution_median_three_seeds','n':r.n,'raw_tau05':r.tau05,'null_mean':r.null_mean,'centered_tau05':r.centered_tau,'closed_form_centered_tau05':r.normal_centered_tau})
        for n,value in check.items(): source.append({'panel':'scale','series':label,'method':'B2000_MC_median_three_seeds','n':n,'centered_tau05':value})
    rare=runtime[(runtime.profile=='dropout_rare')&(runtime.status=='COMPUTED')]; exact=rare[rare.method=='exact_convolution'].sort_values('n_per_side'); mc=rare[rare.method=='hypergeometric_MC'].sort_values('n_per_side')
    axes[0].plot(exact.n_per_side,exact.tau05-exact.theoretical_mean,'s-',ms=4,color=colors[2],label='Nacionality profile: convolution'); axes[0].plot(exact.n_per_side,norm.ppf(.95)*np.sqrt(exact.theoretical_variance),'--',color=colors[2],label='Nacionality profile: closed form'); axes[0].scatter(mc.n_per_side,mc.tau05-mc.theoretical_mean,marker='x',s=55,color=colors[2])
    for r in rare.itertuples(): source.append({'panel':'scale','series':'resampled Nacionality profile','method':r.method,'n':r.n_per_side,'raw_tau05':r.tau05,'null_mean':r.theoretical_mean,'centered_tau05':r.tau05-r.theoretical_mean,'closed_form_centered_tau05':norm.ppf(.95)*math.sqrt(r.theoretical_variance)})
    axes[0].set(xscale='log',yscale='log',xlabel='Evaluation records per side',ylabel='Centered 95% threshold: tau - null mean',title='(a) Conditional noise and closed form'); axes[0].legend(frameon=False,fontsize=7.5,loc='upper right')
    combinations=[('attribute','DIS'),('memorization','AGEP'),('memorization','DIS')]; fracs=sorted(matrix.f.unique()); sizes=sorted(matrix.n.unique()); rows=[]; labels=[]
    for inst,target in combinations:
        for frac in fracs:
            selected=matrix[(matrix.instrument==inst)&(matrix.target==target)&(matrix.f==frac)].set_index('n'); row=[]
            for n in sizes:
                p=float(selected.loc[n,'p_AM2']) if n in selected.index else np.nan; row.append(float(p<=.05) if np.isfinite(p) else np.nan); source.append({'panel':'detection','series':inst+'/'+target,'f':frac,'n':n,'p_AM2':p,'AM2_reject':bool(p<=.05) if np.isfinite(p) else 'NOT COMPUTED'})
            rows.append(row); labels.append(('Attr ' if inst=='attribute' else 'Mem ')+target+f' | f={frac:g}')
    image=axes[1].imshow(np.array(rows),origin='upper',aspect='auto',cmap=matplotlib.colors.ListedColormap(['#EEEEEE',colors[0]]),vmin=0,vmax=1); axes[1].set_xticks(range(len(sizes)),[f'{n/1000:g}k' for n in sizes],rotation=40); axes[1].set_yticks(range(len(labels)),labels,fontsize=7); axes[1].set(xlabel='Evaluation records per side',title='(b) AM2 detection across all tested targets')
    for i,row in enumerate(rows):
        for j,value in enumerate(row): axes[1].text(j,i,'yes' if value==1 else ('no' if value==0 else 'NC'),ha='center',va='center',fontsize=7,color='white' if value==1 else 'black')
    for y in [len(fracs)-.5,2*len(fracs)-.5]: axes[1].axhline(y,color='white',lw=3)
    fig.tight_layout(); outputs=[]
    for ext in ['.pdf','.png','.eps']:
        p=fresh(dest/('fig_scale_law'+ext)); fig.savefig(p,dpi=600,bbox_inches='tight',facecolor='white'); outputs.append(str(p))
    plt.close(fig); sourcepath=cout(pd.DataFrame(source),dest/'fig_scale_law_source.csv'); jout({'figure_paths':outputs,'source_table':str(sourcepath),'note':'Final scale figure includes all three instrument/target matrices. Scale panel plots tau-E(A); raw thresholds and exact means are retained in its source table. MC crosses are B2000 in the new large-data run and B10000 on the separately resampled rare-class profile. No new release was generated for the profile curve.'},dest/'SCALE_FINAL_FILES.json'); print('FINAL_SCALE_FIGURE',outputs,sourcepath,flush=True)
if __name__=='__main__': main()
