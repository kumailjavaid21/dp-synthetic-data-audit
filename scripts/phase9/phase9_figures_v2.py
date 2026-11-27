# Produces: outputs_v3/phase9/; original algorithms retained.
# Run: python scripts/phase9/phase9_figures_v2.py --project-root D:\myproject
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
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm
DEST=OUT/'figures'; COLORS=['#0072B2','#D55E00','#009E73','#CC79A7']


def save(fig,name,df):
    cout(df,DEST/(name+'_source.csv'))
    for suffix in ['.pdf','.png','.eps']:
        p=fresh(DEST/(name+suffix)); fig.savefig(p,dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    config=pd.concat([readcsv(ROOT/f'outputs_v3/phase8/S2_config/S2_config_pvalues_{f}.csv') for f in ['memorization','attribute']],ignore_index=True); fig,ax=plt.subplots(figsize=(5.7,4.7))
    for color,(family,g) in zip(COLORS,config.groupby('family')): ax.scatter(g.old_T3_p,g.p_AM2,s=22,color=color,label=family,edgecolors='white',linewidths=.3)
    ax.plot([1e-5,1],[1e-5,1],color='0.5',ls='--',lw=1); ax.axhline(.05,color='0.4',ls=':'); ax.axvline(.05,color='0.4',ls=':'); ax.set(xscale='log',yscale='log',xlim=(1e-5,1.1),ylim=(1e-5,1.1),xlabel='Old independent-seed configuration p',ylabel='Prespecified AM2 p'); ax.legend(frameon=False); fig.tight_layout(); save(fig,'fig_pvalue_shift',config[['config','family','old_T3_p','p_AM2']])
    cells=readcsv(latest(OUT/'T2_bigdata/T2_cells.csv')); cells=cells[cells.status=='COMPUTED']; detection=readcsv(latest(OUT/'T2_bigdata/T2_detection_matrix.csv')); runtime=readcsv(latest(OUT/'T5_runtime/T5_runtime.csv')); fig,axes=plt.subplots(1,2,figsize=(11,4.4)); source=[]
    for color,(inst,target) in zip(COLORS,[('attribute','DIS'),('memorization','AGEP')]):
        g=cells[(cells.f==0)&(cells.instrument==inst)&(cells.target==target)]; med=g.groupby('n')[['tau05','normal_tau05','null_mean']].median().reset_index(); axes[0].plot(med.n,med.tau05-med.null_mean,'o-',color=color,label=f'{inst}: {target}, convolution'); axes[0].plot(med.n,med.normal_tau05-med.null_mean,'--',color=color,label=f'{inst}: {target}, normal')
        for r in med.itertuples(): source.append({'panel':'scale','series':inst+'/'+target,'n':r.n,'tau05':r.tau05,'normal_tau05':r.normal_tau05,'null_mean':r.null_mean,'plotted_centered_tau05':r.tau05-r.null_mean})
        if 'check_tau05' in g:
            check=g[g.check_tau05.notna()].assign(centered_check=lambda x:x.check_tau05-x.null_mean).groupby('n').centered_check.median(); axes[0].scatter(check.index,check.values,color=color,marker='x',s=50)
    rare=runtime[(runtime.profile=='dropout_rare')&(runtime.method=='exact_convolution')&(runtime.status=='COMPUTED')].sort_values('n_per_side')
    if len(rare):
        axes[0].plot(rare.n_per_side,rare.tau05-rare.theoretical_mean,'s-',color=COLORS[2],label='Nacionality profile, convolution'); axes[0].plot(rare.n_per_side,norm.ppf(.95)*np.sqrt(rare.theoretical_variance),'--',color=COLORS[2],label='Nacionality profile, normal')
        for r in rare.itertuples(): source.append({'panel':'scale','series':'resampled Nacionality profile','n':r.n_per_side,'tau05':r.tau05,'normal_tau05':r.theoretical_mean+norm.ppf(.95)*math.sqrt(r.theoretical_variance),'null_mean':r.theoretical_mean,'plotted_centered_tau05':r.tau05-r.theoretical_mean})
    axes[0].set(xscale='log',yscale='log',xlabel='Evaluation records per side',ylabel='Centered 95% threshold: tau - null mean'); axes[0].legend(frameon=False,fontsize=7)
    mat=detection[(detection.instrument=='memorization')&(detection.target=='DIS')].pivot(index='f',columns='n',values='p_AM2'); vals=np.where(np.isnan(mat.to_numpy()),np.nan,(mat.to_numpy()<=.05).astype(float)); im=axes[1].imshow(vals,aspect='auto',origin='lower',cmap=matplotlib.colors.ListedColormap(['#EEEEEE',COLORS[0]]),vmin=0,vmax=1); axes[1].set_xticks(np.arange(len(mat.columns)),[f'{n/1000:g}k' for n in mat.columns],rotation=40); axes[1].set_yticks(np.arange(len(mat.index)),[f'{f:g}' for f in mat.index]); axes[1].set(xlabel='Evaluation records per side',ylabel='Spiked member fraction',title='Memorization / DIS: AM2 rejects')
    for i,f in enumerate(mat.index):
        for j,n in enumerate(mat.columns):
            if np.isfinite(mat.loc[f,n]): axes[1].text(j,i,'yes' if vals[i,j] else 'no',ha='center',va='center',color='white' if vals[i,j] else 'black',fontsize=7)
            source.append({'panel':'detection','series':'memorization/DIS','n':n,'f':f,'p_AM2':mat.loc[f,n]})
    fig.tight_layout(); save(fig,'fig_scale_law',pd.DataFrame(source))
    rates=readcsv(latest(OUT/'T3_nullsim/T3_rejection_rates.csv')); fig,axes=plt.subplots(2,2,figsize=(11,7),sharey=True); methods=['independent_seed_mean','AM2','Bonferroni','joint_design']; designs=['shared90','shared885','overlapping','independent']; plotdata=[]
    # Fully specified representative figure; the source table retains all cases.
    for ax,(ds,inst) in zip(axes.ravel(),[(d,i) for d in ['acs_pums','uci_adult'] for i in ['attribute','memorization']]):
        target='DIS' if ds=='acs_pums' else 'sex'; g=rates[(rates.dataset==ds)&(rates.instrument==inst)&(rates.generator=='mst')&(rates.epsilon==1)&(rates.target==target)&(rates.alpha==.05)]
        for j,(method,color) in enumerate(zip(methods,COLORS)):
            p=g[g.method==method].set_index('design').reindex(designs); x=np.arange(4)+(j-1.5)*.16; ax.errorbar(x,p.rejection_rate,yerr=np.vstack([p.rejection_rate-p.CP95_low,p.CP95_high-p.rejection_rate]),fmt='o',color=color,ms=4,capsize=2,label=method)
        ax.axhline(.05,color='0.35',ls='--',lw=1); ax.set_xticks(range(4),['Shared\nh=90','Shared\nh=885','Overlap','Disjoint']); ax.set_title(ds+' / '+inst+' / '+target); ax.set_ylabel('False-rejection rate'); plotdata.append(g)
    axes[0,0].legend(frameon=False,fontsize=7); fig.suptitle('MST epsilon=1; alpha=.05; R=2000; exact Clopper-Pearson intervals'); fig.tight_layout(); save(fig,'fig_multisplit_fpr',rates)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2)); markers=['o','s','^']; names=['naive_record_permutation','hypergeometric_MC','exact_convolution']
    for ax,(which,g) in zip(axes,runtime.groupby('profile',sort=True)):
        for method,color,marker in zip(names,COLORS,markers):
            p=g[(g.method==method)&(g.status=='COMPUTED')].sort_values('n_per_side'); ax.plot(p.n_per_side,p.seconds,marker=marker,color=color,label=method)
        ax.set(xscale='log',yscale='log',xlabel='Evaluation records per side',ylabel='Calibration time (seconds)',title=which); ax.legend(frameon=False,fontsize=7)
    fig.tight_layout(); save(fig,'fig_runtime',runtime); mout('All four figures are new data figures, saved as PDF, 600-dpi PNG and EPS as explicitly requested. Figure-specific source tables accompany them. fig_multisplit_fpr shows prespecified representative MST epsilon=1 binary targets at alpha=.05; its source CSV retains all datasets, generators, epsilons, instruments, targets, designs and both alpha levels. fig_scale_law plots tau minus the exact null mean, because unequal class support can give nonzero means; raw tau and null means remain in the source table. It uses clean-release median thresholds across the three large-data seeds and a separately resampled Nacionality profile; it does not label resampled-profile points as new generator runs.\n',DEST/'FIGURE_NOTES.md'); print('FIGURES_COMPLETE',flush=True)
if __name__=='__main__': main()
