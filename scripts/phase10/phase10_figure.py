# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_figure.py --project-root D:\myproject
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
from phase10_common import *
import os
os.environ['MPLCONFIGDIR']=str(OUT/'figures/mplconfig')
(OUT/'figures').mkdir(exist_ok=True); (OUT/'figures/mplconfig').mkdir(exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    source=readcsv(latest(OUT/'P10_figure_source.csv')); colors=['#0072B2','#D55E00','#009E73']; markers=['o','s','D']; fig,ax=plt.subplots(figsize=(10.5,5.5)); handles=[]
    for i,((inst,target),color,marker) in enumerate(zip(PAIRS,colors,markers)):
        g=source[(source.instrument==inst)&(source.target==target)].sort_values('n'); ax.plot(g.n,g.AM2_floor,color=color,marker=marker,lw=1.8,ms=5); ax.plot(g.n,g.fitted_median_per_split_f_star.where(g.fitted_median_per_split_f_star<=.10),color=color,ls='--',lw=1.5)
        censored=g[g.AM2_floor_text=='NONE ≤ 0.10']; band=.118+i*.004; ax.scatter(censored.n,np.full(len(censored),band),marker='^',color=color,s=55)
        above=g[g.fitted_median_per_split_f_star>.10]; ax.scatter(above.n,np.full(len(above),band),marker='^',facecolors='none',edgecolors=color,s=60)
        handles.append(Line2D([0],[0],color=color,marker=marker,lw=1.8,label=inst+'/'+target))
    handles.extend([Line2D([0],[0],color='0.25',ls='--',lw=1.5,label='Median per-split f*: full-grid fitted formula'),Line2D([0],[0],color='0.25',marker='^',ls='none',label='NONE ≤ .10 (filled); prediction > .10 (open)')]); ax.legend(handles=handles,frameon=False,fontsize=8,loc='upper right'); ax.axhline(.10,color='0.6',ls=':',lw=1); ax.set_xscale('log'); ax.set_xticks(SIZES,[f'{n/1000:g}k' for n in SIZES],rotation=30); ax.set_ylim(-.002,.14); ax.set_yticks([0,.02,.04,.06,.08,.10,.122],['0','.02','.04','.06','.08','.10','censored']); ax.set_xlabel('Evaluation records per side (nested subsets)'); ax.set_ylabel('Smallest detected member-copy fraction'); ax.set_title('Observed AM2 detection floor and per-split planning formula'); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); outputs=[]
    for suffix in ['.pdf','.png','.eps']:
        path=fresh(OUT/'figures'/('fig_detection_floor'+suffix)); fig.savefig(path,dpi=600,bbox_inches='tight',facecolor='white'); outputs.append(str(path))
    plt.close(fig); path=cout(source,OUT/'figures/fig_detection_floor_source.csv'); jout({'figure_paths':outputs,'source':str(path),'prediction_level':'Dashed curve is median of all three valid per-split alpha=.05 formula crossings; solid curve uses primary AM2 across three splits. This overlay is descriptive, not a claim of matching significance levels or 80% power. Secondary level-matched AM2-normal predictions are retained in P10_AM2_normal_prediction.csv.','censor_band':'Triangle positions above .10 are display offsets, not measured fractions. Undefined/nonpositive-slope formula predictions are omitted; their counts remain in the source table.','fit_scope':'Full-grid formula is retrospective. Frozen old-grid forecasts are reported separately in the prediction tables.','phase9_figure_modified':False},OUT/'figures/FIGURE_INDEX.json'); print('FIGURE_COMPLETE',outputs,flush=True)
if __name__=='__main__': main()
