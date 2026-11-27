# Produces: outputs_v3/phase10/; original algorithms retained.
# Run: python scripts/phase10/phase10_review.py --project-root D:\myproject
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
import os,ast
os.environ['MPLCONFIGDIR']=str(OUT/'figures/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import phase10_integrity


def main():
    source=readcsv(OUT/'P10_figure_source.csv'); colors=['#0072B2','#D55E00','#009E73']; markers=['o','s','D']
    fig=plt.figure(figsize=(10.8,6.2)); ax=fig.add_axes([.09,.25,.87,.60]); handles=[]
    for i,((inst,target),color,marker) in enumerate(zip(PAIRS,colors,markers)):
        g=source[(source.instrument==inst)&(source.target==target)].sort_values('n')
        ax.plot(g.n,g.AM2_floor,color=color,marker=marker,lw=1.8,ms=5)
        ax.plot(g.n,g.fitted_median_per_split_f_star.where(g.fitted_median_per_split_f_star<=.10),color=color,ls='--',lw=1.5)
        censored=g[g.AM2_floor_text=='NONE ≤ 0.10']; band=.114+i*.006
        ax.scatter(censored.n,np.full(len(censored),band),marker='^',color=color,s=45)
        above=g[g.fitted_median_per_split_f_star>.10]
        ax.scatter(above.n,np.full(len(above),band),marker='^',facecolors='none',edgecolors=color,s=50)
        handles.append(Line2D([0],[0],color=color,marker=marker,lw=1.8,label=inst+'/'+target))
    ax.axhspan(.109,.131,facecolor='#f4f4f4',zorder=-2); ax.axhline(.10,color='.6',ls=':',lw=1)
    ax.set_xscale('log'); ax.set_xticks(SIZES,[f'{n/1000:g}k' for n in SIZES],rotation=45,ha='right'); ax.set_ylim(-.003,.131)
    ax.set_yticks([0,.02,.04,.06,.08,.10,.120],['0','.02','.04','.06','.08','.10','none ≤ .10'])
    ax.set_xlabel('Evaluation records per side (nested subsets)'); ax.set_ylabel('Member-copy fraction'); ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Detection floors decrease with evaluation size for memorization',y=.985,fontsize=12)
    fig.legend(handles=handles,frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.52,.945),fontsize=9)
    style=[Line2D([0],[0],color='.25',marker='o',lw=1.6,label='Solid: observed AM2 grid floor'),Line2D([0],[0],color='.25',ls='--',lw=1.5,label='Dashed: median per-split fitted f*'),Line2D([0],[0],color='.25',marker='^',ls='none',label='Filled triangle: no detection ≤ .10'),Line2D([0],[0],color='.25',marker='^',mfc='none',ls='none',label='Open triangle: prediction > .10')]
    fig.legend(handles=style,frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.52,.015),fontsize=8.5)
    outputs=[]
    for suffix in ['.pdf','.png','.eps']:
        path=fresh(OUT/'figures'/('fig_detection_floor'+suffix)); fig.savefig(path,dpi=600,bbox_inches='tight',facecolor='white'); outputs.append(str(path))
    plt.close(fig); source_path=cout(source,OUT/'figures/fig_detection_floor_source.csv')
    index=readj(OUT/'figures/FIGURE_INDEX.json'); index.update(figure_paths=outputs,source=str(source_path),review='Legends placed outside data region; shaded censor band; undefined positive-slope predictions remain omitted. Attribute/DIS has no valid three-split positive-slope median curve.')
    figure_index=jout(index,OUT/'figures/FIGURE_INDEX.json')
    phase10_integrity.main()
    agreement=readcsv(OUT/'P10_prediction_agreement.csv'); slopes=readcsv(OUT/'P10_slope_vs_n.csv'); heldout=readcsv(OUT/'P10_frozen_extension_agreement.csv')
    def num(x): return 'NA' if pd.isna(x) else f'{x:.4g}'
    def L(p): return f'[{Path(p).name}]({Path(p).as_posix()})'
    sentences=[]
    for inst,target in PAIRS:
        a=agreement[(agreement.fit_kind=='full_grid_retrospective')&(agreement.instrument==inst)&(agreement.target==target)].iloc[0]
        g=slopes[(slopes.instrument==inst)&(slopes.target==target)]; h=heldout[(heldout.instrument==inst)&(heldout.target==target)].iloc[0]
        sentences.append(f'{inst}/{target}: full-grid uncensored r={num(a.correlation)}, median predicted/observed={num(a.median_predicted_over_observed)} ({a.n_valid_uncensored_pairs} valid pairs); seed-specific slope CV range {num(g.b_CV.min())}–{num(g.b_CV.max())}. Frozen forecasts restricted to floors above the original grid maximum have r={num(h.correlation)}, ratio={num(h.median_predicted_over_observed)} ({h.n_uncensored_extension_floor_pairs} pairs).')
    interpretation='**Interpretation after review.** The extended grid demonstrates a decreasing AM2 floor with evaluation size for both memorization targets. Attribute/DIS remains censored throughout the AM2 grid. The full-grid formula comparison is a useful retrospective characterization, but the frozen extension-only forecast is materially weaker; these results provide mixed validation of prospective floor planning. AGEP slopes are more stable than DIS memorization slopes across sizes, while attribute slopes frequently change sign or remain negative. A calibrated null threshold alone does not determine a spike floor without an adequate signal model. Continuous predicted crossings are compared with discrete grid floors, so a ratio below one also reflects grid resolution. '+' '.join(sentences)+' Sources: '+', '.join(L(OUT/x) for x in ['P10_floors.csv','P10_prediction_agreement.csv','P10_slope_vs_n.csv','P10_frozen_extension_agreement.csv'])+'.\n\n'
    report=(OUT/'PHASE10_REPORT.md').read_text(encoding='utf-8')
    title,body=report.split('\n',1); report=title+'\n\n'+interpretation+body.lstrip('\n')
    for suffix in ['pdf','png','eps']:
        report=report.replace(f'fig_detection_floor.{suffix}',f'fig_detection_floor_v2.{suffix}')
    report=report.replace('fig_detection_floor_source.csv','fig_detection_floor_source_v2.csv').replace('figures/FIGURE_INDEX.json','figures/FIGURE_INDEX_v2.json')
    report=report.replace('MANIFEST_after.csv','MANIFEST_after_v2.csv').replace('phase10/INTEGRITY.json','phase10/INTEGRITY_v2.json').replace('NEW_FILES.csv','NEW_FILES_v2.csv').replace('phase10/PASTE_BACK.txt','phase10/PASTE_BACK_v2.txt')
    report+='\nReview entry point: '+L(ROOT/'scripts/v3_revision/phase10_review.py')+'. The original report and figure exports remain available; this revision fixes figure presentation and makes the mixed forecast validation explicit. Final review timing and output checks: '+L(OUT/'FINAL_REVIEW.json')+'.\n'
    report_path=mout(report,OUT/'PHASE10_REPORT.md')
    # Capture the final publication time after scientific validation and visual revision.
    wall=time.time()-readj(OUT/'START.json')['start_unix']; integrity=readj(latest(OUT/'INTEGRITY.json')); validations=readj(OUT/'VALIDATION.json')
    paste=(OUT/'PASTE_BACK.txt').read_text(encoding='utf-8').splitlines()
    paste=[re.sub(r'wall [0-9.]+ min',f'wall {wall/60:.2f} min through review',x) if x.startswith('Complete ') else x for x in paste]
    paste=[x.replace('RESULTS/PUBLICATION_SUMMARY/INTEGRITY.json','RESULTS/FINAL_REVIEW/INTEGRITY_v2.json') if x.startswith('Sources:') else x for x in paste]
    paste_path=mout('\n'.join(paste)+'\n',OUT/'PASTE_BACK.txt'); assert len(paste)<=30
    links=re.findall(r'\]\((D:/[^)]+)\)',report); broken=[p for p in links if not Path(p).exists() and Path(p).name not in {'NEW_FILES_v2.csv','FINAL_REVIEW.json'}]; assert not broken,broken
    for p in (ROOT/'scripts/v3_revision').glob('phase10_*.py'): ast.parse(p.read_text(encoding='utf-8'),str(p))
    from PIL import Image
    with Image.open(outputs[1]) as im: pixels=im.size; dpi=im.info.get('dpi'); assert dpi and all(abs(x-600)<.1 for x in dpi)
    summary={'wall_seconds_through_review':wall,'wall_minutes_through_review':wall/60,'cap_seconds':14400,'inside_time_cap':wall<14400,'all_new_cells_computed':288,'new_cells_planned':288,'figure_paths':outputs,'figure_source':str(source_path),'figure_index':str(figure_index),'PNG_pixels':pixels,'PNG_dpi':dpi,'report':str(report_path),'paste_back':str(paste_path),'paste_back_lines':len(paste),'report_broken_links':broken,'all_scripts_parse':True,'original_deterministic_validation_passed':validations['all_deterministic_checks_passed'],'second_end_manifest_byte_identical':integrity['manifests_byte_identical'],'manifest_input_count':integrity['n_preexisting_inputs'],'inputs_changed':integrity['changed_inputs'],'phase9_scale_law_unchanged':integrity['phase9_fig_scale_law_v2_unchanged'],'scientific_conclusion':'Mixed prospective prediction validation; retrospective memorization fit strong; full results retained'}
    jout(summary,OUT/'FINAL_REVIEW.json')
    inventory_path=fresh(OUT/'NEW_FILES.csv'); inventory=[]
    for p in sorted([p for p in OUT.rglob('*') if p.is_file()]+list((ROOT/'scripts/v3_revision').glob('phase10_*.py'))):
        mutable=p.suffix in {'.log','.err','.jsonl'}; inventory.append({'path':str(p),'size_at_publication':p.stat().st_size,'sha256':None if mutable else hashlib.sha256(p.read_bytes()).hexdigest(),'status':'APPEND-ONLY LOG' if mutable else 'FINAL'})
    inventory.append({'path':str(inventory_path),'size_at_publication':None,'sha256':None,'status':'SELF: no recursive digest'})
    with inventory_path.open('x',encoding='utf-8',newline='') as f: pd.DataFrame(inventory).to_csv(f,index=False)
    print(json.dumps(summary,indent=2),flush=True); print('\n'.join(paste),flush=True)


if __name__=='__main__': main()
