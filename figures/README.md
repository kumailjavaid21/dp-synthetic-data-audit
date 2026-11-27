# Manuscript figure source

`make_figures.py` and the five files in `data/` were copied byte-for-byte from
`DP-TabAudit_BDMA/figure_source/` in the supplied Overleaf archive. No manuscript
source or PDF was extracted. The five source CSVs are also byte-identical to
their original Phase 9/10 figure sources in `results/`.

```sh
python figures/make_figures.py figures/data figures/out
```

The supplied script completes successfully and writes **10 figure stems**,
each as PDF, EPS and TIFF. The request's expected count of 11 does not match the
archive's 10 save calls; an eleventh figure is not invented. The generated
`out/` directory is ignored and is not committed. The script preserves its
original hard-coded legacy plot values and its existing rendering style.

Generated stems: `fig_pitfall`, `fig_calibration`,
`fig_spike_complementarity`, `fig_scale_runtime`, `fig_multisplit`,
`fig_bounded_null`, `fig_eps_slope`, `fig_mia_detection`,
`fig_detection_floor`, `figS1_floor_prediction`.

| Source CSV | Original result source |
| --- | --- |
| `data/fpr.csv` | `results/phase9/figures/fig_multisplit_fpr_source.csv` |
| `data/runtime_figure.csv` | `results/phase9/figures/fig_runtime_source.csv` |
| `data/scale.csv` | `results/phase9/figures/fig_scale_law_source_v2.csv` |
| `data/shift.csv` | `results/phase9/figures/fig_pvalue_shift_source.csv` |
| `data/floor.csv` | `results/phase10/figures/fig_detection_floor_source_v2.csv` |
