# Phase 5 grid runner

## Two-venv setup (opacus version conflict)

`dp_diffusion` needs **opacus >= 1.4**; `dp_ctgan` / `pate_gan` (via
smartnoise-synth 1.0.8) need **opacus 0.14**. They cannot share an interpreter,
so the grid driver dispatches each cell to the correct venv.

### Create + populate (Windows, Python 3.11)

```bat
python -m venv venv_opacus_new
python -m venv venv_opacus_old

REM --- venv_opacus_new (dp_diffusion, dp_privbayes) ---
venv_opacus_new\Scripts\python.exe -m pip install --upgrade pip
venv_opacus_new\Scripts\python.exe -m pip install "opacus>=1.4.0" pandas "numpy<2.0" scikit-learn matplotlib scipy DataSynthesizer
venv_opacus_new\Scripts\python.exe -m pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121

REM --- venv_opacus_old (dp_ctgan, pate_gan) ---
venv_opacus_old\Scripts\python.exe -m pip install --upgrade pip
venv_opacus_old\Scripts\python.exe -m pip install "opacus==0.14.0" pandas "numpy<2.0" scikit-learn matplotlib scipy "smartnoise-synth==1.0.8" DataSynthesizer
venv_opacus_old\Scripts\python.exe -m pip install "torch==2.5.1+cu121" --index-url https://download.pytorch.org/whl/cu121
```

### Activation (manual use)

```bat
venv_opacus_new\Scripts\activate     REM dp_diffusion / dp_privbayes
venv_opacus_old\Scripts\activate     REM dp_ctgan / pate_gan
```

Bash (this environment): call the interpreter directly, no activation needed:

```bash
./venv_opacus_new/Scripts/python.exe ...
./venv_opacus_old/Scripts/python.exe ...
```

The driver (`run_grid.py`) resolves the venv per generator from
`grid_spec.GENERATOR_TO_VENV` and never relies on shell activation.

## Running

```bash
# one cell (env auto-selected by run_grid; run_cell itself is env-agnostic)
python dp_tabaudit/runners/run_cell.py --dataset oulad --generator dp_diffusion --epsilon 3.0 --seed 11

# full grid (resumable, idempotent)
python dp_tabaudit/runners/run_grid.py                  # all PENDING + FAILED
python dp_tabaudit/runners/run_grid.py --limit 5        # first 5 actionable cells
python dp_tabaudit/runners/run_grid.py --start-from 100 # skip first 100 cells
```

State lives in `outputs_v2/grid_state.csv`; per-cell logs in
`outputs_v2/cell_logs/<cell_id>.log`. Re-running only re-executes PENDING and
FAILED cells (DONE and SKIP are left untouched).
