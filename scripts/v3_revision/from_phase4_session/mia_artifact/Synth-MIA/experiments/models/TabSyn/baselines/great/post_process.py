# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/experiments/models/TabSyn/baselines/great/post_process.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import pandas as pd

import json

def add_space_before_string(s):
    for _ in range(len(s)):
        s = s.strip(' ')

    return ' ' + s

def post_process_adult(syn_path):
    dataname = 'adult'

    syn_path = f'synthetic/{dataname}/great_{i}.csv'

    data_dir = f'data/{dataname}'
    info_path = f'{data_dir}/info.json'

    with open(info_path, 'r') as f:
        info = json.load(f)

    cat_col_idx = info['cat_col_idx']

    syn_data = pd.read_csv(syn_path)
    columns = syn_data.columns

    for i, name in enumerate(columns):
        if i in cat_col_idx:
            syn_data[name] = syn_data[name].apply(add_space_before_string)
    
    syn_data.to_csv(syn_path, index=False)


