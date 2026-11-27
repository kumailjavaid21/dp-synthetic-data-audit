# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/experiments/models/TabSyn/eval_impute.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import f1_score, roc_auc_score
import argparse


parser = argparse.ArgumentParser(description='Missing Value Imputation')

parser.add_argument('--dataname', type=str, default='adult', help='Name of dataset.')
parser.add_argument('--col', type=int, default=0, help='Numerical Column to Impute')

args = parser.parse_args()

dataname = args.dataname
col = args.col

dataname = args.dataname

data_dir = f'data/{dataname}'

real_path = f'{data_dir}/test.csv'


encoder = OneHotEncoder()

real_data = pd.read_csv(real_path)
target_col = real_data.columns[-1]
real_target = real_data[target_col].to_numpy().reshape(-1,1)
real_y = encoder.fit_transform(real_target).toarray()


syn_y = []
for i in range(50):
    syn_path = f'impute/{i}.csv'
    syn_data = pd.read_csv(syn_path)
    target = syn_data[target_col].to_numpy().reshape(-1, 1)
    syn_y.append(encoder.transform(target).toarray())

syn_y = np.stack(syn_y).mean(0)


micro_f1 = f1_score(real_y.argmax(axis=1), syn_y.argmax(axis=1), average='micro')
auc = roc_auc_score(real_y, syn_y, average='micro')

print("Micro-F1:", micro_f1)
print("AUC:", auc)
