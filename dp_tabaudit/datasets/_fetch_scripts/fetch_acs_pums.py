"""Fetch + preprocess ACS PUMS (California 2018) via folktables.

Task: ACSEmployment (binary employed / not).
Source: US Census PUMS via folktables.ACSDataSource — folktables caches the raw
PUMS CSV under data/raw/acs_pums_cache/. Subsamples to 50000 rows with
random_state=42 to stay within Phase 5 compute budget.

Citation: Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021).
Retiring Adult: New Datasets for Fair Machine Learning.
Advances in Neural Information Processing Systems, 34.
License: PUMS is in the US public domain (Census Bureau); folktables is MIT.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dp_tabaudit.datasets._fetch_scripts.base import REPO_ROOT

SOURCE_DOC = "https://www.census.gov/programs-surveys/acs/microdata.html"
FOLKTABLES_REF = "https://github.com/socialfoundations/folktables"

LABEL = "employed"
# All ACSEmployment features. AGEP is numeric (age in years); the rest are
# integer-coded PUMS categoricals.
NUM_COLS = ["AGEP"]
CAT_COLS = [
    "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
    "NATIVITY", "DEAR", "DEYE", "DREM", "SEX", "RAC1P",
]
SENSITIVE_COLS = ["SEX", "RAC1P", "AGEP", "DIS"]

SUBSAMPLE_N = 50000
TRAIN_FRAC = 0.7
SEED = 42


def _load_acs() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Use folktables to fetch CA 2018 PUMS and apply ACSEmployment."""
    from folktables import ACSDataSource, ACSEmployment

    cache_dir = REPO_ROOT / "data" / "raw" / "acs_pums_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src = ACSDataSource(
        survey_year="2018",
        horizon="1-Year",
        survey="person",
        root_dir=str(cache_dir),
    )
    acs_df = src.get_data(states=["CA"], download=True)
    X, y, _ = ACSEmployment.df_to_pandas(acs_df)
    feature_cols = list(X.columns)
    return X.to_numpy(), y.astype(np.int64).to_numpy().ravel(), feature_cols


def _build_ohe(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    n_tr, n_te = len(train_df), len(test_df)
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    label = combined[LABEL].astype(np.int64)
    features = combined.drop(columns=[LABEL])
    # Folktables features arrive as floats; cast cat cols to int before OHE to
    # avoid unique-on-floats blow-up.
    for c in CAT_COLS:
        if c in features.columns:
            features[c] = features[c].astype("Int64").astype(str)
    ohe = pd.get_dummies(features, columns=CAT_COLS, drop_first=False)
    for col in ohe.columns:
        if ohe[col].dtype == bool:
            ohe[col] = ohe[col].astype(np.int64)
    ohe[LABEL] = label
    train_out = ohe.iloc[:n_tr].reset_index(drop=True)
    test_out = ohe.iloc[n_tr : n_tr + n_te].reset_index(drop=True)
    feature_names = [c for c in train_out.columns if c != LABEL]
    return train_out, test_out, feature_names


def main():
    X, y, feature_cols = _load_acs()
    df = pd.DataFrame(X, columns=feature_cols)
    df[LABEL] = y
    print(f"[acs_pums] CA-2018 raw rows: {len(df)}  cols (pre-OHE): {len(feature_cols)}")

    if len(df) > SUBSAMPLE_N:
        df = df.sample(n=SUBSAMPLE_N, random_state=SEED).reset_index(drop=True)
        print(f"[acs_pums] subsampled to {len(df)} rows (seed={SEED})")

    train_raw, test_raw = train_test_split(
        df, test_size=1.0 - TRAIN_FRAC, stratify=df[LABEL], random_state=SEED,
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    train_df, test_df, feature_names = _build_ohe(train_raw, test_raw)
    print(f"[acs_pums] post-OHE columns: {len(feature_names)} (+ {LABEL})")
    print(f"[acs_pums] label balance train: {train_df[LABEL].value_counts().to_dict()}")

    out_dir = REPO_ROOT / "data" / "processed" / "acs_pums"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    meta = {
        "name": "acs_pums",
        "dataset": "acs_pums",
        "domain": "finance_census",
        "task_type": "classification",
        "label_col": LABEL,
        "target_col": LABEL,
        "n_classes": 2,
        "n_features": len(feature_names),
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "sensitive_cols": SENSITIVE_COLS,
        "source_urls": [SOURCE_DOC, FOLKTABLES_REF],
        "citation": (
            "Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: "
            "New Datasets for Fair Machine Learning. NeurIPS 34."
        ),
        "license": "PUMS is public domain (US Census Bureau); folktables MIT.",
        "cond_mode": "per_class",
        "subsample_n": SUBSAMPLE_N,
        "subsample_seed": SEED,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "ohe_feature_names": feature_names,
        "feature_names": feature_names,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[acs_pums] wrote train {train_df.shape} -> {out_dir / 'train.csv'}")
    print(f"[acs_pums] wrote test  {test_df.shape}  -> {out_dir / 'test.csv'}")


if __name__ == "__main__":
    main()
