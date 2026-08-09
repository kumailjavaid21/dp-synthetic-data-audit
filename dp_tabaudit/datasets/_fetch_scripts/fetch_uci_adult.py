"""Fetch + preprocess UCI Adult (Census Income).

Source: https://archive.ics.uci.edu/static/public/2/adult.zip
Citation: Dua, D. and Graff, C. (2019). UCI Machine Learning Repository.
License: CC BY 4.0 (UCI ML Repository terms).

Pipeline:
  1. Download adult.zip → data/raw/adult.zip (verify SHA256 if pinned).
  2. Extract adult.data (32561 train) + adult.test (16281 test).
  3. Strip whitespace, handle '?' → NaN, drop NaN rows.
  4. Binary label income_high = (income == '>50K').astype(int).
  5. One-hot encode 8 categoricals (drop_first=False).
  6. Write data/processed/uci_adult/{train,test}.csv + meta.json.

Output is a CSV per split — the OHE columns + numeric columns + income_high.

Usage:
    python -m dp_tabaudit.datasets._fetch_scripts.fetch_uci_adult
"""
from __future__ import annotations
import json
import zipfile
from io import StringIO
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from dp_tabaudit.datasets._fetch_scripts.base import REPO_ROOT, download_to_raw

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
SHA256 = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]
CAT_COLS = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]
NUM_COLS = [
    "age", "fnlwgt", "education-num",
    "capital-gain", "capital-loss", "hours-per-week",
]
LABEL_RAW = "income"
LABEL = "income_high"

# Sensitive cols are listed in their *pre-OHE* form. The dataset class resolves
# these to OHE prefix groups at attack time.
SENSITIVE_COLS = ["sex", "race", "marital-status", "native-country"]


def _read_split(zf: zipfile.ZipFile, name: str, *, skiprows: int) -> pd.DataFrame:
    raw = zf.read(name).decode("utf-8")
    # adult.test has a leading comment line "|1x3 Cross validator" — skip it.
    df = pd.read_csv(
        StringIO(raw),
        header=None,
        names=COLUMNS,
        sep=",",
        skiprows=skiprows,
        skipinitialspace=True,
        engine="python",
        na_values=["?"],
    )
    # The test set encodes labels as '>50K.' with a trailing period.
    df[LABEL_RAW] = df[LABEL_RAW].astype(str).str.replace(".", "", regex=False).str.strip()
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    return df


def _build_ohe(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    n_tr, n_te = len(train_df), len(test_df)
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    label = (combined[LABEL_RAW] == ">50K").astype(np.int64)
    features = combined.drop(columns=[LABEL_RAW])
    ohe = pd.get_dummies(features, columns=CAT_COLS, drop_first=False)
    # Cast bool OHE flags to int (synth model expects numeric).
    for col in ohe.columns:
        if ohe[col].dtype == bool:
            ohe[col] = ohe[col].astype(np.int64)
    ohe[LABEL] = label
    train_out = ohe.iloc[:n_tr].reset_index(drop=True)
    test_out = ohe.iloc[n_tr : n_tr + n_te].reset_index(drop=True)
    feature_names = [c for c in train_out.columns if c != LABEL]
    return train_out, test_out, feature_names


def main():
    zip_path = download_to_raw(URL, "adult.zip", sha256=SHA256)
    with zipfile.ZipFile(zip_path) as zf:
        train_raw = _read_split(zf, "adult.data", skiprows=0)
        test_raw = _read_split(zf, "adult.test", skiprows=1)
    print(f"[uci_adult] raw rows: train={len(train_raw)} test={len(test_raw)}")
    train_df, test_df, feature_names = _build_ohe(train_raw, test_raw)
    print(f"[uci_adult] post-OHE columns: {len(feature_names)} (+ {LABEL})")

    out_dir = REPO_ROOT / "data" / "processed" / "uci_adult"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    meta = {
        "name": "uci_adult",
        "dataset": "uci_adult",
        "domain": "finance_census",
        "task_type": "classification",
        "label_col": LABEL,
        "target_col": LABEL,
        "n_classes": 2,
        "n_features": len(feature_names),
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "sensitive_cols": SENSITIVE_COLS,
        "source_urls": [URL],
        "citation": "Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Adult dataset.",
        "license": "CC BY 4.0",
        "cond_mode": "per_class",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "ohe_feature_names": feature_names,
        "feature_names": feature_names,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[uci_adult] wrote {out_dir / 'train.csv'} ({train_df.shape})")
    print(f"[uci_adult] wrote {out_dir / 'test.csv'}  ({test_df.shape})")
    print(f"[uci_adult] wrote {out_dir / 'meta.json'}")


if __name__ == "__main__":
    main()
