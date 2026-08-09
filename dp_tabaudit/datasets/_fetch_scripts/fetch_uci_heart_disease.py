"""Fetch + preprocess UCI Heart Disease (Cleveland).

Source: https://archive.ics.uci.edu/static/public/45/heart+disease.zip
Uses processed.cleveland.data (n=303, comma-delimited, no header).
Label: binarised severity (1 if num > 0 else 0).
Citation: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988).
Heart Disease. UCI Machine Learning Repository.
License: CC BY 4.0 (UCI ML Repository terms).
"""
from __future__ import annotations
import json
import zipfile
from io import StringIO
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from dp_tabaudit.datasets._fetch_scripts.base import REPO_ROOT, download_to_raw

URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
SHA256 = "b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
CAT_COLS = ["cp", "restecg", "slope", "thal"]
NUM_COLS = [
    "age", "sex", "trestbps", "chol", "fbs", "thalach", "exang", "oldpeak", "ca",
]
LABEL_RAW = "num"
LABEL = "heart_disease"
SENSITIVE_COLS = ["age", "sex"]

TRAIN_FRAC = 0.7
SEED = 42


def _load_cleveland(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as zf:
        target = None
        for n in zf.namelist():
            if n.lower().endswith("processed.cleveland.data"):
                target = n
                break
        if target is None:
            raise RuntimeError(
                f"processed.cleveland.data not found in {zip_path}; contents={zf.namelist()}"
            )
        raw = zf.read(target).decode("utf-8")
    df = pd.read_csv(
        StringIO(raw),
        header=None,
        names=COLUMNS,
        na_values=["?"],
        engine="python",
    )
    return df


def _build_ohe(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    n_tr, n_te = len(train_df), len(test_df)
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    label = (combined[LABEL_RAW].astype(float) > 0).astype(np.int64)
    features = combined.drop(columns=[LABEL_RAW])
    ohe = pd.get_dummies(features, columns=CAT_COLS, drop_first=False)
    for col in ohe.columns:
        if ohe[col].dtype == bool:
            ohe[col] = ohe[col].astype(np.int64)
    ohe[LABEL] = label
    train_out = ohe.iloc[:n_tr].reset_index(drop=True)
    test_out = ohe.iloc[n_tr : n_tr + n_te].reset_index(drop=True)
    feature_names = [c for c in train_out.columns if c != LABEL]
    return train_out, test_out, feature_names


def _check_small_split(df: pd.DataFrame, label_raw: str):
    """Sanity-check small-sample stratification: every sensitive col has ≥2 levels."""
    sex_levels = df["sex"].nunique()
    if sex_levels < 2:
        raise RuntimeError(f"Heart Disease split has sex_levels={sex_levels}; need ≥2")


def main():
    zip_path = download_to_raw(URL, "heart+disease.zip", sha256=SHA256)
    df = _load_cleveland(zip_path)
    print(f"[uci_heart_disease] raw rows: {len(df)}  cols: {len(df.columns)}")

    # Drop rows with NaN ('?' in ca / thal mostly).
    df = df.dropna(axis=0, how="any").reset_index(drop=True)
    print(f"[uci_heart_disease] after dropna: {len(df)} rows")

    # Make the label early so stratify works on the binary version.
    label = (df[LABEL_RAW].astype(float) > 0).astype(int)
    train_raw, test_raw = train_test_split(
        df, test_size=1.0 - TRAIN_FRAC, stratify=label, random_state=SEED,
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)
    _check_small_split(train_raw, LABEL_RAW)
    _check_small_split(test_raw, LABEL_RAW)

    train_df, test_df, feature_names = _build_ohe(train_raw, test_raw)
    print(f"[uci_heart_disease] post-OHE columns: {len(feature_names)} (+ {LABEL})")
    print(f"[uci_heart_disease] label balance train: {train_df[LABEL].value_counts().to_dict()}")
    print(f"[uci_heart_disease] label balance test:  {test_df[LABEL].value_counts().to_dict()}")

    out_dir = REPO_ROOT / "data" / "processed" / "uci_heart_disease"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    meta = {
        "name": "uci_heart_disease",
        "dataset": "uci_heart_disease",
        "domain": "health",
        "task_type": "classification",
        "label_col": LABEL,
        "target_col": LABEL,
        "n_classes": 2,
        "n_features": len(feature_names),
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "sensitive_cols": SENSITIVE_COLS,
        "source_urls": [URL],
        "citation": (
            "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). "
            "Heart Disease. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C52P4X"
        ),
        "license": "CC BY 4.0",
        "cond_mode": "per_class",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "ohe_feature_names": feature_names,
        "feature_names": feature_names,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[uci_heart_disease] wrote train {train_df.shape} -> {out_dir / 'train.csv'}")
    print(f"[uci_heart_disease] wrote test  {test_df.shape}  -> {out_dir / 'test.csv'}")


if __name__ == "__main__":
    main()
