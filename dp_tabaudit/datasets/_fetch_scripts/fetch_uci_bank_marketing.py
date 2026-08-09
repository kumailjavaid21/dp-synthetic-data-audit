"""Fetch + preprocess UCI Bank Marketing.

Source: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
Uses bank-additional/bank-additional-full.csv (n=41188, ; delimited).
Citation: Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to
predict the success of bank telemarketing. Decision Support Systems, 62, 22-31.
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

URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"

LABEL_RAW = "y"
LABEL = "subscribed"
CAT_COLS = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
NUM_COLS = [
    "age", "duration", "campaign", "pdays", "previous",
    "emp.var.rate", "cons.price.idx", "cons.conf.idx",
    "euribor3m", "nr.employed",
]
SENSITIVE_COLS = ["age", "marital", "education"]

TRAIN_FRAC = 0.7
SEED = 42


def _find_inner_zip(zf: zipfile.ZipFile) -> str | None:
    for n in zf.namelist():
        if n.lower().endswith(".zip") and "bank-additional" in n.lower():
            return n
    return None


def _load_full_csv(outer_zip: Path) -> pd.DataFrame:
    """The outer zip contains bank-additional.zip → bank-additional-full.csv."""
    with zipfile.ZipFile(outer_zip) as zf:
        # Direct hit (some mirrors flatten the structure).
        for n in zf.namelist():
            if n.lower().endswith("bank-additional-full.csv"):
                raw = zf.read(n).decode("utf-8")
                return pd.read_csv(StringIO(raw), sep=";")
        inner_name = _find_inner_zip(zf)
        if inner_name is None:
            raise RuntimeError(
                f"Could not locate bank-additional-full.csv; outer zip contains {zf.namelist()}"
            )
        inner_bytes = zf.read(inner_name)
    return _read_inner(inner_bytes)


def _read_inner(inner_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    with zipfile.ZipFile(BytesIO(inner_bytes)) as zf2:
        target = None
        for n in zf2.namelist():
            if n.lower().endswith("bank-additional-full.csv"):
                target = n
                break
        if target is None:
            raise RuntimeError(
                f"bank-additional-full.csv missing in inner zip; saw: {zf2.namelist()}"
            )
        raw = zf2.read(target).decode("utf-8")
    return pd.read_csv(StringIO(raw), sep=";")


def _build_ohe(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    n_tr, n_te = len(train_df), len(test_df)
    combined = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    label = (combined[LABEL_RAW] == "yes").astype(np.int64)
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


def main():
    outer_path = download_to_raw(URL, "bank+marketing.zip", sha256=SHA256)
    df = _load_full_csv(outer_path)
    print(f"[uci_bank_marketing] raw rows: {len(df)}  cols: {len(df.columns)}")
    if LABEL_RAW not in df.columns:
        raise RuntimeError(f"label column 'y' not found; cols={list(df.columns)}")

    train_raw, test_raw = train_test_split(
        df, test_size=1.0 - TRAIN_FRAC, stratify=df[LABEL_RAW], random_state=SEED,
    )
    train_raw = train_raw.reset_index(drop=True)
    test_raw = test_raw.reset_index(drop=True)

    train_df, test_df, feature_names = _build_ohe(train_raw, test_raw)
    print(f"[uci_bank_marketing] post-OHE columns: {len(feature_names)} (+ {LABEL})")

    out_dir = REPO_ROOT / "data" / "processed" / "uci_bank_marketing"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)

    meta = {
        "name": "uci_bank_marketing",
        "dataset": "uci_bank_marketing",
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
        "citation": (
            "Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to "
            "predict the success of bank telemarketing. Decision Support Systems, 62, 22-31."
        ),
        "license": "CC BY 4.0",
        "cond_mode": "per_class",
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "ohe_feature_names": feature_names,
        "feature_names": feature_names,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[uci_bank_marketing] wrote train {train_df.shape} -> {out_dir / 'train.csv'}")
    print(f"[uci_bank_marketing] wrote test  {test_df.shape}  -> {out_dir / 'test.csv'}")


if __name__ == "__main__":
    main()
