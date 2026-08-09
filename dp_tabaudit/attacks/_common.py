"""Common helpers shared by attack wrappers."""
from __future__ import annotations
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

LEAKY_COL_HINTS = {"final_result", "g3", "math score", "reading score", "writing score"}


def drop_leaky_cols(df: pd.DataFrame, ref_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Drop columns that may leak the label (target/label/y plus dataset-specific raw labels).

    If `ref_df` is supplied, also restrict to its columns (so train/test/synth share schema).
    """
    keep = []
    for c in df.columns:
        lc = str(c).lower()
        if lc in {"target", "target_bin", "label", "y", "outcome"}:
            continue
        if lc in LEAKY_COL_HINTS:
            continue
        keep.append(c)
    out = df[keep].copy()
    if ref_df is not None:
        common = [c for c in out.columns if c in ref_df.columns]
        out = out[common]
    return out


def prepare_features(
    real_train: pd.DataFrame,
    real_test: pd.DataFrame,
    synth: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint OHE + standardize. Fits scaler on train only. Returns float32 arrays."""
    rt = drop_leaky_cols(real_train)
    rtest = drop_leaky_cols(real_test, ref_df=rt)
    syn = drop_leaky_cols(synth, ref_df=rt)
    common = sorted(set(rt.columns) & set(rtest.columns) & set(syn.columns))
    if not common:
        empty = np.empty((0, 0), dtype=np.float32)
        return empty, empty, empty
    rt = rt[common]
    rtest = rtest[common]
    syn = syn[common]

    combined = pd.concat([rt, rtest, syn], axis=0, ignore_index=True)
    combined = pd.get_dummies(combined, drop_first=False)
    n_train = len(rt)
    n_test = len(rtest)
    enc_train = combined.iloc[:n_train].to_numpy(dtype=np.float32)
    enc_test = combined.iloc[n_train : n_train + n_test].to_numpy(dtype=np.float32)
    enc_synth = combined.iloc[n_train + n_test :].to_numpy(dtype=np.float32)

    scaler = StandardScaler()
    scaler.fit(enc_train)
    enc_train = scaler.transform(enc_train).astype(np.float32)
    enc_test = scaler.transform(enc_test).astype(np.float32)
    enc_synth = scaler.transform(enc_synth).astype(np.float32)
    return enc_train, enc_test, enc_synth


def count_nonfinite(synth_df: pd.DataFrame) -> int:
    """Number of non-finite (NaN/Inf) values across numeric columns of synth.

    Distance/density attacks (KNN-MIA, Centroid-MIA, Learning-MIA) and the
    GBM-based Attribute-Inference attack overflow or raise on non-finite
    synthetic data (e.g. DP-CTGAN at very low epsilon). Callers use this to
    short-circuit with a recorded skip instead of a hard error.
    """
    num = synth_df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        return 0
    return int((~np.isfinite(num.to_numpy())).sum())


def split_xy(df: pd.DataFrame, label_col: str) -> Tuple[pd.DataFrame, np.ndarray]:
    if label_col not in df.columns:
        # synth may not have the label, return zero array
        return df.copy(), np.zeros(len(df), dtype=np.int64)
    y = df[label_col].astype(np.int64).to_numpy()
    X = df.drop(columns=[label_col])
    return X, y
