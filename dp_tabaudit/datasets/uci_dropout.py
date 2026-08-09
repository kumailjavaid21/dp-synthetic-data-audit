"""UCI Dropout (Predict Students' Dropout and Academic Success) wrapper.

On-disk: data/processed/D/{train,test}.csv + meta.json. 36 features (mix of
numeric and categorical, NOT one-hot encoded). Sensitive cols are direct
column names.
"""
from __future__ import annotations
from typing import List, ClassVar

from dp_tabaudit.datasets.base import BaseDataset
from dp_tabaudit.datasets.registry import register_dataset


@register_dataset("uci_dropout")
class UCIDropout(BaseDataset):
    name: ClassVar[str] = "uci_dropout"
    domain: ClassVar[str] = "education"
    task_type: ClassVar[str] = "classification"
    label_col: ClassVar[str] = "target_bin"
    sensitive_cols: ClassVar[List[str]] = ["Gender", "Nacionality"]
    source_urls: ClassVar[List[str]] = [
        "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00697/predict+students+dropout+and+academic+success.zip",
    ]
    citation: ClassVar[str] = (
        "Realinho, V., Machado, J., Baptista, L., & Martins, M. V. (2022). "
        "Predicting student dropout and academic success. Data, 7(11), 146."
    )
    license: ClassVar[str] = "CC BY 4.0"
    _disk_subdir: ClassVar[str] = "D"
