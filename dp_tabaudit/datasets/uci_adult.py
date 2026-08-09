"""UCI Adult (Census Income) wrapper.

On-disk: data/processed/uci_adult/{train,test}.csv + meta.json (post-OHE).
Sensitive cols are listed in their pre-OHE form (sex, race, marital-status,
native-country); attacks that resolve OHE prefix groups will pick up the full
expansion at run time.
"""
from __future__ import annotations
from typing import ClassVar, List

from dp_tabaudit.datasets.base import BaseDataset
from dp_tabaudit.datasets.registry import register_dataset


@register_dataset("uci_adult")
class UCIAdult(BaseDataset):
    name: ClassVar[str] = "uci_adult"
    domain: ClassVar[str] = "finance_census"
    task_type: ClassVar[str] = "classification"
    label_col: ClassVar[str] = "income_high"
    sensitive_cols: ClassVar[List[str]] = ["sex", "race", "marital-status", "native-country"]
    source_urls: ClassVar[List[str]] = [
        "https://archive.ics.uci.edu/static/public/2/adult.zip",
    ]
    citation: ClassVar[str] = (
        "Dua, D. and Graff, C. (2019). UCI Machine Learning Repository. Adult dataset."
    )
    license: ClassVar[str] = "CC BY 4.0"
    _disk_subdir: ClassVar[str] = "uci_adult"
