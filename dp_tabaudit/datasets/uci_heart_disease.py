"""UCI Heart Disease (Cleveland) wrapper.

Small-sample anchor: n_train≈207, n_test≈90 (after dropping rows with '?' in
ca/thal). Watch attribute_inference behaviour on this dataset — there's a real
risk of degenerate splits in the synth-attacker fit.
"""
from __future__ import annotations
from typing import ClassVar, List

from dp_tabaudit.datasets.base import BaseDataset
from dp_tabaudit.datasets.registry import register_dataset


@register_dataset("uci_heart_disease")
class UCIHeartDisease(BaseDataset):
    name: ClassVar[str] = "uci_heart_disease"
    domain: ClassVar[str] = "health"
    task_type: ClassVar[str] = "classification"
    label_col: ClassVar[str] = "heart_disease"
    sensitive_cols: ClassVar[List[str]] = ["age", "sex"]
    source_urls: ClassVar[List[str]] = [
        "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
    ]
    citation: ClassVar[str] = (
        "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). "
        "Heart Disease. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X"
    )
    license: ClassVar[str] = "CC BY 4.0"
    _disk_subdir: ClassVar[str] = "uci_heart_disease"
