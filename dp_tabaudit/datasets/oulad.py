"""OULAD (Open University Learning Analytics) dataset wrapper.

On-disk: data/processed/B/{train,test}.csv + meta.json (pre-OHE'd to 48 cols).
Sensitive columns are stored as OHE groups: "disability_*", "imd_band_*".
"""
from __future__ import annotations
from typing import List, ClassVar

from dp_tabaudit.datasets.base import BaseDataset
from dp_tabaudit.datasets.registry import register_dataset


@register_dataset("oulad")
class OULAD(BaseDataset):
    name: ClassVar[str] = "oulad"
    domain: ClassVar[str] = "education"
    task_type: ClassVar[str] = "classification"
    label_col: ClassVar[str] = "target"
    # OHE prefix groups — actual columns include disability_N, disability_Y, imd_band_0-10%, ...
    sensitive_cols: ClassVar[List[str]] = ["disability", "imd_band"]
    source_urls: ClassVar[List[str]] = [
        "https://analyse.kmi.open.ac.uk/open_dataset",
    ]
    citation: ClassVar[str] = (
        "Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning "
        "Analytics dataset. Scientific Data, 4(1), 170171."
    )
    license: ClassVar[str] = "CC BY 4.0"
    _disk_subdir: ClassVar[str] = "B"
