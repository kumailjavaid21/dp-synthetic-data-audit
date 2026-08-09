"""UCI Bank Marketing wrapper.

On-disk: data/processed/uci_bank_marketing/{train,test}.csv + meta.json (post-OHE).
"""
from __future__ import annotations
from typing import ClassVar, List

from dp_tabaudit.datasets.base import BaseDataset
from dp_tabaudit.datasets.registry import register_dataset


@register_dataset("uci_bank_marketing")
class UCIBankMarketing(BaseDataset):
    name: ClassVar[str] = "uci_bank_marketing"
    domain: ClassVar[str] = "finance_census"
    task_type: ClassVar[str] = "classification"
    label_col: ClassVar[str] = "subscribed"
    sensitive_cols: ClassVar[List[str]] = ["age", "marital", "education"]
    source_urls: ClassVar[List[str]] = [
        "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
    ]
    citation: ClassVar[str] = (
        "Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict "
        "the success of bank telemarketing. Decision Support Systems, 62, 22-31."
    )
    license: ClassVar[str] = "CC BY 4.0"
    _disk_subdir: ClassVar[str] = "uci_bank_marketing"
