"""ACS PUMS (California 2018, ACSEmployment task) wrapper.

50000-row subsample of the CA 2018 PUMS, processed via folktables.
Sensitive columns are direct PUMS variable names (SEX, RAC1P, AGEP, DIS); each
of these is OHE'd in the on-disk train.csv except AGEP which stays numeric.
The attack-side prefix resolver still handles them.
"""
from __future__ import annotations
from typing import ClassVar, List

from dp_tabaudit.datasets.base import BaseDataset
from dp_tabaudit.datasets.registry import register_dataset


@register_dataset("acs_pums")
class ACSPUMS(BaseDataset):
    name: ClassVar[str] = "acs_pums"
    domain: ClassVar[str] = "finance_census"
    task_type: ClassVar[str] = "classification"
    label_col: ClassVar[str] = "employed"
    sensitive_cols: ClassVar[List[str]] = ["SEX", "RAC1P", "AGEP", "DIS"]
    source_urls: ClassVar[List[str]] = [
        "https://www.census.gov/programs-surveys/acs/microdata.html",
        "https://github.com/socialfoundations/folktables",
    ]
    citation: ClassVar[str] = (
        "Ding, F., Hardt, M., Miller, J., & Schmidt, L. (2021). Retiring Adult: "
        "New Datasets for Fair Machine Learning. NeurIPS 34."
    )
    license: ClassVar[str] = "PUMS public domain (US Census); folktables MIT."
    _disk_subdir: ClassVar[str] = "acs_pums"
