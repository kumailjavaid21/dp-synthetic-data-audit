"""Base dataset class — loads from data/processed/<disk_subdir>/{train,test}.csv + meta.json.

Subclasses set class attributes (name, domain, task_type, label_col, etc.) and
override `_disk_subdir` if the registry name differs from the on-disk folder.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List, ClassVar
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


class BaseDataset:
    # ---- class attributes set by subclasses ----
    name: ClassVar[str]
    domain: ClassVar[str]
    task_type: ClassVar[str]
    label_col: ClassVar[str]
    cat_cols: ClassVar[List[str]] = []
    num_cols: ClassVar[List[str]] = []
    sensitive_cols: ClassVar[List[str]] = []
    source_urls: ClassVar[List[str]] = []
    citation: ClassVar[str] = ""
    license: ClassVar[str] = ""
    # subdir on disk under data/processed/ — defaults to `name` but can differ
    _disk_subdir: ClassVar[str] = ""

    def __init__(self):
        subdir = self._disk_subdir or self.name
        self._data_dir = REPO_ROOT / "data" / "processed" / subdir
        self._meta_cache: Dict[str, Any] | None = None

    def load_train(self) -> pd.DataFrame:
        return pd.read_csv(self._data_dir / "train.csv")

    def load_test(self) -> pd.DataFrame:
        return pd.read_csv(self._data_dir / "test.csv")

    def meta(self) -> Dict[str, Any]:
        if self._meta_cache is None:
            with open(self._data_dir / "meta.json", encoding="utf-8") as f:
                self._meta_cache = json.load(f)
        return self._meta_cache
