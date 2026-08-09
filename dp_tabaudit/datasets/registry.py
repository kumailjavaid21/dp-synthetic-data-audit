"""Dataset registry.

Each registered dataset is a class implementing DatasetSpec. Looking up a name
returns an *instance* — datasets are stateless apart from cached metadata, so
constructing on every call is fine.
"""
from __future__ import annotations
from typing import Protocol, Literal, List, Dict, Any, Type, runtime_checkable
import pandas as pd


@runtime_checkable
class DatasetSpec(Protocol):
    name: str
    domain: Literal["education", "health", "finance_census"]
    task_type: Literal["classification", "regression"]
    label_col: str
    cat_cols: List[str]
    num_cols: List[str]
    sensitive_cols: List[str]
    source_urls: List[str]
    citation: str
    license: str

    def load_train(self) -> pd.DataFrame: ...
    def load_test(self) -> pd.DataFrame: ...
    def meta(self) -> Dict[str, Any]: ...


_DATASET_REGISTRY: Dict[str, Type] = {}


def register_dataset(name: str):
    def decorator(cls):
        existing = _DATASET_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            same_qual = (
                getattr(existing, "__qualname__", None) == getattr(cls, "__qualname__", None)
            )
            if not same_qual:
                raise ValueError(
                    f"Dataset {name!r} already registered to a different class"
                )
        _DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def get_dataset(name: str) -> DatasetSpec:
    if name not in _DATASET_REGISTRY:
        raise KeyError(
            f"Dataset {name!r} not registered. Available: {sorted(_DATASET_REGISTRY)}"
        )
    return _DATASET_REGISTRY[name]()


def list_datasets() -> List[str]:
    return sorted(_DATASET_REGISTRY)
