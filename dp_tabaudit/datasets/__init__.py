"""Dataset registry — built-in dataset modules register themselves on import."""
from dp_tabaudit.datasets.registry import (
    DatasetSpec, register_dataset, get_dataset, list_datasets,
)
from dp_tabaudit.datasets import oulad as _oulad  # noqa: F401
from dp_tabaudit.datasets import uci_dropout as _uci_dropout  # noqa: F401
from dp_tabaudit.datasets import uci_adult as _uci_adult  # noqa: F401
from dp_tabaudit.datasets import uci_bank_marketing as _uci_bank_marketing  # noqa: F401
from dp_tabaudit.datasets import uci_heart_disease as _uci_heart_disease  # noqa: F401
from dp_tabaudit.datasets import acs_pums as _acs_pums  # noqa: F401

__all__ = ["DatasetSpec", "register_dataset", "get_dataset", "list_datasets"]
