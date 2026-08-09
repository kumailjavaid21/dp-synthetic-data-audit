"""Attack registry — uniform interface across KNN-MIA, Centroid-MIA, NN-sep,
Learning-MIA, and Attribute-Inference attacks.
"""
from __future__ import annotations
from typing import Protocol, Dict, Any, List, Type, Optional, TypedDict, runtime_checkable
import pandas as pd


class AttackResult(TypedDict, total=False):
    advantage: Optional[float]
    auc: Optional[float]
    worst_case_auc: Optional[float]  # max(auc, 1 - auc)
    extra: Dict[str, Any]            # attack-specific (top_features, n_members, skipped=...)


@runtime_checkable
class Attack(Protocol):
    name: str

    def run(
        self,
        *,
        synth_df: pd.DataFrame,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        meta: Dict[str, Any],
        seed: int,
    ) -> AttackResult: ...


_ATTACK_REGISTRY: Dict[str, Type] = {}


def register_attack(name: str):
    def decorator(cls):
        existing = _ATTACK_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            same_qual = (
                getattr(existing, "__qualname__", None) == getattr(cls, "__qualname__", None)
            )
            if not same_qual:
                raise ValueError(
                    f"Attack {name!r} already registered to a different class"
                )
        _ATTACK_REGISTRY[name] = cls
        return cls
    return decorator


def get_attack(name: str) -> Type:
    if name not in _ATTACK_REGISTRY:
        raise KeyError(
            f"Attack {name!r} not registered. Available: {sorted(_ATTACK_REGISTRY)}"
        )
    return _ATTACK_REGISTRY[name]


def list_attacks() -> List[str]:
    return sorted(_ATTACK_REGISTRY)
