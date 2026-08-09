"""Generator registry."""
from __future__ import annotations
from typing import Protocol, Dict, Any, List, Type, runtime_checkable
import pandas as pd


@runtime_checkable
class Generator(Protocol):
    name: str
    method_family: str  # "diffusion", "gan", "vae", "bayes", "copula"

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "Generator": ...

    def sample(self, n: int) -> pd.DataFrame: ...

    def privacy_spent(self) -> Dict[str, float]: ...


_GENERATOR_REGISTRY: Dict[str, Type] = {}


def register_generator(name: str):
    def decorator(cls):
        existing = _GENERATOR_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            # Tolerate `python -m foo.bar` runpy double-import, which creates two
            # distinct class objects with the same qualified name.
            same_qual = (
                getattr(existing, "__qualname__", None) == getattr(cls, "__qualname__", None)
            )
            if not same_qual:
                raise ValueError(
                    f"Generator {name!r} already registered to a different class"
                )
        _GENERATOR_REGISTRY[name] = cls
        return cls
    return decorator


def get_generator(name: str) -> Type:
    """Return the generator *class* (caller instantiates with kwargs)."""
    if name not in _GENERATOR_REGISTRY:
        raise KeyError(
            f"Generator {name!r} not registered. Available: {sorted(_GENERATOR_REGISTRY)}"
        )
    return _GENERATOR_REGISTRY[name]


def list_generators() -> List[str]:
    return sorted(_GENERATOR_REGISTRY)
