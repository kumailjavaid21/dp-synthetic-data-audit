"""Attack registry — built-in attack modules register themselves on import."""
from dp_tabaudit.attacks.registry import (
    Attack, AttackResult, register_attack, get_attack, list_attacks,
)
from dp_tabaudit.attacks import knn_mia as _knn_mia  # noqa: F401
from dp_tabaudit.attacks import centroid_mia as _centroid_mia  # noqa: F401
from dp_tabaudit.attacks import nn_sep as _nn_sep  # noqa: F401
from dp_tabaudit.attacks import learning_mia as _learning_mia  # noqa: F401
from dp_tabaudit.attacks import attribute_inference as _attribute_inference  # noqa: F401

__all__ = ["Attack", "AttackResult", "register_attack", "get_attack", "list_attacks"]
