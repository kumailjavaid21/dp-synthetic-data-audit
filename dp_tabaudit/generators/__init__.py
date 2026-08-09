"""Generator registry — built-in generator modules register themselves on import.

Each module is imported defensively: if its underlying library is missing
(e.g. opacus 1.x for dp_diffusion vs opacus 0.x for smartnoise generators),
the failure is logged but the package still loads so the other generators
remain usable. Use `list_generators()` to see what's actually registered.
"""
from __future__ import annotations
import warnings as _w

from dp_tabaudit.generators.registry import (
    Generator, register_generator, get_generator, list_generators,
)

_FAILED_IMPORTS: dict[str, str] = {}


def _try_import(modname: str) -> None:
    try:
        __import__(f"dp_tabaudit.generators.{modname}")
    except Exception as exc:  # ImportError, TypeError (from API mismatch), etc.
        _FAILED_IMPORTS[modname] = f"{type(exc).__name__}: {exc}"
        _w.warn(
            f"[dp_tabaudit.generators] failed to import {modname!r}: "
            f"{type(exc).__name__}: {exc}",
            stacklevel=2,
        )


for _m in ("dp_diffusion", "dp_ctgan", "pate_gan", "dp_privbayes", "mst", "aim",
            "identity", "nonprivate_marginal", "nonprivate_ctgan"):
    _try_import(_m)

__all__ = [
    "Generator", "register_generator", "get_generator", "list_generators",
    "_FAILED_IMPORTS",
]
