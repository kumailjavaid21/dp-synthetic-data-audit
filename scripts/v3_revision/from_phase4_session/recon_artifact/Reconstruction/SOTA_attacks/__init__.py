# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/recon_artifact/Reconstruction/SOTA_attacks/__init__.py --project-root D:\myproject
"""
State-of-the-Art (SOTA) reconstruction attacks from published papers.

This module provides wrappers for published attack implementations,
linking to external repositories while conforming to our standard attack interface.
"""
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths

from .linear_reconstruction import linear_reconstruction_attack

__all__ = [
    'linear_reconstruction_attack',
]
