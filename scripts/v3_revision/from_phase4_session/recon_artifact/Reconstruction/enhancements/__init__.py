# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/recon_artifact/Reconstruction/enhancements/__init__.py --project-root D:\myproject
"""
Enhancement wrappers for reconstruction attacks.

Enhancements are composable wrappers that augment base attack methods
without modifying their core implementation. Examples include:
- Chaining: Sequential feature prediction
- Ensembling: Combining multiple attack methods

Only chaining and ensembling are implemented; they are the two the paper
evaluates.
"""
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths

from .chaining_wrapper import apply_chaining
from .ensembling_wrapper import apply_ensembling

__all__ = ['apply_chaining', 'apply_ensembling']
