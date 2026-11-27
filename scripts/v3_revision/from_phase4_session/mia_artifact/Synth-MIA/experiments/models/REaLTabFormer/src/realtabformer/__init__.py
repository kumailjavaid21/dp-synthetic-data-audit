# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/experiments/models/REaLTabFormer/src/realtabformer/__init__.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
from pathlib import Path

from . import (
    data_utils,
    realtabformer,
    rtf_analyze,
    rtf_datacollator,
    rtf_exceptions,
    rtf_sampler,
    rtf_trainer,
    rtf_validators,
)
from .realtabformer import REaLTabFormer

__version__ = (Path(__file__).parent / "VERSION").read_text().strip()

__all__ = [
    "REaLTabFormer",
    "realtabformer",
    "data_utils",
    "rtf_sampler",
    "rtf_validators",
    "rtf_exceptions",
    "rtf_datacollator",
    "rtf_trainer",
    "rtf_analyze",
]
