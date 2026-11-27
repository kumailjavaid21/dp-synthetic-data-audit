# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/experiments/models/REaLTabFormer/src/realtabformer/__main__.py --project-root D:\myproject
"""Entry point when invoked with python -m realtabformer."""  # pragma: no cover
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths

if __name__ == "__main__":  # pragma: no cover
    import sys

    import realtabformer

    if "--version" in sys.argv:
        print(f"REaLTabFormer version: {realtabformer.__version__}")
