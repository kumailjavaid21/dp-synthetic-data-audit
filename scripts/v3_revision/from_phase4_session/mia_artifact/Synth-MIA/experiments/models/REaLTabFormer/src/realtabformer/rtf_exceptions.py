# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/experiments/models/REaLTabFormer/src/realtabformer/rtf_exceptions.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
class SampleEmptyError(Exception):
    """Exception raised for generated samples without valid observations.

    Attributes:
        salary -- input salary which caused the error
        message -- explanation of the error
    """

    def __init__(
        self, message="Generated sample is empty after validation.", in_size=None
    ):
        self.in_size = in_size
        self.message = message
        super().__init__(self.message)

    def __str__(self):
        return f"{self.in_size} -> {self.message}"


class SampleEmptyLimitError(SampleEmptyError):
    """Exception raised when SampleEmptyError is raised
    continuously for some specific limit."""

    def __init__(
        self,
        message="Generated sample is still empty after the set limit.",
        in_size=None,
    ):
        super().__init__(message, in_size)
