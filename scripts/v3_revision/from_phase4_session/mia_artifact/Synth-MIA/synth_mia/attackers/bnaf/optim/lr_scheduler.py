# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/synth_mia/attackers/bnaf/optim/lr_scheduler.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
# stdlib
from typing import Any, Callable, Optional

# third party
import torch


class ReduceLROnPlateau(torch.optim.lr_scheduler.ReduceLROnPlateau):
    def __init__(
        self, *args: Any, early_stopping: Optional[int] = None, **kwargs: Any
    ) -> None:
        self.early_stopping = early_stopping
        self.early_stopping_counter = 0
        self.last_epoch = 0
        self.cooldown_counter = self.cooldown = self.wait = 0
        self.best: Any

        super().__init__(*args, **kwargs)

    def step(
        self,
        metrics: Any,
        epoch: Optional[int] = None,
        callback_best: Optional[Callable] = None,
        callback_reduce: Optional[Callable] = None,
    ) -> bool:
        current = metrics
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch

        if self.is_better(current, self.best):
            self.best = current
            self.num_bad_epochs = 0
            self.early_stopping_counter = 0
            if callback_best is not None:
                callback_best()
        else:
            self.num_bad_epochs += 1
            self.early_stopping_counter += 1

        if self.in_cooldown:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0  # ignore any bad epochs in cooldown

        if self.num_bad_epochs > self.patience:
            if callback_reduce is not None:
                callback_reduce()
            self._reduce_lr(epoch)
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0

        return self.early_stopping_counter == self.early_stopping