# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/synth_mia/attackers/mc.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np
from ..base import BaseAttacker
from typing import Dict, Any, Tuple, List, Optional

class MC(BaseAttacker):
    """
    Black-Box Monte Carlo (MC) Attack
    Hilprecht, B., Harterich, M., and Bernau, D. Monte Carlo and reconstruction membership inference attacks against generative models. 
    Proceedings on Privacy Enhancing Technologies, 2019:232 – 249, 2019. URL https://api.semanticscholar.org/CorpusID:199546273.
    Implementation from: https://arxiv.org/abs/2302.12580

    """
    def __init__(self, **kwargs):
        """Initialize MC attacker.
        
        Args:
            **kwargs: Additional parameters (none needed for this attack)
        """
        super().__init__(**kwargs)
        self.name = "MC"
        
    @staticmethod
    def d(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        if len(X.shape) == 1:
            return np.sum((X - Y) ** 2, axis=1)
        else:
            res = np.zeros((X.shape[0], Y.shape[0]))
            for i, x in enumerate(X):
                res[i] = MC.d(x, Y)
            return res

    def _compute_attack_scores(
        self, 
        X_test: np.ndarray, 
        synth: np.ndarray, 
        ref: Optional[np.ndarray] = None
    ) -> np.ndarray:
        scores = np.zeros(X_test.shape[0])
        distances = np.zeros((X_test.shape[0], synth.shape[0]))
        for i, x in enumerate(X_test):
            distances[i] = MC.d(x, synth)
        # median heuristic (Eq. 4 of Hilprecht)
        min_dist = np.min(distances, 1)
        assert min_dist.size == X_test.shape[0]
        epsilon = np.median(min_dist)
        for i, x in enumerate(X_test):
            scores[i] = np.sum(distances[i] < epsilon)
        scores = scores / synth.shape[0]
        return scores
