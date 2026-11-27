# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/synth_mia/attackers/dcr_diff.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np
from ..base import BaseAttacker
from scipy.spatial import cKDTree
from typing import Dict, Any, Tuple, List, Optional

class DCRDiff(BaseAttacker):
    """
    Shadow Box Distance to Closest Record Difference (DCR-Diff) attack. 
    Chen, D., Yu, N., Zhang, Y., and Fritz, M. Gan-leaks: A taxonomy of membership inference attacks againstgenerative models. 
    In Proceedings of the 2020 ACM SIGSAC Conference on Computer and Communications Security, CCS '20. ACM, October 2020. doi: 10.1145/3372297.3417238. 
    URL http://dx.doi.org/10.1145/3372297.3417238.
    """
    def __init__(self, distance_type=2):
        """Initialize DCR-Diff attacker.
        
        Args:
            distance_type: Type of distance metric (default: 2 for L2 norm)
        """
        super().__init__(distance_type=distance_type)
        self.name = "DCR-Diff"

    def find_nearest_neighbor_distances(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Find the distance to the nearest neighbor in Y for each point in X.
        
        Args:
            X (np.ndarray): Query points
            Y (np.ndarray): Reference points
        
        Returns:
            np.ndarray: Array of distances to the nearest neighbor
        """
        tree = cKDTree(Y)
        distances, _ = tree.query(X, k=1, p=self.distance_type)
        return distances

    def _compute_attack_scores(
        self, 
        X_test: np.ndarray, 
        synth: np.ndarray, 
        ref: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute the attack scores using efficient nearest neighbor search with differential scoring.
        
        Args:
            X_test (np.ndarray): Test data (member and non-member)
            ref (np.ndarray): Reference data
            synth (np.ndarray): Synthetic data
        
        Returns:
            np.ndarray: Predicted scores
        """
        min_distances_synth = self.find_nearest_neighbor_distances(X_test, synth)
        min_distances_ref = self.find_nearest_neighbor_distances(X_test, ref)
        scores = (-(min_distances_synth - min_distances_ref))
        return scores
