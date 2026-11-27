# Produces: shared definitions used by the preserved Phase 5–10 producers; original algorithms retained.
# Run: python scripts/v3_revision/from_phase4_session/mia_artifact/Synth-MIA/synth_mia/attackers/classifier.py --project-root D:\myproject
import sys as _bdma_sys
from pathlib import Path as _BDMA_Path
for _bdma_parent in _BDMA_Path(__file__).resolve().parents:
    if (_bdma_parent / '_bdma_paths.py').is_file():
        _bdma_sys.path.insert(0, str(_bdma_parent))
        break
import _bdma_paths
import numpy as np
import pandas as pd
import inspect
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier  # Example classifier
from ..base import BaseAttacker
from typing import Dict, Any, Tuple, List, Optional

class Classifier(BaseAttacker):
    """
    Shadow-Box Supervised Learning Classifier Attack.
    Houssiau, F., Jordon, J., Cohen, S. N., Daniel, O., Elliott, A., Geddes, J., Mole, C., Rangel-Smith, C., and Szpruch, L. 
    Tapas: a toolbox for adversarial privacy auditing of synthetic data. 
    arXiv preprint arXiv:2211.06550, 2022.
    """
    def __init__(self, classifier=None, **kwargs):
        """Initialize Classifier attacker.
        
        Args:
            classifier: Sklearn classifier class or instance (default: RandomForestClassifier())
            **kwargs: Additional parameters passed to the classifier if it's a class
        """
        if classifier is None:
            # Default to RandomForestClassifier with reasonable defaults
            self.clf = RandomForestClassifier(random_state=42)
        elif inspect.isclass(classifier):
            # If classifier is a class, instantiate it with kwargs
            self.clf = classifier(**kwargs)
        else:
            # If classifier is already an instance, use it directly
            self.clf = classifier
        
        super().__init__(classifier=classifier, **kwargs)
        self.name = "Classifier"
        
    def _compute_attack_scores(
        self, 
        X_test: np.ndarray, 
        synth: np.ndarray, 
        ref: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Train a classifier to distinguish between reference and synthetic data and compute attack scores.

        Parameters:
        X_test (np.ndarray): Array of test points.
        ref (np.ndarray): Reference dataset.
        synth (np.ndarray): Synthetic dataset.

        Returns:
        np.ndarray: Array of attack scores for each test point.
        """
        # Combine reference and synthetic datasets and create labels
        X_train = np.concatenate((ref, synth), axis=0)
        y_train = np.concatenate((np.zeros(len(ref)), np.ones(len(synth))), axis=0)

        # Train the classifier
        self.clf.fit(X_train, y_train)

        # Compute probabilities for the test set
        scores = self.clf.predict_proba(X_test)[:, 1]
        return np.array(scores)
