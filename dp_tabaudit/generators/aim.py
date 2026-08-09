"""AIM generator (McKenna et al. VLDB 2023) via private-pgm's canonical implementation.

Inherits the entire honest-domain construction from DPMSTGenerator:
  * meta['mst_domain'] Rules A-D encoding path (same registry, same code path)
  * mbi.Domain(ordered_names, sizes) built exactly as MST builds it
  * [DOMAIN_PROVENANCE: codebook] + [DOMAIN_LEAK_CHECK] shared guarantees
  * same DP-slice mechanism (Rules A/C/D subtract from rho_total)
  * same sample() decoder (within-bin uniform / sentinel-aware / native / OHE)

Only fit() diverges: instead of dispatching to MST(data, eps, delta), we build the
canonical AIM 2-way marginal workload (max_cells=10000, weight=1) and dispatch to
AIM(eps_for_mechanism, delta).run(data, workload, num_synth_rows=len(train)).
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional
import itertools

import numpy as np
import pandas as pd

from dp_tabaudit.generators.mst import DPMSTGenerator, _PGM_MECH
from dp_tabaudit.generators.registry import register_generator

# Ensure the cloned private-pgm mechanisms/ dir is importable (same as MST's setup).
if str(_PGM_MECH) not in sys.path:
    sys.path.insert(0, str(_PGM_MECH))


@register_generator("dp_aim")
class DPAIMGenerator(DPMSTGenerator):
    name: ClassVar[str] = "dp_aim"
    method_family: ClassVar[str] = "marginal"

    def __init__(
        self,
        *,
        max_model_size: float = 80.0,
        max_iters: int = 1000,
        max_cells_workload: int = 10_000,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.max_model_size = float(max_model_size)
        self.max_iters = int(max_iters)
        self.max_cells_workload = int(max_cells_workload)

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "DPAIMGenerator":
        from aim import AIM as _AIM  # noqa: E402

        built = self._build_encoded_dataset(
            df_train, meta=meta, epsilon=epsilon, delta=delta, seed=seed,
        )
        rho_for_aim = built["rho_for_mechanism"]
        eps_for_aim = built["eps_for_mechanism"]
        data = built["data"]

        # Canonical AIM 2-way marginal workload (aim.py __main__ default):
        # all pairs, drop those whose joint domain exceeds max_cells.
        pairs = list(itertools.combinations(data.domain.attributes, 2))
        pairs = [cl for cl in pairs if data.domain.size(cl) <= self.max_cells_workload]
        workload = [(cl, 1.0) for cl in pairs]

        self._privacy_log.append({
            "step": "aim_adaptive_iteration",
            "rho": rho_for_aim,
            "eps_passed_to_mechanism_AIM": eps_for_aim,
            "delta_passed_to_mechanism_AIM": delta,
            "workload_size_2way_cliques": len(workload),
            "max_model_size_MB": self.max_model_size,
            "max_iters_per_mirror_descent": self.max_iters,
            "max_cells_per_marginal": self.max_cells_workload,
        })

        mech = _AIM(
            eps_for_aim,
            float(delta),
            prng=np.random,
            max_model_size=self.max_model_size,
            max_iters=self.max_iters,
        )
        _model, synth_data = mech.run(data, workload, num_synth_rows=len(df_train))
        synth_df = pd.DataFrame(synth_data.df.to_dict(),
                                 columns=built["ordered_names"])
        self._mst_synth_df = synth_df  # decoder key — same field name as MST
        self._delta = float(delta)
        self._actual_epsilon = float(epsilon)
        return self

    def privacy_spent(self) -> Dict[str, Any]:
        out = super().privacy_spent()
        out["mechanism"] = (
            "AIM (McKenna et al. VLDB 2023, private-pgm; adaptive-iterative "
            "Gaussian-noised 2-way marginal selection via generalized exponential "
            "mechanism + mirror-descent inference; zCDP-composed) "
            "+ DP quantile edges (Gaussian, zCDP) "
            "+ DP support release (Gaussian, zCDP). "
            "Composition asserted: rho_total = rho_for_aim + sum(rho_slices)."
        )
        return out
