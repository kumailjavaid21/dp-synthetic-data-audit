"""Phase 5 benchmark grid specification.

The full grid is DATASETS x GENERATORS x EPSILONS x SEEDS. Cells that match a
SKIP rule are emitted with status 'SKIP' (still recorded in grid_state.csv for
completeness); everything else is 'PENDING'.
"""
from __future__ import annotations
from typing import Iterator, Optional, Tuple

DATASETS = [
    "oulad", "uci_dropout", "uci_adult",
    "uci_bank_marketing", "uci_heart_disease", "acs_pums",
]
GENERATORS = ["dp_diffusion", "dp_ctgan", "pate_gan", "dp_privbayes", "mst", "dp_aim"]
EPSILONS = [0.5, 1.0, 2.0, 3.0, 5.0]
SEEDS = [11, 22, 33, 44, 55]  # canonical 5-seed grid (seeds 4-5 added Phase 6E)

GENERATOR_TO_VENV = {
    "dp_diffusion": "venv_opacus_new",
    "dp_ctgan": "venv_opacus_old",
    "pate_gan": "venv_opacus_old",
    "dp_privbayes": "venv_opacus_new",  # PrivBayes is opacus-agnostic
    "mst": "venv_opacus_new",            # mbi inference + private-pgm mechanisms
    "dp_aim": "venv_opacus_new",         # AIM (McKenna VLDB 2023) via private-pgm
    # 10B leakage-ladder rungs (non-private baselines):
    "identity": "venv_opacus_new",              # numpy/pandas only
    "nonprivate_marginal": "venv_opacus_new",   # numpy/pandas only
    "nonprivate_ctgan": "venv_opacus_old",      # torch + ctgan package
}

# (generator, dataset, reason)
SKIP_RULES = [
    ("pate_gan", "uci_heart_disease", "n<1000 structural floor (snsynth num_teachers)"),
]

# Datasets large enough to warrant attack-eval subsampling (n_train > 20000).
SUBSAMPLE_DATASETS = {"oulad", "uci_adult", "uci_bank_marketing", "acs_pums"}
ATTACK_EVAL_SUBSAMPLE = 5000


def cell_id(dataset: str, generator: str, eps: float, seed: int) -> str:
    return f"{dataset}-{generator}-eps{eps}-seed{seed}"


def _skip_reason(dataset: str, generator: str) -> Optional[str]:
    for g_skip, d_skip, reason in SKIP_RULES:
        if generator == g_skip and dataset == d_skip:
            return reason
    return None


def enumerate_cells() -> Iterator[Tuple[str, str, float, int, str, Optional[str]]]:
    """Yield (dataset, generator, eps, seed, status, skip_reason)."""
    for ds in DATASETS:
        for gen in GENERATORS:
            for eps in EPSILONS:
                for seed in SEEDS:
                    reason = _skip_reason(ds, gen)
                    if reason:
                        yield (ds, gen, eps, seed, "SKIP", reason)
                    else:
                        yield (ds, gen, eps, seed, "PENDING", None)


def grid_counts() -> dict:
    total = pending = skip = 0
    for *_unused, status, _r in enumerate_cells():
        total += 1
        if status == "SKIP":
            skip += 1
        else:
            pending += 1
    return {"total": total, "pending": pending, "skip": skip}


if __name__ == "__main__":
    c = grid_counts()
    print(f"DATASETS={len(DATASETS)} GENERATORS={len(GENERATORS)} "
          f"EPSILONS={len(EPSILONS)} SEEDS={len(SEEDS)}")
    print(f"total={c['total']}  pending={c['pending']}  skip={c['skip']}")
