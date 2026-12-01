"""Shared fixtures: small synthetic Perturb-seq screens with known ground truth."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from anndata import AnnData  # noqa: E402

from scape import ProcessingConfig, pseudobulk_AI  # noqa: E402

N_GENES = 40
N_CTRL = 300
CONTROL = "ctrl"
STRONG_GENES = 5  # STRONG perturbation multiplies genes g0..g4 by STRONG_FOLD
STRONG_FOLD = 8.0

# label -> n_cells. NULL_* are drawn from the control distribution (no effect).
PERTURBATIONS = {"STRONG": 60, "NULL_A": 40, "NULL_B": 25, "SINGLE": 1}


def make_screen(
    batches: tuple[str, ...] = ("b1",),
    batches_without_control: tuple[str, ...] = (),
    seed: int = 0,
) -> AnnData:
    """Raw-count AnnData: obs columns `cell_line`, `batch`, `gene` (perturbation)."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(0.0, 0.7, N_GENES)  # ~50 UMIs/cell: no empty cells
    strong = base.copy()
    strong[:STRONG_GENES] *= STRONG_FOLD

    blocks, rows = [], []
    for batch in batches + batches_without_control:
        groups = dict(PERTURBATIONS)
        if batch not in batches_without_control:
            groups = {CONTROL: N_CTRL, **groups}
        for label, n in groups.items():
            mean = strong if label == "STRONG" else base
            blocks.append(rng.poisson(mean, (n, N_GENES)))
            rows += [("hepg2", batch, label)] * n

    obs = pd.DataFrame(rows, columns=["cell_line", "batch", "gene"])
    obs.index = [f"cell{i}" for i in range(len(obs))]
    var = pd.DataFrame(index=[f"g{j}" for j in range(N_GENES)])
    return AnnData(sp.csr_matrix(np.vstack(blocks).astype(np.float32)), obs=obs, var=var)


def make_config(group_keys=("cell_line", "gene"), **overrides) -> ProcessingConfig:
    """Fast config: small sample sizes (all well below N_CTRL / 2) and few replicates."""
    kwargs = dict(
        group_keys=list(group_keys),
        perturb_col="gene",
        control_label=CONTROL,
        null_effect_sample_sizes=[2, 4, 8, 16, 32, 64, 128],
        null_effect_n_replicates=5,
        techrep_n_draws=3,
    )
    kwargs.update(overrides)
    return ProcessingConfig(**kwargs)


def log1p_norm(x: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Reference implementation of normalize_total + log1p, independent of scanpy."""
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(x / x.sum(axis=1, keepdims=True) * target_sum)


@pytest.fixture(scope="session")
def screen() -> AnnData:
    return make_screen()


@pytest.fixture(scope="session")
def de_result(screen):
    """Pipeline output on the single-batch screen (shared, treat as read-only)."""
    return pseudobulk_AI(screen, make_config())
