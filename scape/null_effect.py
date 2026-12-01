"""Null-effect estimation by subsampling the control population.

For each sample size `n`, draw `n_replicates` random subsets of `n` control
cells (without replacement), take their mean expression, subtract the
full-control pseudobulk, and record the L1 and L2 norms of that difference.
The mean norm per `n` is the DE norm expected from sampling noise alone, with
no real perturbation effect; `fit_null_curve` turns it into the null curve.

Note: the reference pseudobulk is computed from the same control cells that
are subsampled, so the noise shrinks by roughly `(N - n) / (N - 1)` as `n`
approaches the control population size `N` (see the README's Method section).
"""

import numpy as np
import pandas as pd
from anndata import AnnData


def compute_null_effect_separate_axis_single(
    adata_subset: AnnData,
    ps_control: pd.Series,
    sample_sizes: list[int],
    n_replicates: int,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Compute control-vs-control null DE norm curve for one group.

    Subsampling draws from `rng` so results are reproducible when the caller
    passes a seeded Generator. Indexing is positional, so duplicate obs_names
    cannot inflate a draw.
    """
    if rng is None:
        rng = np.random.default_rng()

    downsampled_de_norm = []
    ctrl = ps_control.copy()

    for n_cells in sample_sizes:
        l1_norms = []
        l2_norms = []

        for _ in range(n_replicates):
            rnd_pos = rng.choice(adata_subset.n_obs, size=n_cells, replace=False)
            rnd_ad = adata_subset[rnd_pos, :]
            rnd_mean = np.asarray(rnd_ad.X.mean(axis=0)).ravel()
            rnd_delta = rnd_mean - ctrl.values

            l1_norms.append(float(np.linalg.norm(rnd_delta, ord=1)))
            l2_norms.append(float(np.linalg.norm(rnd_delta, ord=2)))

        downsampled_de_norm.append(
            {
                "n_cells": int(n_cells),
                "delta_norm_l1": float(np.mean(l1_norms)),
                "delta_norm_l2": float(np.mean(l2_norms)),
            }
        )

    return pd.DataFrame(downsampled_de_norm)
