import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from scape import compute_null_effect_separate_axis_single


def _controls(n=200, g=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (n, g)).astype(np.float32)
    ad = AnnData(x, var=pd.DataFrame(index=[f"g{j}" for j in range(g)]))
    ps = pd.Series(x.mean(axis=0), index=ad.var_names)
    return ad, ps


def _run(ad, ps, sizes=(2, 8, 32), reps=10, seed=0):
    return compute_null_effect_separate_axis_single(
        adata_subset=ad, ps_control=ps, sample_sizes=list(sizes), n_replicates=reps,
        rng=np.random.default_rng(seed),
    )


def test_output_schema():
    ad, ps = _controls()
    out = _run(ad, ps)
    assert list(out.columns) == ["n_cells", "delta_norm_l1", "delta_norm_l2"]
    assert out["n_cells"].tolist() == [2, 8, 32]


def test_empty_sample_sizes_give_empty_frame():
    ad, ps = _controls()
    assert _run(ad, ps, sizes=()).empty


def test_norms_positive_and_l1_at_least_l2():
    ad, ps = _controls()
    out = _run(ad, ps)
    assert (out["delta_norm_l2"] > 0).all()
    assert (out["delta_norm_l1"] >= out["delta_norm_l2"]).all()


def test_norm_decreases_with_sample_size():
    ad, ps = _controls()
    out = _run(ad, ps, sizes=(2, 4, 8, 16, 32))
    assert out["delta_norm_l2"].is_monotonic_decreasing
    assert out["delta_norm_l1"].is_monotonic_decreasing


def test_small_n_matches_sampling_theory():
    # Unit-variance genes, n << N: E||delta||_2 ~ sqrt(G / n).
    ad, ps = _controls(n=2000, g=200)
    out = _run(ad, ps, sizes=(4,), reps=50)
    assert out["delta_norm_l2"].iloc[0] == pytest.approx(np.sqrt(200 / 4), rel=0.1)


def test_identical_cells_give_zero_norm():
    x = np.ones((20, 5), dtype=np.float32)
    ad = AnnData(x)
    ps = pd.Series(x.mean(axis=0), index=ad.var_names)
    out = _run(ad, ps, sizes=(2, 5))
    assert np.allclose(out[["delta_norm_l1", "delta_norm_l2"]].to_numpy(), 0.0)


def test_seeded_rng_is_reproducible():
    ad, ps = _controls()
    pd.testing.assert_frame_equal(_run(ad, ps, seed=3), _run(ad, ps, seed=3))
    assert not _run(ad, ps, seed=3).equals(_run(ad, ps, seed=4))


def test_works_with_duplicate_obs_names():
    ad, ps = _controls(n=50)
    ad.obs_names = ["dup"] * ad.n_obs
    out = _run(ad, ps, sizes=(10,))
    assert np.isfinite(out["delta_norm_l2"]).all()
