"""End-to-end tests of pseudobulk_AI on synthetic screens with known ground truth."""

import logging

import anndata
import numpy as np
import pandas as pd
import pytest

from scape import pseudobulk_AI
from scape.core import _flatten_index

from .conftest import CONTROL, N_GENES, PERTURBATIONS, STRONG_GENES, log1p_norm, make_config, make_screen

NON_CONTROL = sorted(PERTURBATIONS)


# ---------------------------------------------------------------- output structure
def test_output_shape_and_index(de_result):
    assert de_result.shape == (len(PERTURBATIONS), N_GENES)
    assert sorted(de_result.obs_names) == sorted(f"hepg2__{p}" for p in PERTURBATIONS)
    assert CONTROL not in set(de_result.obs["gene"])
    assert de_result.var_names.name == "gene_symbol"
    assert list(de_result.var_names) == [f"g{j}" for j in range(N_GENES)]
    assert de_result.X.dtype == np.float32


def test_obs_columns(de_result):
    expected = {"cell_line", "gene", "n_cells", "techrep_corr",
                "de_norm_l2", "de_norm_null_l2", "de_norm_corrected_l2"}
    assert expected <= set(de_result.obs.columns)


def test_uns_contents(de_result):
    uns = de_result.uns
    assert uns["config"] == {"group_keys": ["cell_line", "gene"], "perturb_col": "gene",
                             "control_label": CONTROL}
    assert uns["processing_config"]["null_effect_n_replicates"] == 5
    assert uns["null_effect_de"]["n_cells"].tolist() == [2, 4, 8, 16, 32, 64, 128]
    assert list(uns["null_curve_fit"]["cell_line"]) == ["hepg2"]
    cp = uns["control_pseudobulk"]
    assert cp.shape == (1, N_GENES) and list(cp.index) == ["hepg2"]


def test_n_cells(de_result):
    got = de_result.obs.set_index("gene")["n_cells"].to_dict()
    assert got == PERTURBATIONS


# ---------------------------------------------------------------- numerical correctness
def test_de_matches_reference_implementation(screen, de_result):
    x = log1p_norm(screen.X.toarray())
    ctrl_mean = x[(screen.obs["gene"] == CONTROL).to_numpy()].mean(axis=0)
    for pert in NON_CONTROL:
        expected = x[(screen.obs["gene"] == pert).to_numpy()].mean(axis=0) - ctrl_mean
        np.testing.assert_allclose(de_result[f"hepg2__{pert}"].X.ravel(), expected, atol=1e-5)
    np.testing.assert_allclose(de_result.uns["control_pseudobulk"].to_numpy().ravel(), ctrl_mean, atol=1e-5)


def test_de_norm_is_norm_of_x(de_result):
    np.testing.assert_allclose(de_result.obs["de_norm_l2"], np.linalg.norm(de_result.X, axis=1), rtol=1e-5)
    o = de_result.obs
    np.testing.assert_allclose(o["de_norm_corrected_l2"], o["de_norm_l2"] / o["de_norm_null_l2"], rtol=1e-5)


def test_strong_perturbation_hits_the_right_genes(de_result):
    de = de_result["hepg2__STRONG"].X.ravel()
    assert (de[:STRONG_GENES] > 1.0).all()
    assert np.abs(de[STRONG_GENES:]).max() < np.abs(de[:STRONG_GENES]).min()


def test_strong_perturbation_separates_from_null(de_result):
    o = de_result.obs.set_index("gene")
    assert o.loc["STRONG", "de_norm_corrected_l2"] > 3 * o.loc[["NULL_A", "NULL_B"], "de_norm_corrected_l2"].max()
    assert o.loc["STRONG", "techrep_corr"] > 0.8
    assert (o.loc[["NULL_A", "NULL_B"], "techrep_corr"].abs() < 0.5).all()


def test_null_curve_slope_near_sampling_theory(de_result):
    # Sizes here are <= N_CTRL / 2, so the expected slope is close to -0.5.
    assert de_result.uns["null_curve_fit"]["slope"].iloc[0] == pytest.approx(-0.5, abs=0.1)


def test_techrep_nan_below_min_cells(de_result):
    o = de_result.obs.set_index("gene")
    assert np.isnan(o.loc["SINGLE", "techrep_corr"])
    assert np.isfinite(o.loc[["STRONG", "NULL_A", "NULL_B"], "techrep_corr"]).all()


@pytest.mark.parametrize("norm_type, ord_", [("l1", 1), ("l2", 2)])
def test_norm_type(screen, norm_type, ord_):
    de = pseudobulk_AI(screen, make_config(norm_type=norm_type))
    col = f"de_norm_{norm_type}"
    assert {col, f"de_norm_null_{norm_type}", f"de_norm_corrected_{norm_type}"} <= set(de.obs.columns)
    np.testing.assert_allclose(de.obs[col], np.linalg.norm(de.X, ord=ord_, axis=1), rtol=1e-5)


# ---------------------------------------------------------------- reproducibility
def test_default_seed_is_reproducible(screen, de_result):
    again = pseudobulk_AI(screen, make_config())
    pd.testing.assert_frame_equal(again.obs, de_result.obs)
    pd.testing.assert_frame_equal(again.uns["null_effect_de"], de_result.uns["null_effect_de"])


def test_seed_and_rng_change_random_parts_only(screen, de_result):
    other = pseudobulk_AI(screen, make_config(), seed=7)
    np.testing.assert_array_equal(other.X, de_result.X)  # DE itself is deterministic
    assert not other.uns["null_effect_de"].equals(de_result.uns["null_effect_de"])
    a = pseudobulk_AI(screen, make_config(), rng=np.random.default_rng(7))
    pd.testing.assert_frame_equal(a.obs, other.obs)  # rng=default_rng(s) == seed=s


# ---------------------------------------------------------------- gene selection
def test_input_output_var_names(screen):
    de = pseudobulk_AI(screen, make_config(), input_var_names=["g0", "g1", "g7"],
                       output_var_names=["A", "B", "C"])
    assert list(de.var_names) == ["A", "B", "C"]
    assert de.shape == (len(PERTURBATIONS), 3)
    assert list(de.uns["control_pseudobulk"].columns) == ["A", "B", "C"]


def test_var_names_length_mismatch_raises(screen):
    with pytest.raises(ValueError, match="same length"):
        pseudobulk_AI(screen, make_config(), input_var_names=["g0", "g1"], output_var_names=["A"])


# ---------------------------------------------------------------- input validation
def test_delimiter_collision_raises(screen):
    ad = screen.copy()
    ad.obs["gene"] = ad.obs["gene"].replace({"NULL_A": "NULL__A"})
    with pytest.raises(ValueError, match="delimiter"):
        pseudobulk_AI(ad, make_config())


def test_custom_delimiter(screen):
    de = pseudobulk_AI(screen, make_config(index_delimiter="|"))
    assert "hepg2|STRONG" in de.obs_names


# ---------------------------------------------------------------- base groups
def test_multiple_base_groups():
    ad = make_screen(batches=("b1", "b2"))
    de = pseudobulk_AI(ad, make_config(group_keys=("cell_line", "batch", "gene")))
    assert de.n_obs == 2 * len(PERTURBATIONS)
    assert "hepg2__b2__STRONG" in de.obs_names
    fit = de.uns["null_curve_fit"]
    assert sorted(fit["batch"]) == ["b1", "b2"]
    cp = de.uns["control_pseudobulk"]
    assert cp.index.name == "cell_line__batch"
    assert sorted(cp.index) == ["hepg2__b1", "hepg2__b2"]
    assert set(de.uns["null_effect_de"]["batch"]) == {"b1", "b2"}


def test_base_group_without_control_is_skipped(caplog):
    ad = make_screen(batches=("b1",), batches_without_control=("b9",))
    with caplog.at_level(logging.WARNING):
        de = pseudobulk_AI(ad, make_config(group_keys=("batch", "gene")))
    assert set(de.obs["batch"]) == {"b1"}
    assert "b9" in caplog.text


def test_no_base_group_columns():
    ad = make_screen()
    de = pseudobulk_AI(ad, make_config(group_keys=("gene",)))
    assert sorted(de.obs_names) == NON_CONTROL
    assert len(de.uns["null_curve_fit"]) == 1


# ---------------------------------------------------------------- I/O
def test_backed_input_matches_in_memory(tmp_path, screen, de_result):
    path = tmp_path / "screen.h5ad"
    screen.write_h5ad(path)
    backed = anndata.read_h5ad(path, backed="r")
    try:
        de = pseudobulk_AI(backed, make_config())
    finally:
        backed.file.close()
    np.testing.assert_allclose(de.X, de_result.X, atol=1e-6)
    pd.testing.assert_frame_equal(de.obs, de_result.obs)


@pytest.mark.parametrize("group_keys", [("gene",), ("cell_line", "gene"), ("cell_line", "batch", "gene")])
def test_write_h5ad_round_trip(tmp_path, group_keys):
    de = pseudobulk_AI(make_screen(batches=("b1", "b2")), make_config(group_keys=group_keys))
    path = tmp_path / "de.h5ad"
    de.write_h5ad(path)
    back = anndata.read_h5ad(path)
    np.testing.assert_array_equal(back.X, de.X)
    pd.testing.assert_frame_equal(back.obs, de.obs, check_dtype=False, check_categorical=False)
    for key in ("control_pseudobulk", "null_effect_de", "null_curve_fit"):
        pd.testing.assert_frame_equal(back.uns[key], de.uns[key], check_dtype=False,
                                      check_index_type=False)


def test_flatten_index():
    mi = pd.MultiIndex.from_tuples([("hepg2", "b1"), ("k562", "b2")], names=["cell_line", "batch"])
    flat = _flatten_index(mi, "__")
    assert not isinstance(flat, pd.MultiIndex)
    assert list(flat) == ["hepg2__b1", "k562__b2"] and flat.name == "cell_line__batch"
    assert flat.str.split("__", expand=True).equals(mi.set_names([None, None]))
    single = _flatten_index(pd.Index([1, 2], name="x"), "__")
    assert list(single) == ["1", "2"] and single.name == "x"
