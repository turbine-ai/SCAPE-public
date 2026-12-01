import numpy as np
import pandas as pd
import pytest

from scape import annotate_null_curve_fit, base_group_index, fit_null_curve

SIZES = np.array([2, 4, 8, 16, 32, 64])


def _power_law(a, b, sizes=SIZES):
    """norm = 10**a * n**b, exactly."""
    return pd.DataFrame({"n_cells": sizes, "delta_norm_l2": 10**a * sizes.astype(float) ** b,
                         "delta_norm_l1": 3 * 10**a * sizes.astype(float) ** b})


# ---------------------------------------------------------------- fit_null_curve
def test_global_fit_recovers_exact_power_law():
    fit = fit_null_curve(_power_law(1.3, -0.5), group_cols=[])
    assert len(fit) == 1
    row = fit.iloc[0]
    assert row["slope"] == pytest.approx(-0.5)
    assert row["intercept"] == pytest.approx(1.3)
    assert row["r_value"] == pytest.approx(-1.0)


def test_l1_fit_uses_l1_column():
    fit = fit_null_curve(_power_law(1.0, -0.5), group_cols=[], norm_type="l1")
    assert fit.iloc[0]["intercept"] == pytest.approx(1.0 + np.log10(3))


def test_grouped_fit_one_row_per_group():
    df = pd.concat([
        _power_law(1.0, -0.5).assign(batch="b1"),
        _power_law(2.0, -0.7).assign(batch="b2"),
    ])
    fit = fit_null_curve(df, group_cols=["batch"]).set_index("batch")
    assert fit.loc["b1", "slope"] == pytest.approx(-0.5)
    assert fit.loc["b2", "slope"] == pytest.approx(-0.7)
    assert fit.loc["b2", "intercept"] == pytest.approx(2.0)


def test_non_positive_points_are_dropped():
    df = _power_law(1.0, -0.5)
    df.loc[len(df)] = {"n_cells": 128, "delta_norm_l2": 0.0, "delta_norm_l1": 0.0}
    assert fit_null_curve(df, group_cols=[]).iloc[0]["slope"] == pytest.approx(-0.5)


def test_missing_column_raises_keyerror():
    with pytest.raises(KeyError, match="delta_norm_l2"):
        fit_null_curve(pd.DataFrame({"n_cells": SIZES}), group_cols=[])


def test_too_few_points_raises():
    with pytest.raises(ValueError):
        fit_null_curve(_power_law(1.0, -0.5, sizes=np.array([2])), group_cols=[])
    one_point_group = pd.concat([
        _power_law(1.0, -0.5).assign(batch="b1"),
        _power_law(1.0, -0.5, sizes=np.array([2])).assign(batch="b2"),
    ])
    with pytest.raises(ValueError, match="b2"):
        fit_null_curve(one_point_group, group_cols=["batch"])


# ---------------------------------------------------------------- annotate_null_curve_fit
def _de(rows):
    return pd.DataFrame(np.array(rows, dtype=float), columns=["g0", "g1"])


def test_annotate_global_values():
    de_df = _de([[3.0, 4.0], [0.0, 1.0]])
    obs = pd.DataFrame({"n_cells": [4, 100]})
    fit = pd.DataFrame({"slope": [-0.5], "intercept": [1.0]})
    out = annotate_null_curve_fit(obs, de_df, fit, group_cols=[])
    expected_null = 10 ** (1.0 - 0.5 * np.log10([4, 100]))  # 5, 1
    np.testing.assert_allclose(out["de_norm_l2"], [5.0, 1.0], rtol=1e-6)
    np.testing.assert_allclose(out["de_norm_null_l2"], expected_null, rtol=1e-6)
    np.testing.assert_allclose(out["de_norm_corrected_l2"], [5.0, 1.0] / expected_null, rtol=1e-6)
    assert "n_cells" in out and len(out) == 2  # input columns kept


def test_annotate_l1():
    out = annotate_null_curve_fit(
        pd.DataFrame({"n_cells": [10]}), _de([[3.0, -4.0]]),
        pd.DataFrame({"slope": [0.0], "intercept": [0.0]}), group_cols=[], norm_type="l1",
    )
    assert out["de_norm_l1"].iloc[0] == pytest.approx(7.0)
    assert out["de_norm_corrected_l1"].iloc[0] == pytest.approx(7.0)


def test_annotate_grouped_uses_each_groups_fit_and_keeps_row_order():
    obs = pd.DataFrame({"batch": ["b2", "b1", "b2"], "n_cells": [10, 10, 10]}, index=["x", "y", "z"])
    fit = pd.DataFrame({"batch": ["b1", "b2"], "slope": [0.0, 0.0], "intercept": [0.0, 1.0]})
    out = annotate_null_curve_fit(obs, _de([[1, 0]] * 3), fit, group_cols=["batch"])
    assert list(out.index) == ["x", "y", "z"]
    np.testing.assert_allclose(out["de_norm_null_l2"], [10.0, 1.0, 10.0], rtol=1e-6)


def test_annotate_missing_group_fit_raises():
    obs = pd.DataFrame({"batch": ["b3"], "n_cells": [10]})
    fit = pd.DataFrame({"batch": ["b1"], "slope": [-0.5], "intercept": [1.0]})
    with pytest.raises(ValueError, match="b3"):
        annotate_null_curve_fit(obs, _de([[1, 0]]), fit, group_cols=["batch"])


def test_annotate_rejects_non_positive_n_cells():
    with pytest.raises(ValueError, match="n_cells"):
        annotate_null_curve_fit(pd.DataFrame({"n_cells": [0]}), _de([[1, 0]]),
                                pd.DataFrame({"slope": [-0.5], "intercept": [1.0]}), group_cols=[])


# ---------------------------------------------------------------- base_group_index
def test_base_group_index_shapes():
    assert list(base_group_index([()], [])) == ["control"]
    one = base_group_index([("hepg2",), ("k562",)], ["cell_line"])
    assert not isinstance(one, pd.MultiIndex) and one.name == "cell_line"
    assert list(one) == ["hepg2", "k562"]
    two = base_group_index([("hepg2", "b1")], ["cell_line", "batch"])
    assert isinstance(two, pd.MultiIndex) and list(two.names) == ["cell_line", "batch"]
