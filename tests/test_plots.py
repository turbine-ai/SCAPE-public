import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from scape.plots import (
    TURBINE_COLORS,
    plot_qc_joint,
    plot_value_distributions,
    save_dataset_plots,
    turbine_style,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_value_distributions_returns_figure(de_result):
    fig = plot_value_distributions(de_result, "test")
    assert isinstance(fig, Figure)
    assert len(fig.axes) >= 2


def test_value_distributions_subsamples_large_input(de_result):
    fig = plot_value_distributions(de_result, "test", max_plot_values=50, rng=np.random.default_rng(0))
    assert isinstance(fig, Figure)


def test_qc_joint_has_four_panels_with_effect_size_labels(de_result):
    fig = plot_qc_joint(de_result, "test")
    labels = {ax.get_xlabel() for ax in fig.axes} | {ax.get_ylabel() for ax in fig.axes}
    assert "effect size (raw)" in labels
    assert "effect size (scape)" in labels
    assert sum(ax.get_xscale() == "log" for ax in fig.axes) >= 4


def test_qc_joint_infers_l1(screen):
    from scape import pseudobulk_AI

    from .conftest import make_config

    de = pseudobulk_AI(screen, make_config(norm_type="l1"))
    assert isinstance(plot_qc_joint(de, "l1"), Figure)


@pytest.mark.parametrize("background, expected", [("white", "#ffffff"), ("paper", TURBINE_COLORS["paper"])])
def test_background(de_result, background, expected):
    fig = plot_qc_joint(de_result, background=background)
    assert to_hex(fig.get_facecolor()).lower() == expected.lower()


def test_turbine_style_restores_rcparams():
    before = dict(plt.rcParams)
    with turbine_style("paper"):
        assert to_hex(plt.rcParams["figure.facecolor"]).lower() == TURBINE_COLORS["paper"].lower()
    assert plt.rcParams["figure.facecolor"] == before["figure.facecolor"]


def test_save_dataset_plots(tmp_path, de_result):
    paths = save_dataset_plots(de_result, tmp_path / "plots", "demo", dpi=40)
    assert set(paths) == {"distributions", "qc_joint"}
    assert paths["qc_joint"].name == "demo_qc_joint.png"
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0
    assert not plt.get_fignums()  # figures closed after saving
