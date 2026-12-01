"""Diagnostic plots for `pseudobulk_AI` output, in Turbine brand colors.

Two figures per dataset:

* `plot_value_distributions` — histogram of every DE value (X) and of the
  control pseudobulk values (`uns["control_pseudobulk"]`).
* `plot_qc_joint` — two joint plots with marginals:
  `n_cells` vs raw DE norm (log-log; shows the noise floor the null curve
  corrects for), and corrected DE norm vs technical-replicate correlation.

Requires matplotlib (not a declared dependency of the package core).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.gridspec import SubplotSpec
from matplotlib.ticker import LogLocator, NullFormatter

# Turbine brand palette (turbine.ai).
TURBINE_COLORS = {
    "coral": "#FF6666",
    "teal": "#33C7CC",
    "purple": "#9E5BA6",
    "gold": "#E5BD73",
    "blue": "#6191BD",
    "slate": "#425266",
    "ink": "#0F0A26",
    "paper": "#F7F5FF",
}
TURBINE_CYCLE = [TURBINE_COLORS[k] for k in ("coral", "teal", "purple", "gold", "blue")]

# Sequential brand colormap: teal (low) -> purple -> coral (high).
TURBINE_CMAP = LinearSegmentedColormap.from_list(
    "turbine", [TURBINE_COLORS["teal"], TURBINE_COLORS["purple"], TURBINE_COLORS["coral"]]
)

_GRID = "#E6E3F0"  # paper darkened slightly; reads as a hairline on white or paper
_FILL_ALPHA = 0.75
_POINT_ALPHA = 0.5


def _brand_font() -> list[str]:
    """Poppins when installed, otherwise matplotlib's default sans (no findfont warnings)."""
    try:
        font_manager.findfont("Poppins", fallback_to_default=False)
        return ["Poppins", "DejaVu Sans"]
    except ValueError:
        return ["DejaVu Sans"]


def turbine_rc(background: str = "white") -> dict:
    """matplotlib rcParams for the Turbine look. `background` = "white" or "paper"."""
    bg = TURBINE_COLORS["paper"] if background == "paper" else "white"
    ink = TURBINE_COLORS["ink"]
    return {
        "font.family": "sans-serif",
        "font.sans-serif": _brand_font(),
        "figure.facecolor": bg,
        "axes.facecolor": bg,
        "savefig.facecolor": bg,
        "axes.edgecolor": ink,
        "axes.labelcolor": ink,
        "axes.titlecolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.linewidth": 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": _GRID,
        "grid.linewidth": 0.8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "axes.titlesize": 9,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "figure.titlesize": 14,
        "axes.prop_cycle": mpl.cycler(color=TURBINE_CYCLE),
    }


@contextmanager
def turbine_style(background: str = "white") -> Iterator[None]:
    """Context manager applying `turbine_rc` without leaking global state."""
    with mpl.rc_context(turbine_rc(background)):
        yield


# --------------------------------------------------------------------------- helpers


def _fmt_count(n: int) -> str:
    return f"{n / 1e6:.1f}M" if n >= 1_000_000 else f"{n:,}"


def _stats_line(values: np.ndarray, n_total: int | None = None) -> str:
    n = len(values) if n_total is None else n_total
    return (
        f"n={_fmt_count(n)}  mean={np.mean(values):.3g}  std={np.std(values):.3g}  "
        f"min={np.min(values):.3g}  max={np.max(values):.3g}"
    )


def _dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x)


def _log_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    lo, hi = np.min(values), np.max(values)
    if lo == hi:
        lo, hi = lo / 1.1, hi * 1.1
    return np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)


def _style_log_axis(ax: Axes, axis: str) -> None:
    """Decade-only tick labels (10^0, 10^1, ...) like the reference figures."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(LogLocator(base=10))
    target.set_minor_formatter(NullFormatter())


def _joint_axes(fig: Figure, spec: SubplotSpec) -> tuple[Axes, Axes, Axes]:
    """Main scatter axis with a top and right marginal histogram axis."""
    gs = spec.subgridspec(
        2, 2, width_ratios=(4, 1), height_ratios=(1, 2.6), wspace=0.06, hspace=0.06
    )
    ax = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax)
    ax_top.tick_params(labelbottom=False)
    ax_right.tick_params(labelleft=False)
    return ax, ax_top, ax_right


def _fmt_limit(v: float) -> str:
    return f"{int(round(v))}" if float(v).is_integer() else f"{v:.3g}"


def _top_colorbar(fig: Figure, ax_top: Axes, mappable, label: str) -> None:
    """Small horizontal colorbar above the top marginal, min/max labels only."""
    cax = ax_top.inset_axes([0.58, 1.14, 0.42, 0.075])
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    vmin, vmax = mappable.norm.vmin, mappable.norm.vmax
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    cbar.set_ticks([vmin, vmax], labels=[_fmt_limit(vmin), _fmt_limit(vmax)])
    cax.tick_params(labelsize=7, length=0, pad=2)
    cbar.outline.set_edgecolor(TURBINE_COLORS["ink"])
    cbar.outline.set_linewidth(1.0)
    cax.text(-0.03, 0.5, label, transform=cax.transAxes, ha="right", va="center", fontsize=8)


def _joint_plot(
    fig: Figure,
    spec: SubplotSpec,
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    xlog: bool,
    ylog: bool,
    color: str,
    c: np.ndarray | None = None,
    c_label: str | None = None,
    c_log: bool = False,
    size_range: tuple[float, float] = (6.0, 80.0),
    n_bins: int = 30,
) -> Axes:
    """Scatter with marginals. If `c` is given, points are coloured *and* sized by it.

    Points with a missing `c` are drawn small in slate underneath; high-`c`
    points are drawn last so they sit on top.
    """
    mask = np.isfinite(x) & np.isfinite(y)
    if xlog:
        mask &= x > 0
    if ylog:
        mask &= y > 0
    x, y = x[mask], y[mask]

    ax, ax_top, ax_right = _joint_axes(fig, spec)
    point_kw = dict(alpha=_POINT_ALPHA + 0.1, edgecolors="white", linewidths=0.4)
    if c is None:
        ax.scatter(x, y, s=14, color=color, **point_kw)
    else:
        c = c[mask]
        ok = np.isfinite(c) & ((c > 0) if c_log else True)
        if (~ok).any():
            ax.scatter(x[~ok], y[~ok], s=size_range[0], color=TURBINE_COLORS["slate"], **point_kw)
        xc, yc, cc = x[ok], y[ok], c[ok]
        order = np.argsort(cc)
        xc, yc, cc = xc[order], yc[order], cc[order]
        vmin, vmax = float(cc.min()), float(cc.max())
        norm = LogNorm(vmin, vmax) if c_log else Normalize(vmin, vmax)
        frac = np.clip(np.ma.filled(norm(cc), 0.5), 0, 1)
        sizes = size_range[0] + (size_range[1] - size_range[0]) * frac
        ax.scatter(xc, yc, c=cc, s=sizes, cmap=TURBINE_CMAP, norm=norm, **point_kw)
        # Opaque mappable so the colorbar doesn't inherit the points' alpha.
        _top_colorbar(fig, ax_top, mpl.cm.ScalarMappable(norm, TURBINE_CMAP), c_label or "")

    xbins = _log_bins(x, n_bins) if xlog else n_bins
    ybins = _log_bins(y, n_bins) if ylog else n_bins
    hist_kw = dict(color=color, alpha=_FILL_ALPHA, edgecolor="white", linewidth=0.6)
    ax_top.hist(x, bins=xbins, **hist_kw)
    ax_right.hist(y, bins=ybins, orientation="horizontal", **hist_kw)

    if xlog:
        ax.set_xscale("log")
        _style_log_axis(ax, "x")
    if ylog:
        ax.set_yscale("log")
        _style_log_axis(ax, "y")

    # Marginals: keep only the baseline spine against the main axis.
    ax_top.grid(axis="x", visible=False)
    ax_right.grid(axis="y", visible=False)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


# --------------------------------------------------------------------------- figures


def plot_value_distributions(
    de_adata: AnnData,
    title: str | None = None,
    *,
    max_plot_values: int = 1_000_000,
    n_bins: int = 100,
    rng: np.random.Generator | None = None,
    background: str = "white",
) -> Figure:
    """Histograms of all DE values and of control pseudobulk values.

    Summary stats in the subtitle use *all* values; only the histogram is drawn
    from a random subsample of at most `max_plot_values` when X is larger.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    de_vals = _dense(de_adata.X).ravel()
    de_vals = de_vals[np.isfinite(de_vals)]

    ctrl = de_adata.uns.get("control_pseudobulk")
    ctrl_vals = (
        np.asarray(ctrl, dtype=np.float64).ravel() if ctrl is not None else np.array([])
    )
    ctrl_vals = ctrl_vals[np.isfinite(ctrl_vals)]

    with turbine_style(background):
        fig, (ax_de, ax_ctrl) = plt.subplots(1, 2, figsize=(11, 4.4))
        hist_kw = dict(
            color=TURBINE_COLORS["coral"], alpha=_FILL_ALPHA, edgecolor="white", linewidth=0.5
        )

        de_title = _stats_line(de_vals)
        de_plot = de_vals
        if len(de_vals) > max_plot_values:
            de_plot = rng.choice(de_vals, size=max_plot_values, replace=False)
            de_title += (
                f"\n(plotting {_fmt_count(max_plot_values)}/{_fmt_count(len(de_vals))}"
                " sampled values)"
            )
        ax_de.hist(de_plot, bins=n_bins, **hist_kw)
        ax_de.set_title(de_title)
        ax_de.set_xlabel("DE value")
        ax_de.set_ylabel("Count")

        if len(ctrl_vals):
            ax_ctrl.hist(ctrl_vals, bins=n_bins, **hist_kw)
            ax_ctrl.set_title(_stats_line(ctrl_vals))
        else:
            ax_ctrl.text(0.5, 0.5, "no control pseudobulk", ha="center", va="center",
                         transform=ax_ctrl.transAxes)
        ax_ctrl.set_xlabel("control value")
        ax_ctrl.set_ylabel("Count")

        if title:
            fig.suptitle(title)
        fig.tight_layout()
    return fig


def plot_qc_joint(
    de_adata: AnnData,
    title: str | None = None,
    *,
    norm_type: str | None = None,
    background: str = "white",
) -> Figure:
    """2×2 joint plots comparing the raw DE norm with the SCAPE-corrected one.

    Columns: raw norm (left) vs SCAPE-corrected norm (right).
    Rows: against `n_cells` (top; points coloured by `techrep_corr`) and against
    `techrep_corr` (bottom; points coloured by `n_cells`, log scale).

    What a working correction looks like:
    * top row: the noise floor (lower edge of the cloud) falls with `n_cells`
      for the raw norm but is flat at ~1 for the SCAPE norm. Real effects can
      still rise with `n_cells`: the corrected norm is a signal-to-noise ratio.
    * bottom row: at a given `techrep_corr`, the raw norm is spread by cell
      count (colour bands), the SCAPE norm collapses onto one curve.
    """
    if norm_type is None:
        norm_type = de_adata.uns.get("processing_config", {}).get("norm_type", "l2")
    raw_col = f"de_norm_{norm_type}"
    corr_col = f"de_norm_corrected_{norm_type}"
    obs = de_adata.obs
    missing = [c for c in ("n_cells", raw_col, corr_col, "techrep_corr") if c not in obs]
    if missing:
        raise KeyError(f"de_adata.obs is missing columns: {missing}")

    def col(name: str) -> np.ndarray:
        return pd.to_numeric(obs[name], errors="coerce").to_numpy(dtype=np.float64)

    color = TURBINE_COLORS["coral"]
    n_cells, techrep = col("n_cells"), col("techrep_corr")
    norms = {
        "raw": (col(raw_col), "effect size (raw)"),
        "scape": (col(corr_col), "effect size (scape)"),
    }
    with turbine_style(background):
        fig = plt.figure(figsize=(11, 11))
        outer = fig.add_gridspec(
            2, 2, wspace=0.32, hspace=0.42, left=0.08, right=0.98, bottom=0.06, top=0.91
        )
        for j, (norm_vals, norm_label) in enumerate(norms.values()):
            _joint_plot(
                fig, outer[0, j], n_cells, norm_vals,
                xlabel="n_cells", ylabel=norm_label, xlog=True, ylog=True, color=color,
                c=techrep, c_label="techrep_corr",
            )
            _joint_plot(
                fig, outer[1, j], norm_vals, techrep,
                xlabel=norm_label, ylabel="techrep_corr", xlog=True, ylog=False, color=color,
                c=n_cells, c_label="n_cells", c_log=True,
            )
        if title:
            fig.suptitle(title, y=0.995)
    return fig


def save_dataset_plots(
    de_adata: AnnData,
    out_dir: str | Path,
    name: str,
    *,
    fmt: str = "png",
    dpi: int = 150,
    background: str = "white",
) -> dict[str, Path]:
    """Render both figures for one dataset and write them to `out_dir`.

    Returns {"distributions": path, "qc_joint": path}.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "distributions": plot_value_distributions(de_adata, name, background=background),
        "qc_joint": plot_qc_joint(de_adata, name, background=background),
    }
    paths: dict[str, Path] = {}
    for key, fig in figures.items():
        path = out_dir / f"{name}_{key}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths[key] = path
    return paths
