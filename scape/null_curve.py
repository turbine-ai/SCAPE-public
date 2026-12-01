"""Fit and apply a log-log null (noise-floor) curve for DE norms vs. n_cells."""

import numpy as np
import pandas as pd
from scipy.stats import linregress


def base_group_index(
    base_keys: list[tuple[str, ...]],
    group_cols: list[str],
) -> pd.Index | pd.MultiIndex:
    """Build an index for base-group keyed control pseudobulk tables."""
    if not group_cols:
        return pd.Index(["control"], name="group")
    if len(group_cols) == 1:
        return pd.Index([key[0] for key in base_keys], name=group_cols[0], dtype="object")
    return pd.MultiIndex.from_tuples(base_keys, names=group_cols)


def fit_null_curve(
    null_effect_df: pd.DataFrame,
    group_cols: list[str],
    norm_type: str = "l2",
) -> pd.DataFrame:
    """Fit a log-log null curve (per base group, or globally if group_cols is empty)."""
    norm_col = f"delta_norm_{norm_type}"
    required_cols = {"n_cells", norm_col}
    missing_cols = required_cols - set(null_effect_df.columns)
    if missing_cols:
        missing_display = ", ".join(sorted(missing_cols))
        raise KeyError(f"Missing required null effect columns: {missing_display}")

    log_norm_col = f"log10_{norm_col}"
    fit_input = null_effect_df.copy()
    fit_input = fit_input[(fit_input["n_cells"] > 0) & (fit_input[norm_col] > 0)].copy()
    fit_input["log10_n_cells"] = np.log10(fit_input["n_cells"])
    fit_input[log_norm_col] = np.log10(fit_input[norm_col])

    fit_rows: list[dict] = []
    insufficient_groups: list[dict[str, str]] = []

    if group_cols:
        for group_key, group_df in null_effect_df.groupby(group_cols, sort=False, observed=True):
            if not isinstance(group_key, tuple):
                group_key = (group_key,)

            group_df = group_df[(group_df["n_cells"] > 0) & (group_df[norm_col] > 0)].copy()
            if len(group_df) < 2:
                insufficient_groups.append(
                    {col: str(val) for col, val in zip(group_cols, group_key)}
                )
                continue

            group_df["log10_n_cells"] = np.log10(group_df["n_cells"])
            group_df[log_norm_col] = np.log10(group_df[norm_col])

            slope, intercept, r_value, p_value, std_err = linregress(
                group_df["log10_n_cells"],
                group_df[log_norm_col],
            )
            row = {col: str(val) for col, val in zip(group_cols, group_key)}
            row.update(
                {
                    "slope": float(slope),
                    "intercept": float(intercept),
                    "r_value": float(r_value),
                    "p_value": float(p_value),
                    "std_err": float(std_err),
                }
            )
            fit_rows.append(row)
    else:
        if len(fit_input) < 2:
            raise ValueError("Need at least 2 positive null-effect points to fit a null curve.")

        slope, intercept, r_value, p_value, std_err = linregress(
            fit_input["log10_n_cells"],
            fit_input[log_norm_col],
        )
        fit_rows.append(
            {
                "slope": float(slope),
                "intercept": float(intercept),
                "r_value": float(r_value),
                "p_value": float(p_value),
                "std_err": float(std_err),
            }
        )

    if insufficient_groups:
        raise ValueError(
            "Need at least 2 positive null-effect points per base group to fit a null curve. "
            f"Missing groups: {insufficient_groups}"
        )

    fit_df = pd.DataFrame(fit_rows)
    for col in fit_df.select_dtypes(include=["object"]).columns:
        fit_df[col] = fit_df[col].astype(str)
    return fit_df


def annotate_null_curve_fit(
    de_obs_df: pd.DataFrame,
    de_df: pd.DataFrame,
    null_curve_fit_df: pd.DataFrame,
    group_cols: list[str],
    norm_type: str = "l2",
) -> pd.DataFrame:
    """Add observed and expected DE norms to pseudobulk obs metadata."""
    _norm_ord = {"l1": 1, "l2": 2}[norm_type]
    obs_col = f"de_norm_{norm_type}"
    null_col = f"de_norm_null_{norm_type}"
    corrected_col = f"de_norm_corrected_{norm_type}"

    annotated_obs = de_obs_df.copy()
    de_norm = np.linalg.norm(de_df.to_numpy(), axis=1, ord=_norm_ord)
    annotated_obs[obs_col] = de_norm.astype(np.float32)

    n_cells = annotated_obs["n_cells"].to_numpy()
    if np.any(n_cells <= 0):
        raise ValueError("n_cells must be positive to predict null DE norms.")

    if group_cols:
        pred_df = annotated_obs[group_cols].astype(str).reset_index(drop=True)
        pred_df["row_order"] = np.arange(len(pred_df))
        pred_df = pred_df.merge(
            null_curve_fit_df[group_cols + ["slope", "intercept"]],
            on=group_cols,
            how="left",
            sort=False,
        ).sort_values("row_order")

        if pred_df[["slope", "intercept"]].isna().any().any():
            missing = pred_df.loc[pred_df["slope"].isna(), group_cols].drop_duplicates()
            raise ValueError(
                f"Missing null-curve fit for pseudobulk rows: {missing.to_dict(orient='records')}"
            )

        slopes = pred_df["slope"].to_numpy(dtype=np.float64)
        intercepts = pred_df["intercept"].to_numpy(dtype=np.float64)
    else:
        if len(null_curve_fit_df) != 1:
            raise ValueError("Expected a single null-curve fit row for an ungrouped dataset.")

        slopes = np.repeat(float(null_curve_fit_df.iloc[0]["slope"]), len(annotated_obs))
        intercepts = np.repeat(float(null_curve_fit_df.iloc[0]["intercept"]), len(annotated_obs))

    de_norm_null = np.power(10.0, slopes * np.log10(n_cells) + intercepts)
    annotated_obs[null_col] = de_norm_null.astype(np.float32)
    annotated_obs[corrected_col] = (de_norm / de_norm_null).astype(np.float32)
    return annotated_obs
