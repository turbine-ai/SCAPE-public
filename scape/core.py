"""Top-level pseudobulk + DE + null-curve-correction pipeline."""

import numpy as np
import pandas as pd
from anndata import AnnData
from tqdm import tqdm

from .condition_group import ConditionGroup
from .config import ProcessingConfig
from .null_curve import annotate_null_curve_fit, base_group_index, fit_null_curve
from .validate import validate_index_delimiter


def _flatten_index(index: pd.Index, delimiter: str) -> pd.Index:
    """Make an index h5ad-serializable: MultiIndex -> joined strings.

    anndata cannot write a DataFrame with a MultiIndex into `uns`. Levels are
    joined with `delimiter` (the same convention as the `obs` index), and the
    index name records the level names, e.g. "cell_line__batch". Recover the
    levels with `df.index.str.split(delimiter, expand=True)`.
    """
    if isinstance(index, pd.MultiIndex):
        names = [str(n) for n in index.names]
        flat = index.map(lambda t: delimiter.join(map(str, t)))
        return pd.Index(flat, name=delimiter.join(names), dtype="object")
    return index.astype(str).rename(index.name)


def pseudobulk_AI(
    ad: AnnData,
    cfg: ProcessingConfig,
    input_var_names: list[str] | None = None,
    output_var_names: list[str] | None = None,
    rng: np.random.Generator | None = None,
    seed: int = 42,
) -> AnnData:
    """Pseudobulk an AnnData object using AI-method: Mean(log1p(norm)).

    All randomness (techrep half-splits, control subsampling for the null
    curve) is drawn from `rng`. If `rng` is None, one is created from `seed`,
    so repeated calls give identical results by default. Results will not
    match the original paper code bit-for-bit: the draw order differs.

    The returned AnnData is directly writable with `write_h5ad`; the
    `uns["control_pseudobulk"]` index is flattened to strings (see
    `_flatten_index`).
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    group_keys = cfg.group_keys
    perturb_col = cfg.perturb_col
    control_label = cfg.control_label
    index_delimiter = cfg.index_delimiter

    assert all(key in ad.obs.columns for key in group_keys), "Some group keys not in ad.obs"
    validate_index_delimiter(ad, group_keys, index_delimiter)

    if input_var_names is None:
        input_var_names = list(ad.var_names.astype(str))
    if output_var_names is None:
        output_var_names = list(input_var_names)
    if len(input_var_names) != len(output_var_names):
        raise ValueError("input_var_names and output_var_names must have the same length")

    group_cols_for_iteration = [k for k in group_keys if k != perturb_col]
    obs_grp = ad.obs[group_cols_for_iteration].copy()
    assert obs_grp.isna().sum().sum() == 0, "Missing values in group keys"

    all_group_keys = group_cols_for_iteration + [perturb_col]
    obs_all_grps = ad.obs[all_group_keys].copy()
    full_group_to_indices = obs_all_grps.groupby(all_group_keys, sort=False, observed=True).indices

    base_group_map: dict[tuple, dict[str, np.ndarray]] = {}
    for full_key, abs_idx in full_group_to_indices.items():
        if len(group_cols_for_iteration) == 1:
            base_key = (full_key[0],)
            cond_val = full_key[1]
        elif len(group_cols_for_iteration) == 0:
            base_key = ()
            cond_val = full_key
        else:
            base_key = full_key[: len(group_cols_for_iteration)]
            cond_val = full_key[len(group_cols_for_iteration)]

        base_group_map.setdefault(base_key, {})[cond_val] = abs_idx

    condition_groups: list[ConditionGroup] = []
    null_effect_frames: list[pd.DataFrame] = []
    null_effect_keys: list[tuple[str, ...]] = []
    control_pseudobulk_series: list[pd.Series] = []
    control_pseudobulk_keys: list[tuple[str, ...]] = []

    with tqdm(
        base_group_map.items(),
        desc="Pseudobulking groups",
        dynamic_ncols=True,
        position=0,
    ) as group_pbar:
        for base_key, cond_to_abs_idx in group_pbar:
            group_label = "global"
            if group_cols_for_iteration:
                group_label = ", ".join(
                    f"{key}={value}" for key, value in zip(group_cols_for_iteration, base_key)
                )
            group_pbar.set_postfix_str(group_label)

            cg = ConditionGroup(
                adata=ad,
                input_var_names=input_var_names,
                output_var_names=output_var_names,
                base_key_tuple=base_key,
                cond_to_abs_indices=cond_to_abs_idx,
                cfg=cfg,
                rng=rng,
            )
            cg.compute(base_group_keys=group_cols_for_iteration)

            condition_groups.append(cg)
            if not cg.null_effect_de.empty:
                null_effect_frames.append(cg.null_effect_de.copy())
                null_effect_keys.append(tuple(str(v) for v in cg.base_key_tuple))

            if cg.control_pseudobulk is not None:
                control_pseudobulk_series.append(cg.control_pseudobulk)
                control_pseudobulk_keys.append(base_key)

    de_frames = [
        cg.pseudobulk_de
        for cg in condition_groups
        if cg.pseudobulk_de is not None and len(cg.pseudobulk_de) > 0
    ]
    de_df = pd.concat(de_frames, axis=0)

    ps_n_cells_series = [
        cg.pseudobulk_n_cells for cg in condition_groups if cg.pseudobulk_n_cells is not None
    ]
    ps_n_cells = pd.concat(ps_n_cells_series, axis=0)

    tr_corr_frames = [cg.techrep_corr for cg in condition_groups if cg.techrep_corr is not None]
    tr_corr_df = pd.concat(tr_corr_frames, axis=0)

    de_df = de_df.reorder_levels(group_keys)
    de_obs_index = de_df.index.map(lambda x: index_delimiter.join(map(str, x)))
    de_obs_df = de_df.index.to_frame(index=False)
    de_obs_df.index = de_obs_index

    ps_n_cells.index = ps_n_cells.index.map(lambda x: index_delimiter.join(map(str, x)))
    de_obs_df["n_cells"] = ps_n_cells.loc[de_obs_df.index].values

    tr_corr_df = tr_corr_df.reorder_levels(group_keys)
    tr_corr_series = tr_corr_df["replicate_correlation"].copy()
    tr_corr_series.index = tr_corr_series.index.map(lambda x: index_delimiter.join(map(str, x)))
    de_obs_df["techrep_corr"] = tr_corr_series.reindex(de_obs_df.index).values

    if control_pseudobulk_series:
        control_index = base_group_index(control_pseudobulk_keys, group_cols_for_iteration)
        control_pseudobulk_df = pd.DataFrame(
            [s.values for s in control_pseudobulk_series],
            index=control_index,
            columns=de_df.columns,
            dtype=np.float32,
        )
        control_pseudobulk_df.index = _flatten_index(control_pseudobulk_df.index, index_delimiter)
    else:
        control_pseudobulk_df = pd.DataFrame()

    if not null_effect_frames:
        raise ValueError("No null_effect_de computed for any groups.")

    if group_cols_for_iteration:
        null_effect_df = pd.concat(
            null_effect_frames,
            keys=null_effect_keys,
            names=group_cols_for_iteration,
        ).reset_index(level=-1, drop=True)
        null_effect_df.reset_index(inplace=True)
    else:
        null_effect_df = pd.concat(null_effect_frames, ignore_index=True)

    for col in null_effect_df.select_dtypes(include=["object"]).columns:
        null_effect_df[col] = null_effect_df[col].astype(str)

    null_curve_fit_df = fit_null_curve(
        null_effect_df=null_effect_df,
        group_cols=group_cols_for_iteration,
        norm_type=cfg.norm_type,
    )
    de_obs_df = annotate_null_curve_fit(
        de_obs_df=de_obs_df,
        de_df=de_df,
        null_curve_fit_df=null_curve_fit_df,
        group_cols=group_cols_for_iteration,
        norm_type=cfg.norm_type,
    )

    de_adata = AnnData(
        X=de_df.values,
        obs=de_obs_df,
        var=pd.DataFrame(index=pd.Index(de_df.columns, name="gene_symbol")),
    )

    de_adata.uns["config"] = {
        "group_keys": list(group_keys),
        "perturb_col": perturb_col,
        "control_label": control_label,
    }
    de_adata.uns["control_pseudobulk"] = control_pseudobulk_df
    de_adata.uns["null_effect_de"] = null_effect_df
    de_adata.uns["null_curve_fit"] = null_curve_fit_df
    de_adata.uns["processing_config"] = cfg.to_metadata_dict()

    return de_adata
