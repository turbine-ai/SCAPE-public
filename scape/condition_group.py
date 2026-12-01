"""Per-base-group pseudobulk computation."""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.stats import pearsonr
from tqdm import tqdm
import scanpy as sc

from .config import ProcessingConfig
from .null_effect import compute_null_effect_separate_axis_single


@dataclass
class ConditionGroup:
    """Handles pseudobulking for a single base group.

    All randomness (techrep half-splits and control subsampling) is drawn
    from `rng`, which the caller (`pseudobulk_AI`) passes in, so a seeded
    generator makes the run reproducible.
    """

    adata: AnnData
    input_var_names: list[str]
    output_var_names: list[str]
    base_key_tuple: tuple
    cond_to_abs_indices: dict
    cfg: ProcessingConfig
    rng: np.random.Generator
    pseudobulk: pd.DataFrame | None = field(init=False, default=None)
    pseudobulk_n_cells: pd.Series | None = field(init=False, default=None)
    control_pseudobulk: pd.Series | None = field(init=False, default=None)
    pseudobulk_de: pd.DataFrame | None = field(init=False, default=None)
    techrep_corr: pd.DataFrame | None = field(init=False, default=None)
    null_effect_de: pd.DataFrame = field(init=False, default_factory=pd.DataFrame)

    def _full_key(
        self,
        condition_value,
        *,
        full_group_keys: list[str],
        base_group_keys: list[str],
        perturb_col: str,
    ) -> tuple:
        key_map = dict(zip(base_group_keys, self.base_key_tuple))
        key_map[perturb_col] = condition_value
        return tuple(key_map[k] for k in full_group_keys)

    def _create_index(self, tuples: list[tuple], names: list[str]) -> pd.MultiIndex:
        return pd.MultiIndex.from_tuples(tuples, names=names)

    def _base_group_label(self, base_group_keys: list[str]) -> str:
        if not base_group_keys:
            return "global"
        return ", ".join(
            f"{key}={value}" for key, value in zip(base_group_keys, self.base_key_tuple)
        )

    def _load_and_preprocess_condition(self, abs_indices: np.ndarray) -> AnnData:
        """Load a single condition's data from backed AnnData and preprocess it."""

        cond_ad = self.adata[abs_indices, :].to_memory()
        cond_ad = cond_ad[:, self.input_var_names].copy()

        sc.pp.normalize_total(cond_ad, target_sum=self.cfg.normalize_total_target_sum)
        sc.pp.log1p(cond_ad)

        return cond_ad

    def _calc_techrep_corr(self, ctrl: np.ndarray, cond_ad: AnnData, n_draws: int = 1) -> float:
        """Calculate technical replicate correlation by random split."""
        if n_draws < 1:
            raise ValueError(f"n_draws must be >= 1, got {n_draws}")

        corr_vals = []
        for _ in range(n_draws):
            perm = self.rng.permutation(cond_ad.n_obs)
            half = cond_ad.n_obs // 2
            h1 = perm[:half]
            h2 = perm[half:]
            m1 = np.asarray(cond_ad.X[h1, :].mean(axis=0)).ravel()
            m2 = np.asarray(cond_ad.X[h2, :].mean(axis=0)).ravel()

            h1_delta = m1 - ctrl
            h2_delta = m2 - ctrl
            corr_vals.append(pearsonr(h1_delta, h2_delta).statistic)

        return float(np.nanmean(corr_vals))

    def compute(self, base_group_keys: list[str]) -> None:
        """Compute pseudobulk, DE, technical replicate correlation, and null effect."""
        cfg = self.cfg
        full_group_keys = cfg.group_keys
        perturb_col = cfg.perturb_col
        control_label = cfg.control_label
        min_n_obs = cfg.techrep_min_n_obs
        n_draws = cfg.techrep_n_draws
        null_effect_sample_sizes = cfg.null_effect_sample_sizes
        null_effect_n_replicates = cfg.null_effect_n_replicates
        output_var_names = self.output_var_names
        group_label = self._base_group_label(base_group_keys)

        ps_rows, ps_index, ps_cell_counts = [], [], []
        de_rows, de_index = [], []
        corr_vals, corr_index = [], []

        ctrl_abs_idx = self.cond_to_abs_indices.get(control_label)
        ctrl = None
        if ctrl_abs_idx is not None:
            ctrl_ad = self._load_and_preprocess_condition(ctrl_abs_idx)
            ctrl = np.asarray(ctrl_ad.X.mean(axis=0)).ravel()
            self.control_pseudobulk = pd.Series(ctrl, index=output_var_names, name=control_label)

            valid_sizes = [s for s in null_effect_sample_sizes if s <= ctrl_ad.n_obs]
            self.null_effect_de = compute_null_effect_separate_axis_single(
                adata_subset=ctrl_ad,
                ps_control=self.control_pseudobulk,
                sample_sizes=valid_sizes,
                n_replicates=null_effect_n_replicates,
                rng=self.rng,
            )

            ctrl_key = self._full_key(
                control_label,
                full_group_keys=full_group_keys,
                base_group_keys=base_group_keys,
                perturb_col=perturb_col,
            )
            ps_rows.append(ctrl)
            ps_index.append(ctrl_key)
            ps_cell_counts.append(ctrl_ad.n_obs)
        else:
            logging.warning(
                f"Control '{control_label}' not found for base group {self.base_key_tuple}. Skipping."
            )
            return

        treatment_items = [
            (cond_val, abs_idx)
            for cond_val, abs_idx in self.cond_to_abs_indices.items()
            if cond_val != control_label
        ]
        with tqdm(
            treatment_items,
            desc=f"Group: {group_label}",
            leave=False,
            position=1,
            dynamic_ncols=True,
        ) as condition_pbar:
            for cond_val, abs_idx in condition_pbar:
                cond_ad = self._load_and_preprocess_condition(abs_idx)
                m = np.asarray(cond_ad.X.mean(axis=0)).ravel()

                full_key = self._full_key(
                    cond_val,
                    full_group_keys=full_group_keys,
                    base_group_keys=base_group_keys,
                    perturb_col=perturb_col,
                )
                ps_rows.append(m)
                ps_index.append(full_key)
                ps_cell_counts.append(cond_ad.n_obs)

                if ctrl is None:
                    continue

                de_rows.append(m - ctrl)
                de_index.append(full_key)

                if cond_ad.n_obs < min_n_obs:
                    corr_vals.append(np.nan)
                    corr_index.append(full_key)
                    continue

                corr_vals.append(
                    self._calc_techrep_corr(ctrl=ctrl, cond_ad=cond_ad, n_draws=n_draws)
                )
                corr_index.append(full_key)

        self.pseudobulk = pd.DataFrame(
            data=np.vstack(ps_rows),
            dtype=np.float32,
            index=self._create_index(ps_index, full_group_keys),
            columns=output_var_names,
        )
        self.pseudobulk_n_cells = pd.Series(
            ps_cell_counts,
            dtype=np.int32,
            index=self.pseudobulk.index,
            name="n_cells",
        )
        self.pseudobulk_de = pd.DataFrame(
            data=np.vstack(de_rows),
            dtype=np.float32,
            index=self._create_index(de_index, full_group_keys),
            columns=output_var_names,
        )
        self.techrep_corr = pd.DataFrame(
            {"replicate_correlation": corr_vals},
            dtype=np.float32,
            index=self._create_index(corr_index, full_group_keys),
        )
