# SCAPE

**S**ampling-**C**alibrated **A**djustment of **P**erturbation **E**ffects. This repository contains the code for the SCAPE method; the Python package is `scape`.

Pseudobulk differential expression for single-cell perturbation screens (Perturb-seq / CRISPR screens), with a **null-curve correction** that makes effect sizes comparable across perturbations with very different cell counts.

Input: one AnnData of raw UMI counts with a perturbation label per cell.
Output: one AnnData with one row per perturbation. Each row holds the DE signature over genes plus QC columns: cell count, technical-replicate correlation, and the raw, expected-null and corrected DE norms.

## Why the correction

The magnitude of a pseudobulk DE vector depends on how many cells went into it. With few cells, sampling noise alone produces a large norm, so a perturbation with 10 cells can look stronger than one with 500 cells and a real effect. `scape` measures that noise floor directly from the control cells. It subsamples controls at 2, 4, …, 8192 cells and fits a log-log line of DE norm against cell count. Each perturbation's norm is then reported as a multiple of the norm expected from noise alone at its cell count.

`de_norm_corrected ≈ 1` means "indistinguishable from sampling noise". Larger values mean a real effect.

## Install

Requires Python ≥ 3.13 and [Poetry](https://python-poetry.org/).

```bash
poetry install
```

This installs the runtime dependencies (anndata, scanpy, numpy, scipy, h5py, tqdm, matplotlib) and the `dev` group (ipykernel, for the example notebook).

## Quick start

```python
import anndata
import numpy as np
from scape import ProcessingConfig, pseudobulk_AI
from scape.plots import save_dataset_plots

# Raw counts; backed mode keeps X on disk. Only one perturbation is read into memory at a time.
ad = anndata.read_h5ad("raw_counts.h5ad", backed="r")

# Single cell line? Add a constant column so it becomes the base group.
ad.obs["cell_line"] = "hepg2"

cfg = ProcessingConfig(
    group_keys=["cell_line", "gene"],   # columns that define one pseudobulk sample
    perturb_col="gene",                 # column holding the perturbation label
    control_label="non-targeting",      # value of perturb_col for control cells
    norm_type="l2",                     # "l2" or "l1"
)

de = pseudobulk_AI(ad, cfg)          # seed=42 by default; pass seed=... or rng=... to change
de.write_h5ad("pseudobulk_de.h5ad")
save_dataset_plots(de, "plots/", "my_screen")
```

Runs are reproducible by default: every random draw (the half-splits and the control subsampling) comes from one generator seeded with `seed=42`. Pass a different `seed`, or your own `rng=np.random.default_rng(...)`. Results will not match the original paper code bit-for-bit, because the order of draws differs.

## Worked example

[`example/example.ipynb`](example/example.ipynb) runs the full pipeline on the HepG2 Perturb-seq screen from GEO [GSE264667](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667). The steps are download (resumable, pure Python), inspect, configure, run, save and plot. Run it from the `example/` folder; downloads go to `example/raw/` and results to `example/processed/`. Both folders are git-ignored.

The notebook uses the perturbation column `gene` with control label `non-targeting`, which match the GSE264667 HepG2 file. If you point it at a different file, the configuration cell checks both settings and lists candidate values when they don't match.

## Configuration

`ProcessingConfig` ([`scape/config.py`](scape/config.py)):

| Field | Default | Meaning |
|---|---|---|
| `group_keys` | required | `obs` columns that together identify one pseudobulk sample. Must include `perturb_col`. |
| `perturb_col` | required | `obs` column with the perturbation label. |
| `control_label` | required | Value of `perturb_col` marking control cells. |
| `norm_type` | `"l2"` | `"l2"` or `"l1"`: the norm used for DE magnitude and the null curve. |
| `input_h5ad_path` | `None` | Recorded in output metadata only. |
| `normalize_total_target_sum` | `1e4` | Counts per cell after library-size normalization. |
| `techrep_n_draws` | `5` | Random half-splits per perturbation for `techrep_corr`. |
| `techrep_min_n_obs` | `2` | Below this cell count `techrep_corr` is `NaN`. |
| `null_effect_n_replicates` | `15` | Control subsamples per sample size. |
| `null_effect_sample_sizes` | `2, 4, …, 8192` | Control subsample sizes. Sizes larger than the control population are skipped. |
| `index_delimiter` | `"__"` | Joins group-key values into the output `obs` index. It must not occur in any group-key value; this is checked up front. |

The config is validated when it is created. It raises `ValueError` if `perturb_col` is not in `group_keys`, if `group_keys` has duplicates, if `norm_type` is not `"l1"`/`"l2"`, or if `index_delimiter` is empty. Mistakes therefore fail immediately, not after the full run.

**Base groups.** Every group key except `perturb_col` defines a base group, for example a cell line or a batch. Each base group gets its own control pseudobulk and its own null curve. A base group with no control cells is skipped with a warning.

## Output

`pseudobulk_AI` returns an AnnData with one row per non-control perturbation in each base group:

| Slot | Content |
|---|---|
| `X` | DE signature: mean log1p-normalized expression of the perturbation minus that of the control, per gene (`float32`). |
| `obs.index` | Group-key values joined by `index_delimiter`, e.g. `hepg2__TP53`. |
| `obs[<group_keys>]` | The group-key values as columns. |
| `obs["n_cells"]` | Cells in the perturbation. |
| `obs["techrep_corr"]` | Mean Pearson r between the DE vectors of two random halves of the perturbation's cells. Near 0 means noise; near 1 means a reproducible effect. |
| `obs["de_norm_<t>"]` | ‖DE vector‖, raw. |
| `obs["de_norm_null_<t>"]` | Norm expected from sampling noise at `n_cells`, read off the base group's null curve. |
| `obs["de_norm_corrected_<t>"]` | `de_norm / de_norm_null`. |
| `var.index` | Gene identifiers as given in the input `var_names` (or `output_var_names`), named `gene_symbol`. |
| `uns["control_pseudobulk"]` | Control mean expression per base group (rows) and gene (columns). The index is a flat string, so the result writes to `.h5ad`. With two or more base-group columns, values are joined by `index_delimiter` and the index name records the levels (e.g. `cell_line__batch` → `hepg2__b1`); recover them with `df.index.str.split("__", expand=True)`. |
| `uns["null_effect_de"]` | The subsampling table: `n_cells`, `delta_norm_l1`, `delta_norm_l2` per base group. |
| `uns["null_curve_fit"]` | Per base group: `slope`, `intercept`, `r_value`, `p_value`, `std_err` of the log-log fit. |
| `uns["config"]`, `uns["processing_config"]` | Run configuration. |

`<t>` is `norm_type`. To restrict or rename genes, use `pseudobulk_AI(..., input_var_names=[...], output_var_names=[...])`. The two lists must be the same length: the first selects input genes, the second labels them in the output.

## Diagnostic plots

`scape.plots` draws two figures in Turbine brand colours:

- **`plot_value_distributions(de, title)`**: histograms of all DE values and of the control pseudobulk values, with n, mean, std, min and max. Above 1M values, the histogram is drawn from a seeded random sample.
- **`plot_qc_joint(de, title)`**: a 2×2 grid of scatter plots, each with histograms along the edges. The left column uses the raw DE norm and the right column the SCAPE-corrected norm. Axes label them `effect size (raw)` (`obs["de_norm_<t>"]`) and `effect size (scape)` (`obs["de_norm_corrected_<t>"]`).
  - **Top row:** DE norm vs `n_cells`, log-log, coloured and sized by `techrep_corr`. For the raw norm the noise floor (the lower edge of the cloud) falls with cell count; after correction it is flat at ≈ 1. Real effects can still rise with `n_cells`, because the corrected norm is a signal-to-noise ratio.
  - **Bottom row:** `techrep_corr` vs DE norm, coloured and sized by `n_cells` (log scale). For the raw norm, perturbations with the same `techrep_corr` spread out by cell count; after correction they collapse onto one curve. Two independent measures of effect strength agreeing is the main check that the correction works.
- **`save_dataset_plots(de, out_dir, name)`** writes both figures as `<name>_distributions.png` and `<name>_qc_joint.png`.

Use `background="paper"` for the brand's off-white background. Poppins is used if it is installed; otherwise the default sans-serif font.

## Package layout

```
scape/
  config.py              ProcessingConfig
  core.py                pseudobulk_AI: the end-to-end pipeline
  condition_group.py     ConditionGroup: per-base-group pseudobulk, DE, techrep correlation, null effect
  null_effect.py         control subsampling → noise-floor table
  null_curve.py          log-log fit and annotation of observed / expected / corrected norms
  validate.py            index-delimiter collision check
  plots.py               diagnostic figures (Turbine style)
example/
  example.ipynb          end-to-end walkthrough on GSE264667 (HepG2)
  raw/  processed/       data folders (contents git-ignored)
```

## Status and known limitations

- **Tests cover current behaviour, not the known statistical issues.** `poetry run pytest` runs 70 tests on synthetic screens with known ground truth: config validation, the delimiter check, the null subsampling, the log-log fit, end-to-end DE against an independent reference implementation, reproducibility, backed-mode input, `.h5ad` round trips and the plots. The null-curve calibration issues are not tested.

## License

MIT. See [LICENSE](LICENSE).
