"""Configuration for pseudobulk processing."""

from dataclasses import asdict, dataclass, field

import numpy as np

NORM_TYPES = ("l1", "l2")


@dataclass
class ProcessingConfig:
    """Configuration for pseudobulk processing.

    Validated on construction, so a bad config fails immediately instead of
    after the full pipeline has run. `input_h5ad_path` is optional and only
    recorded in output metadata; the package does not do I/O itself.
    """

    group_keys: list[str]
    perturb_col: str
    control_label: str
    norm_type: str = "l2"
    input_h5ad_path: str | None = None
    normalize_total_target_sum: float = 1e4
    techrep_n_draws: int = 5
    techrep_min_n_obs: int = 2
    null_effect_n_replicates: int = 15
    null_effect_sample_sizes: list[int] = field(
        default_factory=lambda: [int(v) for v in 2 ** np.arange(1, 14)]
    )
    index_delimiter: str = "__"

    def __post_init__(self) -> None:
        self.group_keys = list(self.group_keys)
        if len(set(self.group_keys)) != len(self.group_keys):
            raise ValueError(f"group_keys contains duplicates: {self.group_keys}")
        if self.perturb_col not in self.group_keys:
            raise ValueError(
                f"perturb_col '{self.perturb_col}' must be one of group_keys {self.group_keys}; "
                "otherwise different perturbations collapse onto the same row key."
            )
        if self.norm_type not in NORM_TYPES:
            raise ValueError(f"norm_type must be one of {NORM_TYPES}, got {self.norm_type!r}")
        if not self.index_delimiter:
            raise ValueError("index_delimiter must be a non-empty string")

    def to_metadata_dict(self) -> dict:
        """Plain-dict representation, safe to stash in AnnData.uns."""
        return asdict(self)
