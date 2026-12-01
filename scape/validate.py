"""Input validation helpers.

`validate_index_delimiter` checks that no value in the group-key columns
contains the index delimiter. Group-key values are joined with that delimiter
to build the flat output `obs` index (`index_delimiter.join(map(str, x))`),
so a collision would make the index ambiguous.
"""

from anndata import AnnData

def validate_index_delimiter(ad: AnnData, group_keys: list[str], delimiter: str) -> None:
    """Validate that the index delimiter does not appear in any group key values."""
    for col in group_keys:
        if col not in ad.obs.columns:
            continue
        str_values = ad.obs[col].astype(str)
        contains_delimiter = str_values.str.contains(delimiter, regex=False, na=False)
        if contains_delimiter.any():
            problematic_values = str_values[contains_delimiter].unique()[:5]
            raise ValueError(
                f"Index delimiter '{delimiter}' found in column '{col}'. "
                f"Examples: {list(problematic_values)}. "
                f"Please choose a different delimiter."
            )

    return None