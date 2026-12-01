import pandas as pd
import pytest
from anndata import AnnData

from scape import validate_index_delimiter


def _ad(values):
    return AnnData(obs=pd.DataFrame({"gene": values}, index=[f"c{i}" for i in range(len(values))]))


def test_clean_values_pass():
    assert validate_index_delimiter(_ad(["TP53", "MYC", "ctrl"]), ["gene"], "__") is None


def test_collision_raises_and_names_column_and_value():
    with pytest.raises(ValueError, match=r"'gene'.*TP53__2"):
        validate_index_delimiter(_ad(["TP53", "TP53__2"]), ["gene"], "__")


def test_delimiter_matched_literally_not_as_regex():
    validate_index_delimiter(_ad(["a.b", "c"]), ["gene"], "|")  # '|' would match everything as regex
    with pytest.raises(ValueError):
        validate_index_delimiter(_ad(["a|b"]), ["gene"], "|")


def test_missing_column_is_ignored():
    validate_index_delimiter(_ad(["a"]), ["gene", "not_a_column"], "__")


def test_non_string_values_are_checked_as_strings():
    with pytest.raises(ValueError):
        validate_index_delimiter(_ad([1.5, 2.0]), ["gene"], ".")
