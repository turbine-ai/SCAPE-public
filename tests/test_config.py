import pytest

from scape import ProcessingConfig


def _cfg(**kw):
    base = dict(group_keys=["cell_line", "gene"], perturb_col="gene", control_label="ctrl")
    base.update(kw)
    return ProcessingConfig(**base)


def test_defaults():
    cfg = _cfg()
    assert cfg.norm_type == "l2"
    assert cfg.null_effect_sample_sizes == [2**k for k in range(1, 14)]
    assert all(type(s) is int for s in cfg.null_effect_sample_sizes)
    assert cfg.index_delimiter == "__"
    assert cfg.normalize_total_target_sum == 1e4


def test_group_keys_tuple_is_converted_to_list():
    cfg = _cfg(group_keys=("cell_line", "gene"))
    assert cfg.group_keys == ["cell_line", "gene"]


def test_default_sample_sizes_are_not_shared_between_instances():
    a, b = _cfg(), _cfg()
    a.null_effect_sample_sizes.append(99)
    assert 99 not in b.null_effect_sample_sizes


@pytest.mark.parametrize(
    "overrides, match",
    [
        (dict(group_keys=["cell_line"]), "perturb_col"),
        (dict(group_keys=["gene", "gene"]), "duplicates"),
        (dict(norm_type="L2"), "norm_type"),
        (dict(norm_type="linf"), "norm_type"),
        (dict(index_delimiter=""), "index_delimiter"),
    ],
)
def test_invalid_config_raises(overrides, match):
    with pytest.raises(ValueError, match=match):
        _cfg(**overrides)


@pytest.mark.parametrize("norm_type", ["l1", "l2"])
def test_valid_norm_types(norm_type):
    assert _cfg(norm_type=norm_type).norm_type == norm_type


def test_to_metadata_dict_round_trips():
    cfg = _cfg(norm_type="l1", techrep_n_draws=7)
    d = cfg.to_metadata_dict()
    assert isinstance(d, dict)
    assert ProcessingConfig(**d) == cfg
