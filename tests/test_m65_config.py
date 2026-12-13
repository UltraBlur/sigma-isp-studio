"""M6.5/M9 — one configuration resolver for Web, CLI, server and the bench."""

import pytest

from fitter import config


def test_defaults_are_22_for_new_work():
    cfg = config.resolve()
    assert cfg.source_output == "srgb-g22" and cfg.isp_output == "srgb-g22"
    assert cfg.profile == "legacy" and cfg.objective_version == "v1"
    assert cfg.seed == 302


def test_objective_defaults_follow_the_profile_but_can_be_overridden():
    assert config.resolve(profile="legacy").objective_version == "v1"
    assert config.resolve(profile="balanced").objective_version == "v2"
    assert config.resolve(profile="balanced", objective_version="v1").objective_version == "v1"
    assert config.resolve(profile="legacy", objective_version="v2").objective_version == "v2"


def test_unknown_outputs_and_profiles_are_rejected_not_ignored():
    with pytest.raises(ValueError, match="output encoding"):
        config.resolve(isp_output="gamma2.4")
    with pytest.raises(ValueError, match="profile"):
        config.resolve(profile="fast")
    with pytest.raises(ValueError, match="objective"):
        config.resolve(objective_version="v3")


def test_conflicting_sample_arguments_are_rejected():
    with pytest.raises(ValueError, match="either sample_tokens or samples"):
        config.resolve(samples="chart", sample_tokens=("abc",))


def test_resolved_config_is_hashable_and_complete():
    cfg = config.resolve(profile="balanced", seed=7)
    as_dict = cfg.as_dict()
    assert as_dict["profile"] == "balanced" and as_dict["seed"] == 7
    assert as_dict["source_output"] == "srgb-g22"
    assert config.FitConfig(**{**as_dict, "sample_tokens": tuple(as_dict["sample_tokens"])}).sha256() == cfg.sha256()
