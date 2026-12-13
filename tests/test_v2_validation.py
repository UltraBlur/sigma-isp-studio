"""Acceptance C — the validation set must not overlap the training set."""

import numpy as np
import pytest

from core import oracle
from fitter import sampler


def _balanced():
    return sampler.build(sampler.SamplingConfig(profile="balanced", seed=302),
                         orc=oracle.default())


def test_default_validation_excludes_every_training_row():
    train = _balanced()
    valid = sampler.validation_set(seed=1302, exclude=train)
    report = sampler.overlap_report(train, valid)
    assert report["exact_rgb_overlap"] == 0
    assert report["chart_rows"] == 0
    assert valid.meta["overlap"]["excluded"] > 0
    # the old fallback included the 72 chart rows that are also in training
    assert valid.meta["overlap"]["remaining"] == 0


def test_explicit_chart_block_is_labelled_not_used_as_independent_validation():
    train = _balanced()
    valid = sampler.validation_set(seed=1302, exclude=train, include_chart=True)
    chart_rows = sum(1 for n in valid.names if n == "chart")
    assert chart_rows == 72
    report = sampler.overlap_report(train, valid, ignore_names=("chart",))
    assert report["exact_rgb_overlap"] == 0


def test_overlap_report_counts_exact_and_near_rows():
    train = sampler.SampleSet(xs=np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),
                              names=["a", "a"], weights=np.ones(2))
    valid = sampler.SampleSet(xs=np.array([[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]]),
                              names=["chart", "chart"], weights=np.ones(2))
    report = sampler.overlap_report(train, valid)
    assert report["exact_rgb_overlap"] == 1
    assert report["chart_rows"] == 2
