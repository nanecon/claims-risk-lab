"""Check each function on small examples that can be worked out by hand."""

import pytest

from claims_risk.summary import share_zero, top_share, weighted_mean, weighted_quantile

ONES = [1, 1, 1, 1]


def test_share_zero():
    assert share_zero([0, 0, 5, 10], ONES) == 0.5


def test_share_zero_uses_weights():
    # The person with $0 has weight 3 and the other has 1, so 3/4
    assert share_zero([0, 10], [3, 1]) == 0.75


def test_weighted_mean():
    assert weighted_mean([0, 10], [3, 1]) == 2.5


def test_weighted_quantile_median():
    assert weighted_quantile([30, 10, 20], [1, 1, 1], 0.5) == 20


def test_top_share():
    # The top 25% (one person) spent 70 of 100
    assert top_share([10, 10, 10, 70], ONES, 0.25) == pytest.approx(0.7)


def test_top_share_splits_boundary_person():
    # The top 12.5% covers only half of that person
    assert top_share([10, 10, 10, 70], ONES, 0.125) == pytest.approx(0.35)
