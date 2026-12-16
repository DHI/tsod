"""Tests of src/tsod/fit_requirements.py: what fit() needs from the data.

How `Detector.fit()` applies a requirement is tested in test_base.py.
"""

import numpy as np
import pandas as pd
import pytest

from tsod.data import SeriesData
from tsod.fit_requirements import ConsecutiveFinite


def data(values) -> SeriesData:
    return SeriesData(pd.Series(values, dtype=float).to_frame())


# --- ConsecutiveFinite ---------------------------------------------------------


def test_one_run_is_enough():
    assert ConsecutiveFinite(2).unmet(data([1.0, np.nan, 2.0, 3.0, np.nan])) is None


@pytest.mark.parametrize(
    "values",
    [[1.0, np.nan, 2.0, np.nan, 3.0], [1.0, np.inf, 2.0, -np.inf, 3.0]],
    ids=["nan", "inf"],
)
def test_no_run_of_finite_values(values):
    assert (
        ConsecutiveFinite(2).unmet(data(values))
        == "at least 2 consecutive finite values; got 5 points, 3 finite."
    )


def test_one_value_on_one_missing_point():
    assert (
        ConsecutiveFinite(1).unmet(data([np.nan]))
        == "at least 1 finite value; got 1 point, 0 finite."
    )


def test_integer_values():
    assert ConsecutiveFinite(2).unmet(SeriesData(pd.Series([1, 2]).to_frame())) is None


def test_n_below_one():
    with pytest.raises(ValueError, match="n must be at least 1, got 0"):
        ConsecutiveFinite(0)


def test_equal_and_repr():
    assert ConsecutiveFinite(2) == ConsecutiveFinite(2)
    assert ConsecutiveFinite(2) != ConsecutiveFinite(3)
    assert repr(ConsecutiveFinite(2)) == "ConsecutiveFinite(2)"
