"""Test data shared by the test files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tsod.custom_exceptions import (
    DuplicateIndexError,
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def smooth():
    """48 hourly points of a smooth signal with a little noise: no anomalies."""
    rng = np.random.default_rng(0)
    values = np.sin(np.linspace(0, 4 * np.pi, 48)) + 0.1 * rng.normal(size=48)
    index = pd.date_range("2020-01-01", periods=48, freq="1h")
    return pd.Series(values, index=index, name="value")


@pytest.fixture
def smooth_with_spike(smooth):
    """A copy of the smooth signal with a spike at position 24."""
    data = smooth.copy()
    data.iloc[24] += 50.0
    return data


@pytest.fixture
def water_level():
    """Measured water level (10-minute steps) with injected, labelled anomalies.

    Columns: water_level (with anomalies), clean (without), anomaly (the label:
    "", "spike", "constant", "interpolated", "out_of_range" or "noise").
    """
    return pd.read_csv(
        DATA_DIR / "water_level_labelled.csv",
        index_col=0,
        parse_dates=True,
        keep_default_na=False,
        dtype={"anomaly": str},
    )


# --- Indexes -------------------------------------------------------------------
# 48-point indexes for the index tests: put one on `smooth` with
# `smooth.set_axis(index)`.

_HOURLY = pd.date_range("2020-01-01", periods=48, freq="1h")
_LARGE_FLOAT = 1.7e9 + np.arange(48) * 3600.0  # e.g. epoch seconds, hourly
_LARGE_FLOAT[[10, 30]] += 1e-4  # float rounding offsets

_INDEXES = {
    # Numeric
    "range": pd.RangeIndex(48),
    "int": pd.Index(np.arange(48) * 10),
    "float_even": pd.Index(np.arange(48) * 0.1),
    "float_uneven": pd.Index(np.r_[0:24, 26:50] * 0.1),
    "float_large_offsets": pd.Index(_LARGE_FLOAT),
    "float_with_nan": pd.Index(np.r_[0:5, np.nan, 6:48] * 0.1),
    # Datetime and timedelta
    "datetime_even": _HOURLY,
    "datetime_one_missing": pd.date_range("2020-01-01", periods=49, freq="1h").delete(
        20
    ),
    "datetime_uneven": pd.date_range("2020-01-01", periods=52, freq="1h").delete(
        [5, 6, 20, 35]
    ),
    "datetime_jitter": _HOURLY
    + pd.to_timedelta(np.where(np.arange(48) % 7 == 3, 3, 0), unit="s"),
    "monthly": pd.date_range("2020-01-01", periods=48, freq="MS"),
    # Crosses the DST change on 2020-03-29 (02:00 -> 03:00 local time)
    "tz_aware": pd.date_range(
        "2020-03-28", periods=48, freq="1h", tz="Europe/Copenhagen"
    ),
    "timedelta": pd.timedelta_range(0, periods=48, freq="10s"),
    "period": pd.period_range("2020-01-01", periods=48, freq="h"),
    "nat": _HOURLY.insert(5, pd.NaT).delete(6),
    # Order and duplicates
    "unsorted": _HOURLY[[1, 0, *range(2, 48)]],
    "reversed": _HOURLY[::-1],
    "int_duplicates": pd.Index(np.r_[0, 0:47] * 10),
    "float_duplicates": pd.Index(np.r_[0, 0:47] * 0.1),
    "datetime_duplicates": _HOURLY[[0, 0, *range(1, 47)]],
    # Not numeric or time: datetimes as text, as from a CSV read without parse_dates
    "datetime_strings": pd.Index(_HOURLY.strftime("%Y-%m-%d %H:%M:%S"), dtype=object),
}


@pytest.fixture(params=list(_INDEXES))
def index(request):
    """One of the indexes in _INDEXES, by name.

    A test that asks for `index` runs once per index. To run it on some
    indexes only, name them with indirect parametrization:

        @pytest.mark.parametrize("index", ["range", "int"], indirect=True)
    """
    return _INDEXES[request.param]


# Indexes the point-counting detectors (Diff, RollingStd, ConstantValue,
# Hampel) accept: every step equal (float steps within FLOAT_TOLERANCE).
_EVENLY_SPACED = [
    "range",
    "int",
    "float_even",
    "float_large_offsets",
    "datetime_even",
    "tz_aware",  # steps are equal in UTC, across the DST change
    "timedelta",
    "period",
]
# The other indexes, with the error they raise and text in its message.
_NOT_EVENLY_SPACED = {
    "float_uneven": (UnevenSpacingError, "interpolating"),
    "float_with_nan": (UnsortedIndexError, "NaN or NaT"),
    "datetime_one_missing": (UnevenSpacingError, r'resample\("h"\)'),
    "datetime_uneven": (UnevenSpacingError, r'resample\("h"\)'),
    "datetime_jitter": (UnevenSpacingError, r'resample\("h"\)'),
    "monthly": (UnevenSpacingError, "resample"),
    "nat": (UnsortedIndexError, "NaN or NaT"),
    "unsorted": (UnsortedIndexError, "sort_index"),
    "reversed": (UnsortedIndexError, "sort_index"),
    "int_duplicates": (DuplicateIndexError, "groupby"),
    "float_duplicates": (DuplicateIndexError, "groupby"),
    "datetime_duplicates": (DuplicateIndexError, "groupby"),
    "datetime_strings": (UnsupportedIndexError, "to_datetime"),
}
assert set(_EVENLY_SPACED) | set(_NOT_EVENLY_SPACED) == set(_INDEXES)


@pytest.fixture(params=_EVENLY_SPACED)
def evenly_spaced_index(request):
    """One of the indexes the point-counting detectors accept."""
    return _INDEXES[request.param]


@pytest.fixture(params=list(_NOT_EVENLY_SPACED))
def refused_index(request):
    """(index, error, message) for an index the point-counting detectors refuse."""
    error, message = _NOT_EVENLY_SPACED[request.param]
    return _INDEXES[request.param], error, message
