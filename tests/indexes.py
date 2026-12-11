"""Named 48-point indexes for the index tests, with the data category of each.

Put one on `smooth` with `smooth.set_axis(index)`. Whether a detector accepts
an index follows from the index's category and the detector's `requires`:

    @pytest.mark.parametrize("index", accepted_by(DiffDetector.requires), indirect=True)
    @pytest.mark.parametrize(
        ("index", "error", "message"),
        refused_by(DiffDetector.requires),
        indirect=["index"],
    )

The categories are written out by hand, not computed with `categorize()`, and
`test_data.py` checks that `categorize()` agrees with them.
"""

from typing import NamedTuple, Optional

import numpy as np
import pandas as pd
import pytest

from tsod.custom_exceptions import (
    DuplicateIndexError,
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)
from tsod.data import EvenlySpacedData, IndexedData, SeriesData, SortedData


class Case(NamedTuple):
    """An index, its data category, and the error (with text in its message)
    a detector raises when it requires a narrower category."""

    index: pd.Index
    category: type[SeriesData]
    error: Optional[type[Exception]] = None
    message: str = ""


_HOURLY = pd.date_range("2020-01-01", periods=48, freq="1h")
_LARGE_FLOAT = 1.7e9 + np.arange(48) * 3600.0  # e.g. epoch seconds, hourly
_LARGE_FLOAT[[10, 30]] += 1e-4  # float rounding offsets

_RESAMPLE_HOURLY = r'resample\("h"\)'

INDEXES = {
    # --- Evenly spaced: every step equal (float steps within FLOAT_TOLERANCE)
    "range": Case(pd.RangeIndex(48), EvenlySpacedData),
    "int": Case(pd.Index(np.arange(48) * 10), EvenlySpacedData),
    "float_even": Case(pd.Index(np.arange(48) * 0.1), EvenlySpacedData),
    "float_large_offsets": Case(pd.Index(_LARGE_FLOAT), EvenlySpacedData),
    "datetime_even": Case(_HOURLY, EvenlySpacedData),
    # Steps are equal in UTC, across the DST change on 2020-03-29
    "tz_aware": Case(
        pd.date_range("2020-03-28", periods=48, freq="1h", tz="Europe/Copenhagen"),
        EvenlySpacedData,
    ),
    "timedelta": Case(pd.timedelta_range(0, periods=48, freq="10s"), EvenlySpacedData),
    "period": Case(
        pd.period_range("2020-01-01", periods=48, freq="h"), EvenlySpacedData
    ),
    # --- Sorted, steps differ
    "float_uneven": Case(
        pd.Index(np.r_[0:24, 26:50] * 0.1),
        SortedData,
        UnevenSpacingError,
        "interpolating",
    ),
    "datetime_one_missing": Case(
        pd.date_range("2020-01-01", periods=49, freq="1h").delete(20),
        SortedData,
        UnevenSpacingError,
        _RESAMPLE_HOURLY,
    ),
    "datetime_uneven": Case(
        pd.date_range("2020-01-01", periods=52, freq="1h").delete([5, 6, 20, 35]),
        SortedData,
        UnevenSpacingError,
        _RESAMPLE_HOURLY,
    ),
    "datetime_jitter": Case(
        _HOURLY + pd.to_timedelta(np.where(np.arange(48) % 7 == 3, 3, 0), unit="s"),
        SortedData,
        UnevenSpacingError,
        _RESAMPLE_HOURLY,
    ),
    # Even on the calendar, not in seconds
    "monthly": Case(
        pd.date_range("2020-01-01", periods=48, freq="MS"),
        SortedData,
        UnevenSpacingError,
        "resample",
    ),
    # --- Numeric or time, not strictly increasing
    "float_with_nan": Case(
        pd.Index(np.r_[0:5, np.nan, 6:48] * 0.1),
        IndexedData,
        UnsortedIndexError,
        "NaN or NaT",
    ),
    "nat": Case(
        _HOURLY.insert(5, pd.NaT).delete(6),
        IndexedData,
        UnsortedIndexError,
        "NaN or NaT",
    ),
    "unsorted": Case(
        _HOURLY[[1, 0, *range(2, 48)]], IndexedData, UnsortedIndexError, "sort_index"
    ),
    "reversed": Case(_HOURLY[::-1], IndexedData, UnsortedIndexError, "sort_index"),
    "int_duplicates": Case(
        pd.Index(np.r_[0, 0:47] * 10), IndexedData, DuplicateIndexError, "groupby"
    ),
    "float_duplicates": Case(
        pd.Index(np.r_[0, 0:47] * 0.1), IndexedData, DuplicateIndexError, "groupby"
    ),
    "datetime_duplicates": Case(
        _HOURLY[[0, 0, *range(1, 47)]], IndexedData, DuplicateIndexError, "groupby"
    ),
    # --- Not numeric or time: datetimes as text, as from a CSV read without
    # parse_dates
    "datetime_strings": Case(
        pd.Index(_HOURLY.strftime("%Y-%m-%d %H:%M:%S"), dtype=object),
        SeriesData,
        UnsupportedIndexError,
        "to_datetime",
    ),
}


def accepted_by(requires: type[SeriesData]) -> list[str]:
    """Names of the indexes a detector with this `requires` accepts."""
    return [
        name for name, case in INDEXES.items() if issubclass(case.category, requires)
    ]


def refused_by(requires: type[SeriesData]) -> list:
    """(name, error, message) for each index a detector with this `requires`
    refuses, as pytest params with the name as id."""
    return [
        pytest.param(name, case.error, case.message, id=name)
        for name, case in INDEXES.items()
        if not issubclass(case.category, requires)
    ]
