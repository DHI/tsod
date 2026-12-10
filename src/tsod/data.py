"""Data categories passed from `Detector` to `_fit()` and `_detect()`.

`Detector.fit()` and `Detector.detect()` sort the input into the most specific
category with `categorize()`. Each detector declares the category it needs in
its class attribute `requires`, and the base class checks the data against it.

Categories form a hierarchy, so data of a more specific category is valid
wherever a more general one is accepted::

    SeriesData            datetime, timedelta, period or numeric index
    └── SortedData        index strictly increasing (no duplicates, no NaN)
        └── EvenlySpacedData  steps between index values are equal

Construct these classes only through `categorize()`, which checks the
properties each category promises.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .custom_exceptions import UnsupportedIndexError

FLOAT_TOLERANCE = 1e-3
"""Relative tolerance for the steps of a float index to count as equal.

Each step of a float index may differ from the median step by this fraction of
the median step. The median, unlike the first step, is not thrown off by one
jittered or missing sample. The tolerance absorbs float rounding (``np.arange(0, 10, 0.1)`` has steps
that differ in the last digits) and still catches a missing sample, which
doubles a step. Datetime, timedelta, period and integer indexes have to
match exactly. A period index steps in whole periods, so monthly periods are
evenly spaced although calendar months differ in length."""


def _is_time_index(index: pd.Index) -> bool:
    return isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex))


@dataclass(frozen=True, eq=False)
class SeriesData:
    """Data with a datetime, timedelta, period or numeric index, in any order."""

    frame: pd.DataFrame

    @property
    def series(self) -> pd.Series:
        """The single column of `frame` as a Series."""
        if self.frame.shape[1] != 1:
            raise ValueError("Input DataFrame must contain exactly one column.")
        return self.frame.iloc[:, 0]

    def __getattr__(self, name: str):
        # Detectors written before the categories existed received pandas
        # objects and call e.g. data.rolling(); point them to the fix.
        if name.startswith("__"):
            raise AttributeError(name)
        raise AttributeError(
            f"{type(self).__name__} has no attribute {name!r}. Detectors receive "
            "a tsod.data category, not a pandas object: use data.frame, or "
            "data.series for a single column."
        )

    def _has_supported_index(self) -> bool:
        """Whether the index is datetime, timedelta, period or numeric."""
        index = self.frame.index
        if _is_time_index(index):
            return True
        return pd.api.types.is_numeric_dtype(
            index.dtype
        ) and not pd.api.types.is_bool_dtype(index.dtype)

    def _is_sorted(self) -> bool:
        """Whether the index is strictly increasing, without NaN or NaT."""
        index = self.frame.index
        if index.hasnans:
            return False
        if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
            values = index.asi8
        else:
            values = index.to_numpy()
        # Compare neighbours rather than np.diff, which can overflow integers.
        return bool(np.all(values[1:] > values[:-1]))

    def _is_evenly_spaced(self) -> bool:
        """Whether every step of the index is equal.

        Call only on sorted data, so every step is positive. Steps of a float
        index may differ from the median step by `FLOAT_TOLERANCE`. Datetime,
        timedelta, period and integer steps are compared as integers, never
        converted to float, so they stay exact above 2**53.
        """
        index = self.frame.index
        if len(index) < 2:
            return True
        if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
            values = index.asi8
        else:
            values = index.to_numpy()
        steps = np.diff(values)
        if index.dtype.kind == "f":
            median = np.median(steps)
            return bool(np.all(np.abs(steps - median) <= FLOAT_TOLERANCE * median))
        return bool(np.all(steps == steps[0]))


class SortedData(SeriesData):
    """Data whose index is strictly increasing: no duplicates, no NaN or NaT."""


class EvenlySpacedData(SortedData):
    """Sorted data whose index steps are all equal (see `FLOAT_TOLERANCE`)."""


def categorize(frame: pd.DataFrame) -> SeriesData:
    """Return `frame` wrapped in the most specific category it satisfies.

    Each property is checked at most once, from general to specific.

    Raises
    ------
    UnsupportedIndexError
        If the index is not a datetime, timedelta, period or numeric index.
    """
    data = SeriesData(frame)
    if not data._has_supported_index():
        raise UnsupportedIndexError(
            "tsod requires a DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric index. "
            f"Got {type(frame.index).__name__} with dtype {frame.index.dtype} instead."
        )
    if not data._is_sorted():
        return data
    if not data._is_evenly_spaced():
        return SortedData(frame)
    return EvenlySpacedData(frame)
