"""Data categories passed from `Detector` to `_fit()` and `_detect()`.

`Detector.fit()` and `Detector.detect()` sort the input into the most specific
category with `categorize()`. Each detector declares the category it needs in
its class attribute `requires`, and the base class checks the data against it.

Categories form a hierarchy, so data of a more specific category is valid
wherever a more general one is accepted::

    SeriesData                any index, in any order
    └── IndexedData           datetime, timedelta, period or numeric index
        └── SortedData        index strictly increasing (no duplicates, no NaN)
            └── EvenlySpacedData  steps between index values are equal

Construct these classes only through `categorize()`, which checks the
properties each category promises. The classes are frozen, so `frame` cannot
be replaced, but pandas lets you change the frame in place: do not, or the
category (and the steps `SortedData` caches) no longer describes the data.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd


def _is_time_index(index: pd.Index) -> bool:
    return isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex))


@dataclass(frozen=True, eq=False)
class SeriesData:
    """Data with any index, in any order: only the values carry meaning."""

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
            values = index.astype("int64").to_numpy()
        else:
            values = index.to_numpy()
        # Compare neighbours rather than np.diff, which can overflow integers.
        return bool(np.all(values[1:] > values[:-1]))


class IndexedData(SeriesData):
    """Data with a datetime, timedelta, period or numeric index, in any order."""


class SortedData(IndexedData):
    """Data whose index is strictly increasing: no duplicates, no NaN or NaT."""

    @cached_property
    def _steps(self) -> tuple[np.ndarray, float]:
        """The index steps, and how much two equal steps may differ.

        Time and integer steps stay integers, exact also above 2**53:
        tolerance 0. A float value is off by at most 1/2 ULP of the largest
        value M, and the subtraction adds at most 1 ULP of M, so two steps
        that are equal on paper (0.1) differ by at most 4 ULP of M: the float
        format sets the tolerance.
        """
        index = self.frame.index
        values = index.astype("int64") if _is_time_index(index) else index
        steps = np.diff(values.to_numpy())
        if steps.dtype.kind != "f" or len(index) == 0:
            return steps, 0.0
        largest = max(abs(values[0]), abs(values[-1]))  # sorted, so at an end
        return steps, 4 * float(np.spacing(largest))

    def is_evenly_spaced(self) -> bool:
        """Whether every index step is equal, up to float rounding.

        A DatetimeIndex with `freq` set is also evenly spaced: each step is
        one period, such as a month. tsod never infers `freq`.
        """
        if isinstance(self.frame.index, pd.DatetimeIndex) and self.frame.index.freq:
            return True
        steps, tolerance = self._steps
        return bool(np.all(np.abs(steps - steps[:1]) <= tolerance))


class EvenlySpacedData(SortedData):
    """Sorted data whose index steps are all equal (float steps up to rounding).

    A DatetimeIndex with a frequency set also counts: its steps are equal
    periods of that frequency, such as months, not equal durations.
    """


def categorize(frame: pd.DataFrame) -> SeriesData:
    """Return `frame` wrapped in the most specific category it satisfies.

    Each property is checked at most once, from general to specific.
    """
    data = SeriesData(frame)
    if not data._has_supported_index():
        return data
    if not data._is_sorted():
        return IndexedData(frame)
    data = SortedData(frame)
    if not data.is_evenly_spaced():
        return data
    return EvenlySpacedData(frame)
