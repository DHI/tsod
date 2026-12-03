"""Data categories passed from `Detector` to `_fit()` and `_detect()`.

`Detector.fit()` and `Detector.detect()` sort the input into the most specific
category with `categorize()`. Each detector declares the category it needs in
the type hint of the `data` argument of `_fit()` and `_detect()`; the base
class reads that hint and checks the data against it.

Categories form a hierarchy, so data of a more specific category is valid
wherever a more general one is accepted::

    SeriesData            datetime, timedelta or numeric index
    └── SortedData        index sorted in increasing order
        └── EvenlySpacedData  steps between index values are equal

Construct these classes only through `categorize()`, which checks the
properties each category promises.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .custom_exceptions import UnsupportedIndexError

FLOAT_TOLERANCE = 1e-9
"""Relative tolerance for a float index to count as evenly spaced.

Evenly spaced means every step is exactly equal. A float index built as
``np.arange(0, 10, 0.1)`` still has steps that differ in the last digits, so a
float index only has to lie within this tolerance of an exact grid. Datetime,
timedelta and integer indexes have to match exactly."""


def _is_time_index(index: pd.Index) -> bool:
    return isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex))


@dataclass(frozen=True, eq=False)
class SeriesData:
    """Data with a datetime, timedelta or numeric index, in any order."""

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
        """Whether the index is datetime, timedelta or numeric."""
        index = self.frame.index
        if _is_time_index(index):
            return True
        return pd.api.types.is_numeric_dtype(
            index.dtype
        ) and not pd.api.types.is_bool_dtype(index.dtype)

    def _is_sorted(self) -> bool:
        """Whether the index is sorted in increasing order."""
        return self.frame.index.is_monotonic_increasing

    def _is_evenly_spaced(self) -> bool:
        """Whether every step of the index is equal and non-zero.

        A float index may deviate from an exact grid by `FLOAT_TOLERANCE`.
        Checks spacing only, not order: a decreasing index with equal steps is
        evenly spaced.
        """
        index = self.frame.index
        if len(index) < 3:
            return True
        if index.dtype.kind == "f":
            values = index.to_numpy()
            step = (values[-1] - values[0]) / (len(values) - 1)
            grid = values[0] + step * np.arange(len(values))
            return bool(step != 0) and bool(
                np.allclose(
                    values,
                    grid,
                    rtol=FLOAT_TOLERANCE,
                    atol=FLOAT_TOLERANCE * abs(step),
                )
            )
        if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            values = index.asi8
        else:
            values = index.to_numpy()
        steps = np.diff(values)
        return bool(steps[0] != 0) and bool(np.all(steps == steps[0]))


class SortedData(SeriesData):
    """Data whose index is sorted in increasing order (duplicates allowed)."""


class EvenlySpacedData(SortedData):
    """Sorted data whose index steps are all equal (see `FLOAT_TOLERANCE`)."""


def categorize(frame: pd.DataFrame) -> SeriesData:
    """Return `frame` wrapped in the most specific category it satisfies.

    Each property is checked at most once, from general to specific.

    Raises
    ------
    UnsupportedIndexError
        If the index is not a datetime, timedelta or numeric index.
    """
    data = SeriesData(frame)
    if not data._has_supported_index():
        raise UnsupportedIndexError(
            "tsod requires a DatetimeIndex, TimedeltaIndex or numeric index. "
            f"Got {type(frame.index).__name__} with dtype {frame.index.dtype} instead."
        )
    if not data._is_sorted():
        return data
    if not data._is_evenly_spaced():
        return SortedData(frame)
    return EvenlySpacedData(frame)
