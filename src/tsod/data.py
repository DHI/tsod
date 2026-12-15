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
properties each category promises.
"""

from dataclasses import dataclass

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

    def _is_evenly_spaced(self) -> bool:
        """Whether every step of the index is equal, up to float rounding."""
        index = self.frame.index
        if len(index) < 2:
            return True
        steps, rounding = index_steps(index)
        return bool(np.all(steps_equal(steps, steps[0], rounding)))


def index_steps(index: pd.Index) -> tuple[np.ndarray, float]:
    """The steps of a sorted `index`, and how far two equal steps may differ.

    Datetime, timedelta, period and integer steps are integers, never
    converted to float, so they are exact (also above 2**53) and may not
    differ at all.

    Float values are rounded to the nearest float, so steps that are equal
    on paper (0.1) can differ in the last bits. Each value is off by at most
    half an ULP (unit in the last place) of the largest value M, and the
    subtraction rounds by at most one ULP of M, so each step is off by at
    most 2 ULP of M, and two equal steps differ by at most 4 ULP of M.
    That bound follows from the float format: it is not a tuning parameter.
    """
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex, pd.PeriodIndex)):
        values = index.astype("int64").to_numpy()
    else:
        values = index.to_numpy()
    steps = np.diff(values)
    if values.dtype.kind != "f":
        return steps, 0.0
    largest = max(abs(values[0]), abs(values[-1]))  # sorted, so at an end
    return steps, 4 * float(np.spacing(largest))


def steps_equal(steps: np.ndarray, reference, rounding: float) -> np.ndarray:
    """Which `steps` equal `reference`, up to `rounding` (see `index_steps`)."""
    if rounding == 0:
        return steps == reference  # integers: exact, and no overflow
    return np.abs(steps - reference) <= rounding


class IndexedData(SeriesData):
    """Data with a datetime, timedelta, period or numeric index, in any order."""


class SortedData(IndexedData):
    """Data whose index is strictly increasing: no duplicates, no NaN or NaT."""


class EvenlySpacedData(SortedData):
    """Sorted data whose index steps are all equal (float steps up to rounding)."""


def categorize(frame: pd.DataFrame) -> SeriesData:
    """Return `frame` wrapped in the most specific category it satisfies.

    Each property is checked at most once, from general to specific.
    """
    data = SeriesData(frame)
    if not data._has_supported_index():
        return data
    if not data._is_sorted():
        return IndexedData(frame)
    if not data._is_evenly_spaced():
        return SortedData(frame)
    return EvenlySpacedData(frame)
