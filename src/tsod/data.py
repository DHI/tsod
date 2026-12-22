"""Data categories passed from `Detector` to `_fit()` and `_detect()`.

`Detector.fit()` and `Detector.detect()` sort the input into the most specific
category with `categorize()`. Each detector declares the category it needs in
its class attribute `requires`, and the base class checks the data against it.

Categories form a hierarchy, so data of a more specific category is valid
wherever a more general one is accepted::

    SeriesData                any index, in any order
    └── IndexedData           datetime, timedelta, period or numeric index
        └── SortedData        index strictly increasing (no duplicates, no NaN)
            └── EvenlySpacedData  steps between index values are equal,
                                  or a DatetimeIndex with `freq` set

`SortedData.index_steps` gives the steps between index values, in one unit
per kind of index (see its docstring); detectors that look at the index use
it, so every detector reads steps the same way.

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
        if _is_time_index(index):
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
    def index_steps(self) -> np.ndarray:
        """The steps between consecutive index values, one fewer than values.

        Detectors read steps from here, never from the index directly, so all
        use the same unit.

        All positive, as the index is strictly increasing. The unit depends on
        the index:

        - DatetimeIndex, TimedeltaIndex: `timedelta64` in the resolution of
          the index (ns for most indexes), the time that passes, also across a
          DST change and when a calendar frequency is set on the index (28 to
          31 days for monthly timestamps). Divide by `np.timedelta64(1, "s")`
          for seconds.
        - PeriodIndex: `int64`, the number of base units of the frequency:
          1 per month for monthly periods, 2 for "2h" periods (base unit
          hour). Every month counts as one step, whatever its length.
        - Numeric index: the dtype of the index, in index units.

        Time, period and integer steps are exact, also above 2**53. Float
        steps carry rounding, so two steps that are equal on paper may differ
        slightly; `is_evenly_spaced()` allows for that.

        Evenly spaced data can have unequal steps: a DatetimeIndex with a
        calendar `freq` such as "MS" is evenly spaced, and its steps are 28
        to 31 days.
        """
        index = self.frame.index
        if isinstance(index, pd.PeriodIndex):
            return np.diff(index.astype("int64").to_numpy())  # ordinals, exact
        if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            ints = np.diff(index.astype("int64").to_numpy())  # exact
            return ints.view(f"m8[{index.unit}]")
        return np.diff(index.to_numpy())

    @cached_property
    def _step_tolerance(self):
        """How much two equal steps may differ, in the unit of `index_steps`.

        Zero for time, period and integer steps, which are exact. A float
        value is off by at most 1/2 ULP of the largest value M, and the
        subtraction adds at most 1 ULP of M, so two steps that are equal on
        paper (0.1) differ by at most 4 ULP of M: the float format sets the
        tolerance.
        """
        steps = self.index_steps
        if steps.dtype.kind != "f" or len(steps) == 0:
            return np.zeros((), steps.dtype)[()]  # 0, or timedelta64(0)
        index = self.frame.index
        largest = max(abs(index[0]), abs(index[-1]))  # sorted, so at an end
        return 4 * float(np.spacing(largest))

    def is_evenly_spaced(self) -> bool:
        """Whether every index step is equal, up to float rounding.

        A DatetimeIndex with `freq` set is also evenly spaced: each step is
        one period of the frequency, such as a month. pandas checks that
        `freq` matches the index; tsod never infers it.
        """
        index = self.frame.index
        if isinstance(index, pd.DatetimeIndex) and index.freq is not None:
            return True
        steps, tolerance = self.index_steps, self._step_tolerance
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
