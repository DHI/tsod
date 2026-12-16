from abc import ABC, abstractmethod
from typing import ClassVar, Union, overload
from typing_extensions import Self

from pathlib import Path
import joblib

import numpy as np
import pandas as pd

from .custom_exceptions import (
    DuplicateIndexError,
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
    WrongInputDataTypeError,
)
from .data import (
    EvenlySpacedData,
    IndexedData,
    SeriesData,
    SortedData,
    categorize,
)


def load(path: Union[str, Path]):
    """Load a saved model from disk saved with `Detector.save`

    Parameters
    ----------
    path : str or Path
        File-like object to load detector from.

    Returns
    -------
    Detector
        The loaded detector instance.
    """

    return joblib.load(path)


_TIME_UNITS = (
    ("D", 86_400 * 10**9),
    ("h", 3_600 * 10**9),
    ("min", 60 * 10**9),
    ("s", 10**9),
    ("ms", 10**6),
    ("us", 10**3),
    ("ns", 1),
)
"""Units to name a time step in, largest first, with their size in nanoseconds."""


def _format_step(index: pd.Index, i: int) -> str:
    """The step from `index[i]` to `index[i + 1]`: "10min", "2h" or "10".

    A time step is the time that passes, also across a DST change, in the
    largest unit it is a whole number of. A period step counts the base unit
    of the frequency (hours for "2h", months for "M").
    """
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        values = index.as_unit("ns").astype("int64").to_numpy()
        ns = int(values[i + 1] - values[i])
        unit, size = next((u, s) for u, s in _TIME_UNITS if ns % s == 0)
        return f"{ns // size}{unit}"
    if isinstance(index, pd.PeriodIndex):
        ordinals = index.astype("int64").to_numpy()
        return f"{ordinals[i + 1] - ordinals[i]}{index.freqstr.lstrip('0123456789')}"
    return f"{index[i + 1] - index[i]:g}"


def _uneven_steps(data: SortedData) -> str:
    """Describe which index steps of unevenly spaced `data` differ."""
    index = data.frame.index
    steps, tolerance = data._steps
    # Group equal steps (up to rounding) and take the largest group; on a
    # tie, the group of smaller steps.
    ordered = np.sort(steps)
    groups = np.split(ordered, np.flatnonzero(np.diff(ordered) > tolerance) + 1)
    common = max(groups, key=len)[0]
    equal = np.abs(steps - common) <= tolerance
    differ = np.flatnonzero(~equal)
    first = int(differ[0])
    verb = "differs" if len(differ) == 1 else "differ"
    common_at = int(np.argmax(equal))
    return (
        f"{len(differ)} of {len(steps)} index steps {verb} from the most common "
        f"step ({_format_step(index, common_at)}). The first is between "
        f"{index[first]} and {index[first + 1]}."
    )


def require_consecutive_finite(detector: "Detector", series: pd.Series, n: int) -> None:
    """Raise ValueError unless `series` has `n` consecutive finite values.

    For `Detector._check_fit_data`: a detector whose `_fit()` learns from runs
    of neighbouring values (differences, rolling windows) needs at least one
    run of `n` values that are neither NaN nor infinite.

    Parameters
    ----------
    detector : Detector
        The detector being fitted, named in the message.
    series : pd.Series
        The data to fit on.
    n : int
        Consecutive finite values one learned value needs, at least 1.

    Raises
    ------
    ValueError
        If `series` has no run of `n` consecutive finite values.
    """
    finite = pd.Series(np.isfinite(series.to_numpy(dtype=float, na_value=np.nan)))
    if (finite.rolling(n).sum() == n).any():
        return
    needs = "1 finite value" if n == 1 else f"{n} consecutive finite values"
    points = "point" if len(series) == 1 else "points"
    raise ValueError(
        f"{type(detector).__name__}.fit() needs at least {needs}; "
        f"got {len(series)} {points}, {finite.sum()} finite."
    )


class Detector(ABC):
    """Base class for detectors.

    Subclasses implement `_detect()` and optionally `_fit()`, and declare the
    data they need in the class attribute `requires`: `SeriesData` (any
    index), `IndexedData` (the default), `SortedData` or `EvenlySpacedData`
    (see `tsod.data`). `fit()` and `detect()` categorize the input, check it
    against `requires` and pass the category object on: read the pandas data
    from `data.frame`, or `data.series` for the single column given to
    `_fit()`. They raise `UnsupportedIndexError` when indexed data is required
    and the index is not a datetime, timedelta, period or numeric index,
    `UnsortedIndexError` (unsorted index, or NaN/NaT in it) or
    `DuplicateIndexError` when sorted data is required, and
    `UnevenSpacingError` for unevenly spaced data when evenly spaced data is
    required.
    """

    requires: ClassVar[type[SeriesData]] = IndexedData
    """The data category `_fit()` and `_detect()` need."""

    def _check_fit_data(self, data: SeriesData) -> None:
        """Raise ValueError if `data` is too little for `_fit()` to learn from.

        `fit()` calls this after checking `data` against `requires` and before
        `_fit()`. The default checks nothing. Detectors that learn a threshold
        override it, typically calling `require_consecutive_finite`.

        Parameters
        ----------
        data : SeriesData
            The data passed to `_fit()`; read the values from `data.series`.
        """

    def fit(self, data: Union[pd.Series, pd.DataFrame]) -> Self:
        """Set detector parameters based on data.

        Parameters
        ----------
        data: pd.Series or pd.DataFrame
            Normal (non-anomalous) time series data for training.
            If DataFrame, must contain exactly one column.
        Returns
        -------
        Self
        """
        df = self.validate(data)

        if df.empty:
            raise ValueError("Input data cannot be empty")
        if df.shape[1] != 1:
            raise ValueError("Input DataFrame must contain exactly one column.")

        prepared = self._prepare(df)
        self._check_fit_data(prepared)
        self._fit(prepared)
        return self

    def _fit(self, data: SeriesData):
        # Default implementation is a NoOp
        return self

    @overload
    def detect(self, data: pd.Series) -> pd.Series: ...

    @overload
    def detect(self, data: pd.DataFrame) -> pd.DataFrame: ...

    def detect(
        self, data: Union[pd.Series, pd.DataFrame]
    ) -> Union[pd.Series, pd.DataFrame]:
        """Detect anomalies

        Parameters
        ----------
        data: pd.Series or pd.DataFrame
            Time series data with possible anomalies

        Returns
        -------
        pd.Series or pd.DataFrame
            Bools of the same type and shape as `data`, True == anomaly.
        """
        series_as_input = isinstance(data, pd.Series)
        data_as_dataframe = self.validate(data)

        pred = self._detect(self._prepare(data_as_dataframe))

        if series_as_input:
            return pred.iloc[:, 0]

        return pred

    @abstractmethod
    def _detect(self, data: SeriesData) -> pd.DataFrame:
        """Detect anomalies"""
        pass

    def validate(self, data: Union[pd.Series, pd.DataFrame]) -> pd.DataFrame:
        """Check that input data is in correct format and possibly adjust.

        Parameters
        ----------
        data : pd.Series or pd.DataFrame
            Input data to validate.

        Returns
        -------
        pd.DataFrame
            Validated data.

        Raises
        ------
        WrongInputDataTypeError
            If data is not a pd.Series or pd.DataFrame.
        """
        # Check type
        if isinstance(data, pd.Series):
            df = data.to_frame()
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            raise WrongInputDataTypeError()

        # Check unique column names
        if not df.columns.is_unique:
            raise ValueError("DataFrame columns names must be unique.")

        return df

    def _prepare(self, df: pd.DataFrame) -> SeriesData:
        """Categorize `df` and check it against `requires`."""
        data = categorize(df)
        if isinstance(data, self.requires):
            return data
        if not isinstance(data, IndexedData):
            raise self._unsupported_index_error(df.index)
        if issubclass(self.requires, SortedData) and not isinstance(data, SortedData):
            raise self._unsorted_error(df.index)
        # Only remaining case: evenly spaced data required, sorted data given.
        assert isinstance(data, SortedData)
        raise UnevenSpacingError(
            f"{type(self).__name__} counts data points and requires evenly "
            f"spaced data, but {_uneven_steps(data)} Make the steps equal "
            "first, e.g. with resample() or reindex()."
        )

    def _unsupported_index_error(self, index: pd.Index) -> UnsupportedIndexError:
        """Explain that `index` is not a datetime, timedelta, period or numeric index."""
        message = (
            f"{type(self).__name__} requires a DatetimeIndex, TimedeltaIndex, "
            f"PeriodIndex or numeric index. Got {type(index).__name__} with dtype "
            f"{index.dtype} instead. Convert date strings first, e.g. with "
            "data.set_axis(pd.to_datetime(data.index))."
        )
        if issubclass(self.requires, EvenlySpacedData):
            message += (
                " To treat the rows as evenly spaced steps, replace the index "
                "with a RangeIndex, e.g. data.reset_index(drop=True)."
            )
        return UnsupportedIndexError(message)

    def _unsorted_error(self, index: pd.Index) -> ValueError:
        """Explain why `index` is not strictly increasing."""
        name = type(self).__name__
        if index.hasnans:
            return UnsortedIndexError(
                f"{name} requires an index without missing values, but it holds "
                "NaN or NaT. Drop those rows first, e.g. with "
                "data[data.index.notna()]."
            )
        if index.is_monotonic_increasing:
            return DuplicateIndexError(
                f"{name} requires unique index values, but some occur more than "
                "once. Combine them first, e.g. with data.groupby(level=0).mean()."
            )
        return UnsortedIndexError(
            f"{name} requires an index sorted in increasing order. Sort the "
            "data first, e.g. with data.sort_index()."
        )

    def __str__(self):
        return f"{self.__class__.__name__}"

    def save(self, path: Union[str, Path]) -> None:
        """Save a detector for later use.

        Parameters
        ----------
        path : str or Path
            File path to save the detector to.
        """

        joblib.dump(self, path)
