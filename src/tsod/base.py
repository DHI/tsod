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
from .data import EvenlySpacedData, IndexedData, SeriesData, SortedData, categorize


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


def _resample_hint(index: pd.Index) -> str:
    """Suggest how to make `index` evenly spaced, using its median step."""
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        # Only called for sorted data, so every step is positive.
        step = pd.Timedelta(index.to_series().diff().median())
        freq = pd.tseries.frequencies.to_offset(step).freqstr
        return f'e.g. with data.resample("{freq}").mean()'
    if isinstance(index, pd.PeriodIndex):
        # Uneven only when periods are missing; resampling at the period fills them.
        return f'e.g. with data.resample("{index.freqstr}").mean()'
    return "e.g. by interpolating onto an evenly spaced index"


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

    def fit(self, data: Union[pd.Series, pd.DataFrame, np.ndarray]) -> Self:
        """Set detector parameters based on data.

        Parameters
        ----------
        data: pd.Series, pd.DataFrame or 1-D np.ndarray
            Normal (non-anomalous) time series data for training.
            If DataFrame, must contain exactly one column. An array counts as
            evenly spaced steps, like a Series with a RangeIndex.
        Returns
        -------
        Self
        """
        df = self.validate(data)

        if df.empty:
            raise ValueError("Input data cannot be empty")
        if df.shape[1] != 1:
            raise ValueError("Input DataFrame must contain exactly one column.")

        self._fit(self._prepare(df))
        return self

    def _fit(self, data: SeriesData):
        # Default implementation is a NoOp
        return self

    @overload
    def detect(self, data: pd.Series) -> pd.Series: ...

    @overload
    def detect(self, data: pd.DataFrame) -> pd.DataFrame: ...

    @overload
    def detect(self, data: np.ndarray) -> np.ndarray: ...

    def detect(
        self, data: Union[pd.Series, pd.DataFrame, np.ndarray]
    ) -> Union[pd.Series, pd.DataFrame, np.ndarray]:
        """Detect anomalies

        Parameters
        ----------
        data: pd.Series, pd.DataFrame or 1-D np.ndarray
            Time series data with possible anomalies. An array counts as
            evenly spaced steps, like a Series with a RangeIndex.

        Returns
        -------
        pd.Series, pd.DataFrame or np.ndarray
            Bools of the same type and shape as `data`, True == anomaly.
        """
        data_as_dataframe = self.validate(data)

        pred = self._detect(self._prepare(data_as_dataframe))

        if isinstance(data, np.ndarray):
            return pred.iloc[:, 0].to_numpy(dtype=bool)
        if isinstance(data, pd.Series):
            return pred.iloc[:, 0]

        return pred

    @abstractmethod
    def _detect(self, data: SeriesData) -> pd.DataFrame:
        """Detect anomalies"""
        pass

    def validate(
        self, data: Union[pd.Series, pd.DataFrame, np.ndarray]
    ) -> pd.DataFrame:
        """Check that input data is in correct format and possibly adjust.

        Parameters
        ----------
        data : pd.Series, pd.DataFrame or 1-D np.ndarray
            Input data to validate. An array gets a RangeIndex.

        Returns
        -------
        pd.DataFrame
            Validated data.

        Raises
        ------
        WrongInputDataTypeError
            If data is not a pd.Series, pd.DataFrame or np.ndarray.
        ValueError
            If data is an array with more than one dimension.
        """
        # Check type
        if isinstance(data, np.ndarray):
            if data.ndim != 1:
                raise ValueError(
                    f"Input array must be 1-D, got {data.ndim} dimensions. "
                    "Pass a pd.DataFrame for several columns."
                )
            df = pd.Series(data).to_frame()
        elif isinstance(data, pd.Series):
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
        raise UnevenSpacingError(
            f"{type(self).__name__} counts data points and requires evenly "
            "spaced data, but the index steps differ. Resample the data to a "
            f"fixed step first, {_resample_hint(df.index)}. Resampling leaves "
            "NaN where samples are missing."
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
                " To treat the rows as evenly spaced steps, pass the values "
                "only, e.g. data.to_numpy()."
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
