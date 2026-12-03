from abc import ABC, abstractmethod
import functools
import typing
from typing import Union, overload
from typing_extensions import Self

from pathlib import Path
import joblib

import pandas as pd

from .custom_exceptions import (
    UnevenSpacingError,
    UnsortedIndexError,
    WrongInputDataTypeError,
)
from .data import SeriesData, SortedData, categorize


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


@functools.lru_cache(maxsize=None)
def _accepted_data_type(method) -> type[SeriesData]:
    """The `SeriesData` category a `_fit`/`_detect` method declares for `data`.

    A missing hint, a hint that is not a category (e.g. ``pd.Series``) or a hint
    that cannot be resolved all count as `SeriesData`: any supported index, in
    any order.
    """
    try:
        hint = typing.get_type_hints(method).get("data")
    except NameError:
        return SeriesData
    if isinstance(hint, type) and issubclass(hint, SeriesData):
        return hint
    return SeriesData


def _resample_hint(index: pd.Index) -> str:
    """Suggest how to make `index` evenly spaced, using its median step."""
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        step = pd.Timedelta(index.to_series().diff().median())
        if step > pd.Timedelta(0):
            freq = pd.tseries.frequencies.to_offset(step).freqstr
            return f'e.g. with data.resample("{freq}").mean()'
        return 'e.g. with data.resample("10min").mean()'
    return "e.g. by interpolating onto an evenly spaced index"


class Detector(ABC):
    """Base class for detectors.

    Subclasses implement `_detect()` and optionally `_fit()`, and declare the
    data they need with the type hint of `data`: `SeriesData`, `SortedData` or
    `EvenlySpacedData` (see `tsod.data`). Without a hint, `SeriesData` is
    assumed. `fit()` and `detect()` categorize the input, check it against that
    hint and pass the category object on: read the pandas data from
    `data.frame`, or `data.series` for the single column given to `_fit()`.
    They raise `UnsortedIndexError` for unsorted data when sorted data is
    required, and `UnevenSpacingError` for unevenly spaced data when evenly
    spaced data is required.
    """

    def fit(self, data: Union[pd.Series, pd.DataFrame]) -> Self:
        """Set detector parameters based on data.

        Parameters
        ----------
        data: pd.Series or pd.DataFrame
            Normal (non-anomalous) time series data for training.
            If DataFrame, must contain exactly one column
        Returns
        -------
        Self
        """
        df = self.validate(data)

        if df.empty:
            raise ValueError("Input data cannot be empty")
        if df.shape[1] != 1:
            raise ValueError("Input DataFrame must contain exactly one column.")

        self._fit(self._prepare(df, "_fit"))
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
            Time series with bools, True == anomaly.
        """
        series_as_input = isinstance(data, pd.Series)
        data_as_dataframe = self.validate(data)

        pred = self._detect(self._prepare(data_as_dataframe, "_detect"))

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

    def _prepare(self, df: pd.DataFrame, method_name: str) -> SeriesData:
        """Categorize `df` and check it against what `method_name` accepts."""
        data = categorize(df)
        accepted = _accepted_data_type(getattr(type(self), method_name))
        if isinstance(data, accepted):
            return data
        if issubclass(accepted, SortedData) and not isinstance(data, SortedData):
            raise UnsortedIndexError(
                f"{type(self).__name__} requires an index sorted in increasing "
                "order. Sort the data first, e.g. with data.sort_index()."
            )
        # Only remaining case: evenly spaced data required, sorted data given.
        raise UnevenSpacingError(
            f"{type(self).__name__} counts data points and requires evenly "
            "spaced data, but the index steps differ. Resample the data to a "
            f"fixed step first, {_resample_hint(df.index)}. Resampling leaves "
            "NaN where samples are missing."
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
