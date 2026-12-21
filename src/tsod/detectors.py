"""Simple univariate anomaly detectors"""

from collections.abc import Sequence
from typing import cast
import pandas as pd
import numpy as np

from .base import Detector
from .data import EvenlySpacedData, SeriesData, SortedData
from .fit_requirements import ConsecutiveFinite


def _gradient(data: SeriesData, periods: int = 1) -> pd.DataFrame:
    """Rate of change per unit of the index.

    Per second for a DatetimeIndex or TimedeltaIndex, per base unit of the
    frequency for a PeriodIndex (per month for monthly periods, per hour for
    "2h"), per index unit for a numeric index (per step for the default
    RangeIndex).

    `data` must be `SortedData`, so every step between index values is
    positive. Detectors that call this set `requires = SortedData`.
    """
    if not isinstance(data, SortedData):
        raise TypeError(
            f"_gradient requires SortedData, got {type(data).__name__}. Set "
            "requires = SortedData on the detector."
        )

    df = data.frame
    index = df.index
    if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
        dt = index.to_series().diff(periods).dt.total_seconds()
    elif isinstance(index, pd.PeriodIndex):
        # Ordinals count the frequency's base unit: hours for "2h" periods.
        dt = (
            pd.Series(index.astype("int64").to_numpy(), index=index)
            .diff(periods)
            .astype(float)
        )
    else:  # numeric, guaranteed by SortedData
        dt = index.to_series().diff(periods).astype(float)

    # Backward differences (periods < 0) have negative steps; flip them so
    # the gradient keeps its sign.
    dt = dt * np.sign(periods)

    # Broadcast division with dataframe correctly
    return df.diff(periods=periods).div(dt.to_numpy(), axis=0)


class CombinedDetector(Detector, Sequence):
    """Combine detectors.

    It is possible to combine several anomaly detection strategies into a combined detector.
    Anomalies are detected if ANY of the constituent detectors flags an anomaly (OR logic).

    Parameters
    ----------
    detectors : list of Detector
        List of detector instances to combine.

    Examples
    --------
    >>> normal_data = pd.Series(np.random.normal(size=100))
    >>> abnormal_data = pd.Series(np.random.normal(size=100))
    >>> abnormal_data[[2, 6, 15, 57, 60, 73]] = 5

    >>> anomaly_detector = CombinedDetector([RangeDetector(), DiffDetector()])
    >>> anomaly_detector.fit(normal_data)
    >>> detected_anomalies = anomaly_detector.detect(abnormal_data)
    """

    # Each detector checks the data against its own `requires`.
    requires = SeriesData

    def __init__(self, detectors: list[Detector]):
        super().__init__()

        for detector in detectors:
            if not isinstance(detector, Detector):
                raise ValueError(
                    f"""{detector} is not a Detector.
                     Did you forget to create an instance, e.g. ConstantValueDetector()?"""
                )

        self._detectors: list[Detector] = detectors

    def _fit(self, data: SeriesData):
        for detector in self._detectors:
            detector.fit(data.frame)
        return self

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        # Each detector checks the data against its own requirements.
        # NaN handling: True | NaN -> True, False | NaN -> NaN
        result = self._detectors[0].detect(data.frame)
        for detector in self._detectors[1:]:
            result = result | detector.detect(data.frame)
        return result

    def __getitem__(self, index):
        return self._detectors[index]

    def __len__(self):
        return len(self._detectors)


class RangeDetector(Detector):
    """Detect values outside range.

    Parameters
    ----------
    min_value : float, default=-np.inf
        Minimum value threshold.
    max_value : float, default=np.inf
        Maximum value threshold.
    quantiles : list of float, optional
        Quantiles to use for determining min and max during fit.
        Default is [0.0, 1.0], which corresponds to absolute min and max values.
        Use values like [0.001, 0.999] to exclude extreme outliers.

    Examples
    --------
    >>> normal_data = pd.Series(np.random.normal(size=100))
    >>> abnormal_data = pd.Series(np.random.normal(size=100))
    >>> abnormal_data[[2, 6, 15, 57, 60, 73]] = 5
    >>> normal_data_with_some_outliers = pd.Series(np.random.normal(size=100))
    >>> normal_data_with_some_outliers[[12, 13, 20, 90]] = 7

    >>> detector = RangeDetector(min_value=0.0, max_value=2.0)
    >>> anomalies = detector.detect(abnormal_data)

    >>> detector = RangeDetector()
    >>> detector.fit(normal_data) # min, max inferred from normal data
    >>> anomalies = detector.detect(abnormal_data)

    >>> detector = RangeDetector(quantiles=[0.001,0.999])
    >>> detector.fit(normal_data_with_some_outliers)
    >>> anomalies = detector.detect(abnormal_data)
    """

    # Looks at each value on its own, so any index and any order will do.
    requires = SeriesData

    def __init__(
        self,
        min_value: float = -np.inf,
        max_value: float = np.inf,
        quantiles: list[float] | None = None,
    ):
        super().__init__()

        if min_value is not None and max_value is not None and min_value > max_value:
            raise ValueError(
                f"min_value must not be above max_value, got {min_value} > {max_value}"
            )
        self._min: float = min_value
        self._max: float = max_value
        self._quantiles: list[float]

        if quantiles is None:
            self._quantiles = [0.0, 1.0]
        else:
            if len(quantiles) == 0 or not all(0.0 <= q <= 1.0 for q in quantiles):
                raise ValueError(
                    f"quantiles must be nonempty and between 0 and 1, got {quantiles}"
                )
            self._quantiles = quantiles

    @property
    def fit_requirement(self) -> ConsecutiveFinite:
        return ConsecutiveFinite(1)

    def _fit(self, data: SeriesData):
        quantiles = np.nanquantile(data.series, self._quantiles)
        self._min = quantiles.min()
        self._max = quantiles.max()

        assert self._max >= self._min
        return self

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        """Detect anomalies outside range"""
        df = data.frame

        if self._max is None:
            return df < self._min

        if self._min is None:
            return df > self._max

        return (df < self._min) | (df > self._max)

    def __str__(self):
        return f"{self.__class__.__name__}(min: {self._min:.1e}, max: {self._max:.1e})"


class DiffDetector(Detector):
    """Detect jumps: changes between consecutive samples larger than `max_diff`.

    The change is per sample, whatever the time between the samples: use it
    for jumps in the value itself, such as a sensor offset or a step in water
    level. The steps between samples may vary, so it also suits data logged
    only when the value changes. A change across a gap counts as one jump.
    For a rate of change per unit of time, use `GradientDetector`.

    Parameters
    ----------
    max_diff : float, default=np.inf
        Maximum change threshold between consecutive points.
    direction : {'both', 'positive', 'negative'}, default='both'
        Direction of change to detect. 'positive' detects only increases,
        'negative' detects only decreases, 'both' detects changes in either direction.

    See Also
    --------
    GradientDetector : Change per unit of time instead of per sample.
    """

    # Compares neighbouring values only, so the steps between them may vary.
    requires = SortedData

    def __init__(self, max_diff: float = np.inf, direction: str = "both"):
        super().__init__()
        self._max_diff: float = max_diff

        valid_directions = ("both", "positive", "negative")
        if direction in valid_directions:
            self._direction = direction
        else:
            raise ValueError(
                f"Selected direction, '{direction}' is not a valid direction. Valid directions are: {valid_directions}"
            )

    @property
    def fit_requirement(self) -> ConsecutiveFinite:
        return ConsecutiveFinite(2)

    def _fit(self, data: SeriesData):
        data_diffs = data.series.diff()

        if self._direction == "positive":
            filtered_diffs = data_diffs[data_diffs >= 0]
        elif self._direction == "negative":
            filtered_diffs = data_diffs[data_diffs <= 0].abs()
        else:  # both
            filtered_diffs = data_diffs.abs()

        self._max_diff = filtered_diffs.max() if not filtered_diffs.empty else 0
        return self

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        diffs = data.frame.diff()
        if self._direction == "both":
            return diffs.abs() > self._max_diff
        elif self._direction == "positive":
            return diffs > self._max_diff
        else:
            return diffs < -self._max_diff

    def __str__(self):
        return (
            f"{self.__class__.__name__}({self._max_diff}, direction:{self._direction})"
        )


class RollingStandardDeviationDetector(Detector):
    """Detect large variations.

    Parameters
    ----------
    window_size : int, default=10
        Number of data points to evaluate over, at least 2.
    max_std : float, default=np.inf
        Maximum standard deviation to accept as normal.
    center : bool, default=True
        If True, set the labels at the center of the window.
    """

    requires = EvenlySpacedData

    def __init__(
        self, window_size: int = 10, max_std: float = np.inf, center: bool = True
    ):
        super().__init__()
        if window_size < 2:
            raise ValueError(f"window_size must be at least 2, got {window_size}")
        self._window_size: int = window_size
        self._max_std: float = max_std
        self._center: bool = center

    @property
    def fit_requirement(self) -> ConsecutiveFinite:
        return ConsecutiveFinite(self._window_size)

    def _fit(self, data: SeriesData):
        stds = data.series.rolling(self._window_size).std()
        self._max_std = stds.max()

        return self

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        if data.frame.empty:
            return data.frame.astype(bool)
        anomalies = (
            data.frame.rolling(self._window_size, center=self._center).std()
            > self._max_std
        )

        # anomalies = anomalies.astype(int).diff() > 0  # only take positive edges
        anomalies.iloc[0, :] = False  # first element cannot be determined by diff
        return anomalies

    def __str__(self):
        return f"{self.__class__.__name__}(window_size:{self._window_size}, max_std:{self._max_std})"


class ConstantValueDetector(Detector):
    """Detect contiguous periods of constant values within a configurable time window.

    Commonly caused by sensor failures, which get stuck at a constant level.

    Parameters
    ----------
    window_size : int, default=3
        Number of consecutive points to evaluate.
    threshold : float, default=1e-7
        Maximum variation (max - min) within window to consider constant.
    """

    # Compares neighbouring values only, so the steps between them may vary.
    requires = SortedData

    def __init__(self, window_size: int = 3, threshold: float = 1e-7):
        super().__init__()

        # Validate input
        if threshold < 0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")
        if window_size < 2:
            raise ValueError(f"window_size must be at least 2, got {window_size}")

        self._threshold = threshold
        self._window_size = window_size

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def window_size(self) -> int:
        return self._window_size

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        """Detect constant values in single column or multiple columns."""

        if data.frame.empty:
            return data.frame.astype(bool)

        # Apply detection to each column independently
        return data.frame.apply(self._detect_single_column, axis=0)

    def _detect_single_column(self, data: pd.Series) -> pd.Series:
        """Detect constant values in a single column."""
        # Early exit for windows size larger than data
        if self.window_size >= data.shape[0]:
            return pd.Series(False, index=data.index)

        # Create shifted versions for comparison
        comparisons = [
            ((data - data.shift(i)).abs() <= self.threshold)
            for i in range(1, self.window_size)
        ]
        constant_detected = pd.concat(comparisons, axis=1).all(axis=1)

        # Use convolution-like approach to expand detections
        detections = constant_detected.astype(np.int64).to_numpy()
        kernel = np.ones(self._window_size, dtype=int)

        # Convolve to set all points in the window to anomalies
        expanded_full = np.convolve(detections, kernel, mode="full")

        # Remove boundary effects and padded data from convolution
        start_idx = self._window_size - 1
        expanded = expanded_full[start_idx : start_idx + len(detections)] > 0
        return pd.Series(expanded, index=data.index, name=data.name)

    def __str__(self):
        return f"{self.__class__.__name__}(window_size: {self.window_size}, threshold: {self.threshold})"


class ConstantGradientDetector(ConstantValueDetector):
    """Detect constant gradients.

    Typically caused by linear interpolation over a long interval.

    The gradient is per second for a DatetimeIndex or TimedeltaIndex, per base
    unit of the frequency for a PeriodIndex (per hour for "2h"), and per index
    unit for a numeric index (per step for the default RangeIndex).

    Parameters
    ----------
    window_size : int, default=3
        Minimum window size to consider as anomaly.
    """

    requires = SortedData

    def __init__(self, window_size: int = 3):
        super().__init__(window_size=window_size)

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        # Gradients account for the time between points, so spacing may vary
        gradient = _gradient(data, periods=1)
        s1 = gradient.apply(self._detect_single_column, axis=0)
        gradient = _gradient(data, periods=-1)
        s2 = gradient.apply(self._detect_single_column, axis=0)
        return s1 | s2

    def __str__(self):
        return f"{self.__class__.__name__}({self._window_size})"


class GradientDetector(Detector):
    """Detect abrupt changes in time series data.

    The rate of change is per second for a DatetimeIndex or TimedeltaIndex, per
    base unit of the frequency for a PeriodIndex (per hour for "2h"), and per
    index unit for a numeric index (per step for the default RangeIndex).

    Parameters
    ----------
    max_gradient : float, default=np.inf
        Maximum rate of change, per second, period unit or index unit (see
        above).
    direction : {'both', 'positive', 'negative'}, default='both'
        Direction of change to detect. 'positive' detects only increases,
        'negative' detects only decreases, 'both' detects changes in either direction.
    """

    requires = SortedData

    def __init__(self, max_gradient: float = np.inf, direction: str = "both"):
        super().__init__()
        self._max_gradient: float = max_gradient

        valid_directions = ("both", "positive", "negative")
        if direction in valid_directions:
            self._direction = direction
        else:
            raise ValueError(
                f"""Selected direction, '{direction}' is not a valid direction.
                 Valid directions are: {valid_directions}"""
            )

    @property
    def fit_requirement(self) -> ConsecutiveFinite:
        return ConsecutiveFinite(2)

    def _fit(self, data: SeriesData):
        """Set max gradient based on data."""
        gradients = _gradient(data)

        # Filter based on direction
        if self._direction == "positive":
            filtered_gradients = gradients[gradients >= 0]
        elif self._direction == "negative":
            filtered_gradients = gradients[gradients <= 0].abs()
        else:  # both directions
            filtered_gradients = gradients.abs()

        self._max_gradient = (
            filtered_gradients.max().iloc[0] if not filtered_gradients.empty else 0
        )
        return self

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        gradient = _gradient(data)
        if self._direction == "negative":
            return gradient < -self._max_gradient
        elif self._direction == "positive":
            return gradient > self._max_gradient
        else:
            return gradient.abs() > self._max_gradient

    def __str__(self):
        return f"{self.__class__.__name__}({self._max_gradient}, direction:{self._direction})"


def _index_steps(data: SeriesData) -> np.ndarray:
    """Steps between consecutive index values: `timedelta64` for a datetime or
    timedelta index, periods for a PeriodIndex, index units otherwise."""
    index = data.frame.index
    if isinstance(index, pd.PeriodIndex):
        # Ordinals count the frequency's base unit (hours for "2h" periods);
        # divide by the multiple to count periods.
        assert index.freq is not None  # a PeriodIndex always has one
        return np.diff(index.astype("int64").to_numpy()) / index.freq.n
    # .values, not to_numpy(): a tz-aware index gives UTC datetime64, not objects
    return np.diff(np.asarray(index.values))


class GapDetector(Detector):
    """Detect gaps in the index, e.g. telemetry dropouts.

    Flags the first point after a step longer than `max_step`. Only the index
    is used, not the values. A gap at the end of the data is not flagged.

    Parameters
    ----------
    max_step : str, pd.Timedelta, int or float, optional
        Longest allowed step, in the unit of the index: a time span ("15min")
        for a datetime or timedelta index, a whole number of periods for a
        PeriodIndex, a number for a numeric index. Without it, call `fit()`.
    quantile : float, default 1.0
        Quantile of the steps that `fit()` uses as `max_step`; 1.0 is the
        largest step. Lower values ignore a gap in the training data, but
        also flag the longest normal steps.

    Notes
    -----
    `fit()` allows only steps it has seen. Fit on data that includes a 25-hour
    DST day or a leap year, if the data has them, or give `max_step`.

    Examples
    --------
    >>> detector = GapDetector(max_step="15min")
    >>> anomalies = detector.detect(data)

    >>> detector = GapDetector().fit(normal_data)  # max_step = largest step
    >>> anomalies = detector.detect(data)
    """

    # Steps between neighbours are only meaningful in increasing order.
    requires = SortedData

    def __init__(
        self,
        max_step: str | pd.Timedelta | float | None = None,
        quantile: float = 1.0,
    ):
        super().__init__()
        if not 0.0 < quantile <= 1.0:
            raise ValueError(f"quantile must be above 0 and at most 1, got {quantile}")
        self._quantile = float(quantile)
        self._max_step: pd.Timedelta | float | None = self._validate_max_step(max_step)

    @staticmethod
    def _validate_max_step(max_step) -> pd.Timedelta | float | None:
        if max_step is None:
            return None
        if isinstance(max_step, str) and not any(c.isalpha() for c in max_step):
            raise TypeError(f"max_step={max_step!r} has no unit.")  # pandas: 2 ns
        # np.timedelta64 subclasses np.integer, but is a time span.
        if isinstance(max_step, (int, float, np.number)) and not isinstance(
            max_step, np.timedelta64
        ):
            limit = float(max_step)
            positive = limit > 0.0
        else:
            limit = pd.Timedelta(max_step)
            positive = limit > pd.Timedelta(0)
        if not positive:  # also refuses NaN and NaT
            raise ValueError(f"max_step must be larger than 0, got {max_step!r}")
        return limit

    def _fit(self, data: SeriesData):
        """Set max_step to the quantile of the steps in data."""
        if len(data.frame) < 2:
            raise ValueError("Fitting requires at least two data points")
        limit = np.quantile(_index_steps(data), self._quantile)
        index = data.frame.index
        if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            # numpy's stubs type every quantile as a float, but the quantile
            # of timedelta64 steps is a timedelta64.
            self._max_step = pd.Timedelta(cast(np.timedelta64, limit))
        elif isinstance(index, pd.PeriodIndex):
            # Steps are whole periods, so "longer than 1.5" is "longer than 1".
            self._max_step = float(np.floor(limit))
        else:
            self._max_step = float(limit)
        return self

    def _limit(self, data: SeriesData) -> np.timedelta64 | float:
        """`max_step` in the unit of `_index_steps`."""
        limit = self._max_step
        if limit is None:
            raise ValueError(
                "GapDetector.detect() needs max_step, given or from fit()."
            )
        index = data.frame.index
        is_span = isinstance(limit, pd.Timedelta)
        if isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex)):
            required, fits = "a time span", is_span
        elif isinstance(index, pd.PeriodIndex):
            required = "a whole number of periods"
            fits = not is_span and float(limit).is_integer()
        else:
            required, fits = "a number", not is_span
        if not fits:
            raise TypeError(
                f"max_step must be {required} for a {type(index).__name__}, "
                f"got {limit!r}."
            )
        return limit.to_timedelta64() if isinstance(limit, pd.Timedelta) else limit

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        df = data.frame
        limit = self._limit(data)
        is_gap = np.zeros(len(df), dtype=bool)
        is_gap[1:] = _index_steps(data) > limit
        return pd.DataFrame(
            np.repeat(is_gap[:, None], df.shape[1], axis=1),
            index=df.index,
            columns=df.columns,
        )

    def __str__(self):
        return f"{self.__class__.__name__}(max_step:{self._max_step})"
