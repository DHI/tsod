"""Simple univariate anomaly detectors"""

from collections.abc import Sequence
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
    """Steps between consecutive index values, one fewer than the index.

    `timedelta64` for a DatetimeIndex or TimedeltaIndex, base units of the
    frequency for a PeriodIndex (1 per month for "M", 2 for "2h"), index units
    for a numeric index.
    """
    index = data.frame.index
    if isinstance(index, pd.PeriodIndex):
        # Ordinals count the frequency's base unit: hours for "2h" periods.
        return np.diff(index.astype("int64").to_numpy())
    # .values, not to_numpy(): a tz-aware index gives UTC datetime64, not objects
    return np.diff(np.asarray(index.values))


class GapDetector(Detector):
    """Detect gaps in the index, e.g. telemetry dropouts.

    Flags the first point after a gap: a point whose step from the previous
    point is longer than `max_gap`. Only the index is used: values, including
    NaN, are ignored. A DataFrame gets the same flags in every column. Data
    that stops (no points after the gap) cannot be detected.

    Parameters
    ----------
    max_gap : str, pd.Timedelta or float, optional
        Longest allowed step between two consecutive points, larger than 0, in
        the unit of the index steps:

        - DatetimeIndex, TimedeltaIndex: a time span ("15min").
        - PeriodIndex: a number of base units of the frequency, never a time
          span: 1.5 for monthly periods flags a missing month, whatever the
          month lengths; for "2h" periods the base unit is an hour, so 3.
        - Numeric index: a number in index units.

        Steps are compared exactly, so choose a limit between the normal step
        and a gap, e.g. "15min" for 10-minute data. Default is no limit:
        nothing is detected until the detector is fitted or a limit is given.
        `fit()` stores the largest step: a time span for a datetime or
        timedelta index, a number otherwise.

    Examples
    --------
    >>> time = pd.date_range("2020", periods=6, freq="10min").delete(3)
    >>> data = pd.Series(np.random.normal(size=5), index=time)

    >>> detector = GapDetector(max_gap="15min")
    >>> anomalies = detector.detect(data)  # flags the point after the missing one

    >>> detector = GapDetector()
    >>> detector.fit(normal_data)  # max_gap = largest step in normal data
    >>> anomalies = detector.detect(data)
    """

    # Steps between neighbours are only meaningful in increasing order.
    requires = SortedData

    def __init__(self, max_gap: str | pd.Timedelta | float | None = None):
        super().__init__()
        self._max_gap: pd.Timedelta | float | None = self._validate_max_gap(max_gap)

    @staticmethod
    def _validate_max_gap(max_gap) -> pd.Timedelta | float | None:
        if max_gap is None:
            return None
        if isinstance(max_gap, (bool, np.bool_)):
            raise TypeError(f"max_gap must be a time span or a number, got {max_gap!r}")
        # np.timedelta64 subclasses np.integer, but is a time span.
        is_number = isinstance(max_gap, (int, float, np.number)) and not isinstance(
            max_gap, np.timedelta64
        )
        limit = float(max_gap) if is_number else pd.Timedelta(max_gap)
        positive = limit > 0.0 if isinstance(limit, float) else limit > pd.Timedelta(0)
        if not positive:  # also refuses NaN and NaT
            raise ValueError(f"max_gap must be larger than 0, got {max_gap!r}")
        return limit

    def _limit(self, data: SeriesData) -> np.timedelta64 | float:
        """`max_gap` in the unit of `_index_steps`, or TypeError if it cannot be."""
        index = data.frame.index
        limit = self._max_gap
        assert limit is not None
        time_index = isinstance(index, (pd.DatetimeIndex, pd.TimedeltaIndex))
        if time_index and not isinstance(limit, pd.Timedelta):
            raise TypeError(
                f"max_gap={limit!r} is a number, but the index is a "
                f"{type(index).__name__}: give a time span such as '15min'."
            )
        if isinstance(index, pd.PeriodIndex) and isinstance(limit, pd.Timedelta):
            unit = index.freqstr.lstrip("0123456789")  # "h" for "2h" periods
            raise TypeError(
                f"max_gap={limit} is a time span, but the index is a PeriodIndex: "
                f"give a number of {unit!r} periods, e.g. 1.5 times the normal step."
            )
        if not time_index and isinstance(limit, pd.Timedelta):
            raise TypeError(
                f"max_gap={limit} is a time span, but the index is "
                f"numeric ({index.dtype}): give a number."
            )
        return limit.to_timedelta64() if isinstance(limit, pd.Timedelta) else limit

    def _fit(self, data: SeriesData):
        """Set max_gap to the largest step in data."""
        if len(data.frame) < 2:
            raise ValueError("Fitting requires at least two data points")
        largest = _index_steps(data).max()
        self._max_gap = (
            pd.Timedelta(largest) if largest.dtype.kind == "m" else float(largest)
        )
        return self

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        df = data.frame
        is_gap = np.zeros(len(df), dtype=bool)
        if self._max_gap is not None:
            is_gap[1:] = _index_steps(data) > self._limit(data)
        return pd.DataFrame(
            np.repeat(is_gap[:, None], df.shape[1], axis=1),
            index=df.index,
            columns=df.columns,
        )

    def __str__(self):
        return f"{self.__class__.__name__}(max_gap:{self._max_gap})"
