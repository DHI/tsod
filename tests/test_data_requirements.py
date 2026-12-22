import warnings

import numpy as np
import pandas as pd
import pytest

from tsod import (
    CombinedDetector,
    ConstantGradientDetector,
    ConstantValueDetector,
    DiffDetector,
    GradientDetector,
    HampelDetector,
    RangeDetector,
    RollingStandardDeviationDetector,
)
from tsod.base import Detector
from tsod.custom_exceptions import (
    DuplicateIndexError,
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)
from tsod.data import EvenlySpacedData, IndexedData, SeriesData


EVEN_SPACING = [
    RollingStandardDeviationDetector(window_size=3),
    HampelDetector(window_size=2),
]
ANY_SPACING = [
    DiffDetector(),
    GradientDetector(),
    ConstantGradientDetector(),
    ConstantValueDetector(),
]


def name(detector):
    return type(detector).__name__


@pytest.mark.parametrize("detector", EVEN_SPACING, ids=name)
def test_point_counting_detectors_raise_on_uneven_data(
    detector, smooth, datetime_index_one_missing
):
    with pytest.raises(UnevenSpacingError, match=name(detector)):
        detector.detect(smooth.set_axis(datetime_index_one_missing))


def test_uneven_spacing_error_states_the_requirement_only(
    smooth, datetime_index_one_missing
):
    with pytest.raises(
        UnevenSpacingError,
        match=(
            r"^HampelDetector counts data points and requires evenly spaced "
            r"data: all index steps equal, or a DatetimeIndex with `freq` "
            r"set\.$"
        ),
    ):
        HampelDetector().detect(smooth.set_axis(datetime_index_one_missing))


@pytest.mark.parametrize("detector", EVEN_SPACING, ids=name)
def test_monthly_resample_output_is_accepted(detector):
    daily = pd.Series(
        np.arange(400.0), index=pd.date_range("2020-01-01", periods=400, freq="D")
    )
    detector.detect(daily.resample("ME").mean())


@pytest.mark.parametrize("detector", EVEN_SPACING, ids=name)
def test_monthly_data_without_freq_is_refused(detector, tmp_path):
    """A CSV round-trip drops `freq`; month lengths then differ."""
    daily = pd.Series(
        np.arange(400.0), index=pd.date_range("2020-01-01", periods=400, freq="D")
    )
    path = tmp_path / "monthly.csv"
    daily.resample("ME").mean().to_csv(path)
    monthly = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    assert isinstance(monthly.index, pd.DatetimeIndex)
    assert monthly.index.freq is None
    with pytest.raises(UnevenSpacingError, match=name(detector)):
        detector.detect(monthly)


def test_resampled_data_is_accepted(smooth, datetime_index_one_missing):
    resampled = smooth.set_axis(datetime_index_one_missing).resample("h").mean()
    DiffDetector().detect(resampled)


@pytest.mark.parametrize("detector", ANY_SPACING + [RangeDetector()], ids=name)
def test_detectors_using_time_or_values_only_accept_uneven_data(
    detector, smooth, datetime_index_one_missing
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector.detect(smooth.set_axis(datetime_index_one_missing))


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_unsorted_data(
    detector, smooth, unsorted_index
):
    with pytest.raises(UnsortedIndexError):
        detector.detect(smooth.set_axis(unsorted_index))


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_duplicate_index(detector, smooth):
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:]])
    with pytest.raises(DuplicateIndexError, match="unique index values"):
        detector.detect(duplicate)


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_missing_index_values(detector, smooth):
    data = smooth.set_axis(smooth.index.insert(3, pd.NaT).delete(4))
    with pytest.raises(UnsortedIndexError, match="NaN or NaT"):
        detector.detect(data)


def test_unsorted_duplicates_are_reported_as_unsorted(smooth):
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:]])
    with pytest.raises(UnsortedIndexError, match="sorted in increasing order"):
        DiffDetector().detect(duplicate.iloc[::-1])


def test_range_detector_accepts_duplicate_index(smooth):
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:]])
    result = RangeDetector(max_value=1.0).detect(duplicate)
    pd.testing.assert_series_equal(result, duplicate > 1.0)


def test_combined_detector_with_range_only_accepts_duplicate_index(smooth):
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:]])
    CombinedDetector([RangeDetector(max_value=1.0)]).detect(duplicate)


def test_range_detector_accepts_unsorted_data(smooth, unsorted_index):
    unsorted = smooth.set_axis(unsorted_index)
    result = RangeDetector(max_value=1.0).detect(unsorted)
    pd.testing.assert_series_equal(result, unsorted > 1.0)


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_string_index_raises(detector, smooth, date_string_index):
    with pytest.raises(UnsupportedIndexError, match=name(detector)):
        detector.detect(smooth.set_axis(date_string_index))


def test_index_errors_state_the_requirement_only(smooth, date_string_index):
    """No error suggests a fix: the user guide explains the choices."""
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:]])
    strings = smooth.set_axis(date_string_index)
    cases = [
        (
            strings,
            UnsupportedIndexError,
            "requires a DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric "
            # object in pandas 2, str in pandas 3
            f"index. Got Index with dtype {strings.index.dtype}.",
        ),
        (
            smooth.set_axis(smooth.index.insert(3, pd.NaT).delete(4)),
            UnsortedIndexError,
            "requires an index without NaN or NaT.",
        ),
        (duplicate, DuplicateIndexError, "requires unique index values."),
        (
            smooth.iloc[::-1],
            UnsortedIndexError,
            "requires an index sorted in increasing order.",
        ),
    ]
    for data, error, requirement in cases:
        with pytest.raises(error) as raised:
            HampelDetector().detect(data)
        assert str(raised.value) == f"HampelDetector {requirement}"


@pytest.mark.parametrize(
    "detector",
    [RangeDetector(max_value=1.0), CombinedDetector([RangeDetector(max_value=1.0)])],
    ids=name,
)
def test_range_detector_accepts_any_index(detector, smooth, date_string_index):
    data = smooth.set_axis(date_string_index)
    result = detector.detect(data)
    pd.testing.assert_series_equal(result, data > 1.0)


def test_combined_detector_with_a_counting_detector_refuses_string_index(
    smooth, date_string_index
):
    combined = CombinedDetector([RangeDetector(), HampelDetector()])
    with pytest.raises(UnsupportedIndexError, match="HampelDetector"):
        combined.detect(smooth.set_axis(date_string_index))


def test_combined_detector_leaves_requirements_to_its_detectors(
    smooth, unsorted_index, datetime_index_one_missing
):
    combined = CombinedDetector([RangeDetector(), HampelDetector()])
    with pytest.raises(UnsortedIndexError, match="HampelDetector"):
        combined.detect(smooth.set_axis(unsorted_index))
    with pytest.raises(UnevenSpacingError, match="HampelDetector"):
        combined.detect(smooth.set_axis(datetime_index_one_missing))


@pytest.mark.parametrize(
    "detector",
    [DiffDetector(), RollingStandardDeviationDetector(), GradientDetector()],
    ids=name,
)
def test_fit_checks_requirements_too(detector, smooth, unsorted_index):
    with pytest.raises(UnsortedIndexError):
        detector.fit(smooth.set_axis(unsorted_index))


@pytest.mark.parametrize(
    "detector", [RollingStandardDeviationDetector(), HampelDetector()], ids=name
)
def test_fit_raises_on_uneven_data(detector, smooth, datetime_index_one_missing):
    with pytest.raises(UnevenSpacingError):
        detector.fit(smooth.set_axis(datetime_index_one_missing))


class DefaultDetector(Detector):
    def _fit(self, data):
        self.fitted_with = data
        return self

    def _detect(self, data):
        return data.frame > 0


def test_detector_without_requires_receives_indexed_data_in_fit_and_detect(
    smooth, unsorted_index
):
    unsorted = smooth.set_axis(unsorted_index)
    detector = DefaultDetector().fit(unsorted)
    assert type(detector.fitted_with) is IndexedData
    result = detector.detect(unsorted)
    pd.testing.assert_series_equal(result, unsorted > 0)


def test_detector_without_requires_refuses_string_index(smooth, date_string_index):
    with pytest.raises(UnsupportedIndexError, match="DefaultDetector"):
        DefaultDetector().detect(smooth.set_axis(date_string_index))


class EvenSpacingDetector(Detector):
    requires = EvenlySpacedData

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        return data.frame > 0


def test_custom_detector_requirement_is_checked(smooth, datetime_index_one_missing):
    with pytest.raises(UnevenSpacingError, match="EvenSpacingDetector"):
        EvenSpacingDetector().detect(smooth.set_axis(datetime_index_one_missing))


def test_subclass_can_relax_requirement(smooth, datetime_index_one_missing):
    class AnySpacingDetector(EvenSpacingDetector):
        requires = SeriesData

    AnySpacingDetector().detect(smooth.set_axis(datetime_index_one_missing))


def test_gradient_subclass_that_relaxes_requirement_gets_a_hint(smooth, unsorted_index):
    class UnsortedGradientDetector(GradientDetector):
        requires = IndexedData

    with pytest.raises(TypeError, match="requires = SortedData"):
        UnsortedGradientDetector().detect(smooth.set_axis(unsorted_index))


class OldStyleDetector(Detector):
    def _detect(self, data):
        return data.diff() > 0


def test_old_style_detector_gets_a_hint_to_use_frame(smooth):
    with pytest.raises(AttributeError, match=r"data\.frame"):
        OldStyleDetector().detect(smooth)


class SubclassCallingSuper(DiffDetector):
    def _detect(self, data: SeriesData) -> pd.DataFrame:
        return super()._detect(data) & (data.frame > 0)


def test_subclass_can_pass_data_to_super(smooth):
    detector = SubclassCallingSuper(max_diff=0.5)
    expected = DiffDetector(max_diff=0.5).detect(smooth) & (smooth > 0)
    pd.testing.assert_series_equal(detector.detect(smooth), expected)


def test_range_detector_accepts_period_index(smooth, period_index):
    data = smooth.set_axis(period_index)
    result = RangeDetector(max_value=1.0).detect(data)
    pd.testing.assert_series_equal(result, data > 1.0)


def test_missing_2h_period_is_uneven(smooth, period_index_2h):
    data = smooth.iloc[1:].set_axis(period_index_2h.delete(20))
    with pytest.raises(UnevenSpacingError):
        HampelDetector().detect(data)


def test_missing_month_in_monthly_periods_is_uneven():
    index = pd.period_range("2024-01", periods=6, freq="M").delete(3)
    with pytest.raises(UnevenSpacingError):
        HampelDetector().detect(pd.Series(np.arange(5.0), index=index))
