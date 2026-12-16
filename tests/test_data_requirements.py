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


def test_uneven_spacing_error_reports_the_steps(smooth, datetime_index_one_missing):
    with pytest.raises(
        UnevenSpacingError,
        match=(
            r"but 1 of 47 index steps differs from the most common step \(1h\)\.\n"
            r"The first is between 2020-01-01 19:00:00 and 2020-01-01 21:00:00\.$"
        ),
    ):
        HampelDetector().detect(smooth.set_axis(datetime_index_one_missing))


def test_uneven_spacing_error_counts_every_step_that_differs():
    data = pd.Series(np.arange(5.0), index=[0, 10, 21, 30, 40])
    with pytest.raises(
        UnevenSpacingError,
        match=r"2 of 4 index steps differ from the most common step \(10\)\.\n"
        r"The first is between 10 and 21\.",
    ):
        HampelDetector().detect(data)


def test_uneven_spacing_error_takes_the_smaller_step_on_a_tie():
    data = pd.Series(np.arange(5.0), index=[0, 10, 20, 40, 60])
    with pytest.raises(
        UnevenSpacingError,
        match=r"most common step \(10\)\.\nThe first is between 20 and 40\.",
    ):
        HampelDetector().detect(data)


def test_uneven_spacing_error_groups_float_steps_equal_up_to_rounding(float_index):
    data = pd.Series(np.arange(47.0), index=float_index.delete(20))
    with pytest.raises(
        UnevenSpacingError,
        match=r"1 of 46 index steps differs from the most common step \(0\.1\)",
    ):
        HampelDetector().detect(data)


def test_uneven_spacing_error_names_steps_across_dst():
    """Daily data with a time zone and no frequency, as after tz_localize()."""
    days = pd.date_range("2024-03-29", periods=4, freq="D", tz="Europe/Copenhagen")
    index = pd.DatetimeIndex(days.tolist())
    with pytest.raises(
        UnevenSpacingError,
        match=r"most common step \(1D\)\.\nThe first is between "
        r"2024-03-31 00:00:00\+01:00 and 2024-04-01 00:00:00\+02:00\.\n"
        r"The steps that differ \(23h\) are at DST changes in Europe/Copenhagen\.\n"
        r"The index has no frequency set, so steps are compared in elapsed time\.$",
    ):
        HampelDetector().detect(pd.Series(np.arange(4.0), index=index))


def test_uneven_spacing_error_lists_both_dst_steps():
    days = pd.date_range("2024-01-01", periods=366, freq="D", tz="Europe/Copenhagen")
    index = pd.DatetimeIndex(days.tolist())
    with pytest.raises(UnevenSpacingError, match=r"steps that differ \(23h, 25h\)"):
        HampelDetector().detect(pd.Series(np.arange(366.0), index=index))


def test_uneven_spacing_error_names_months_without_frequency():
    months = pd.date_range("2024-01-01", periods=6, freq="MS")
    index = pd.DatetimeIndex(months.tolist())
    with pytest.raises(
        UnevenSpacingError,
        match=r"All steps are 28 to 31 days, as in monthly data\.\n"
        r"The index has no frequency set, so steps are compared in elapsed time\.$",
    ):
        HampelDetector().detect(pd.Series(np.arange(6.0), index=index))


def test_uneven_spacing_error_names_no_pattern_for_a_gap(
    smooth, datetime_index_one_missing
):
    with pytest.raises(UnevenSpacingError) as error:
        HampelDetector().detect(smooth.set_axis(datetime_index_one_missing))
    assert "DST" not in str(error.value)
    assert "28 to 31 days" not in str(error.value)
    assert "frequency" not in str(error.value)


@pytest.mark.parametrize("detector", EVEN_SPACING, ids=name)
def test_monthly_resample_output_is_accepted(detector):
    daily = pd.Series(
        np.arange(400.0), index=pd.date_range("2020-01-01", periods=400, freq="D")
    )
    detector.detect(daily.resample("ME").mean())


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
    with pytest.raises(
        DuplicateIndexError,
        match=r"requires unique index values, but 1 index value occurs more than "
        r"once\.\nThe first is 2020-01-01 09:00:00\.$",
    ):
        detector.detect(duplicate)


def test_duplicate_index_error_counts_repeated_values(smooth):
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:20], smooth.iloc[19:]])
    with pytest.raises(
        DuplicateIndexError,
        match=r"but 2 index values occur more than once\.\n"
        r"The first is 2020-01-01 09:00:00\.$",
    ):
        DiffDetector().detect(duplicate)


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_missing_index_values(detector, smooth):
    data = smooth.set_axis(smooth.index.insert(3, pd.NaT).delete(4))
    with pytest.raises(UnsortedIndexError, match="NaN or NaT"):
        detector.detect(data)


def test_unsorted_duplicates_are_reported_as_unsorted(smooth):
    duplicate = pd.concat([smooth.iloc[:10], smooth.iloc[9:]])
    with pytest.raises(UnsortedIndexError, match="sort_index"):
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


def test_unsupported_index_error_suggests_converting_date_strings(
    smooth, date_string_index
):
    with pytest.raises(UnsupportedIndexError, match=r"pd\.to_datetime"):
        GradientDetector().detect(smooth.set_axis(date_string_index))


def test_unsupported_index_error_suggests_a_range_index_for_counting_detectors(
    smooth, date_string_index
):
    data = smooth.set_axis(date_string_index)
    with pytest.raises(UnsupportedIndexError, match=r"data\.reset_index\(drop=True\)"):
        HampelDetector().detect(data)
    with pytest.raises(UnsupportedIndexError) as error:
        GradientDetector().detect(data)
    assert "reset_index" not in str(error.value)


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


def test_uneven_spacing_error_counts_period_steps_in_the_base_unit(
    smooth, period_index_2h
):
    data = smooth.iloc[1:].set_axis(period_index_2h.delete(20))
    with pytest.raises(
        UnevenSpacingError,
        match=r"most common step \(2h\)\.\n"
        r"The first is between 2020-01-02 14:00 and 2020-01-02 18:00\.",
    ):
        HampelDetector().detect(data)


def test_uneven_spacing_error_on_monthly_periods():
    index = pd.period_range("2024-01", periods=6, freq="M").delete(3)
    with pytest.raises(
        UnevenSpacingError,
        match=r"most common step \(1M\)\.\nThe first is between 2024-03 and 2024-05\.",
    ):
        HampelDetector().detect(pd.Series(np.arange(5.0), index=index))
