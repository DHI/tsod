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
    DiffDetector(),
    RollingStandardDeviationDetector(window_size=3),
    HampelDetector(window_size=2),
]
ANY_SPACING = [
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


def test_uneven_spacing_error_suggests_resampling_at_the_median_step(
    smooth, datetime_index_one_missing
):
    with pytest.raises(UnevenSpacingError, match=r'data\.resample\("h"\)'):
        DiffDetector().detect(smooth.set_axis(datetime_index_one_missing))


def test_uneven_spacing_error_on_integer_index_suggests_reindexing():
    data = pd.Series(np.arange(4.0), index=[0, 10, 20, 40])
    with pytest.raises(
        UnevenSpacingError, match=r"data\.reindex\(range\(0, 50, 10\)\)"
    ):
        DiffDetector().detect(data)


def test_uneven_spacing_error_on_float_index_suggests_scaling_by_its_decimals():
    data = pd.Series(np.arange(20.0), index=np.arange(20) * 0.1)
    with pytest.raises(
        UnevenSpacingError,
        match=r"1 decimal, .*data\.set_axis\(np\.round\(data\.index \* 1e1\)\.astype\(int\)\)\.$",
    ):
        DiffDetector().detect(data)


def test_float_index_scaled_as_suggested_is_accepted():
    data = pd.Series(np.arange(20.0), index=np.arange(20) * 0.01)
    with pytest.raises(UnevenSpacingError, match="2 decimals"):
        DiffDetector().detect(data)
    DiffDetector().detect(data.set_axis(np.round(data.index * 1e2).astype(int)))


def test_uneven_spacing_error_on_float_index_with_a_gap_suggests_reindexing():
    data = pd.Series(np.arange(4.0), index=[0.0, 0.1, 0.2, 0.4])
    with pytest.raises(
        UnevenSpacingError,
        match=r"then fill the missing steps with \.reindex\(range\(0, 5, 1\)\)",
    ):
        DiffDetector().detect(data)


def test_uneven_spacing_error_on_whole_float_index_suggests_integers():
    data = pd.Series(np.arange(4.0), index=[0.0, 1.0, 2.0, 4.0])
    with pytest.raises(
        UnevenSpacingError,
        match=r"whole numbers, .*data\.set_axis\(np\.round\(data\.index\)\.astype\(int\)\)",
    ):
        DiffDetector().detect(data)


def test_uneven_spacing_error_on_float_index_without_decimals_suggests_whole_numbers():
    data = pd.Series(np.arange(20.0), index=np.arange(20) * np.pi)
    with pytest.raises(UnevenSpacingError, match="evenly spaced whole numbers"):
        DiffDetector().detect(data)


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
    with pytest.raises(DuplicateIndexError, match=r"groupby\(level=0\)"):
        detector.detect(duplicate)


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


def test_unsupported_index_error_suggests_values_only_for_counting_detectors(
    smooth, date_string_index
):
    data = smooth.set_axis(date_string_index)
    with pytest.raises(UnsupportedIndexError, match=r"data\.to_numpy\(\)"):
        DiffDetector().detect(data)
    with pytest.raises(UnsupportedIndexError) as error:
        GradientDetector().detect(data)
    assert "to_numpy" not in str(error.value)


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
    combined = CombinedDetector([RangeDetector(), DiffDetector()])
    with pytest.raises(UnsupportedIndexError, match="DiffDetector"):
        combined.detect(smooth.set_axis(date_string_index))


def test_combined_detector_leaves_requirements_to_its_detectors(
    smooth, unsorted_index, datetime_index_one_missing
):
    combined = CombinedDetector([RangeDetector(), DiffDetector()])
    with pytest.raises(UnsortedIndexError, match="DiffDetector"):
        combined.detect(smooth.set_axis(unsorted_index))
    with pytest.raises(UnevenSpacingError, match="DiffDetector"):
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
    "detector", [DiffDetector(), RollingStandardDeviationDetector()], ids=name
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


def test_uneven_period_index_suggests_resampling_at_the_period(smooth, period_index):
    data = smooth.iloc[1:].set_axis(period_index.delete(20))
    with pytest.raises(UnevenSpacingError, match=r'data\.resample\("h"\)'):
        DiffDetector().detect(data)


array = np.array([0.0, 0.1, 5.0, 0.2, 0.1, 0.3])


@pytest.mark.parametrize(
    "detector",
    [
        RangeDetector(max_value=1.0),
        DiffDetector(max_diff=1.0),
        RollingStandardDeviationDetector(window_size=3),
        ConstantValueDetector(),
        HampelDetector(window_size=2),
        GradientDetector(max_gradient=1.0),  # per step
        ConstantGradientDetector(),
        CombinedDetector([RangeDetector(max_value=1.0), DiffDetector(max_diff=1.0)]),
    ],
    ids=name,
)
def test_array_gives_the_same_result_as_a_series_with_a_range_index(detector):
    result = detector.detect(array)
    assert isinstance(result, np.ndarray)
    assert result.dtype == bool
    expected = detector.detect(pd.Series(array)).to_numpy()
    np.testing.assert_array_equal(result, expected)


def test_fit_accepts_an_array():
    fitted_on_array = RangeDetector().fit(array[[0, 1, 3]])
    fitted_on_series = RangeDetector().fit(pd.Series(array[[0, 1, 3]]))
    np.testing.assert_array_equal(
        fitted_on_array.detect(array), fitted_on_series.detect(array)
    )
    assert fitted_on_array.detect(array).any()


def test_two_dimensional_array_raises():
    with pytest.raises(ValueError, match="1-D"):
        RangeDetector().detect(array.reshape(2, 3))
