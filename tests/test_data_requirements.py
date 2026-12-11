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

rng = np.random.default_rng(0)
values = rng.normal(size=30)
time = pd.date_range("2020", periods=30, freq="10min")
even_data = pd.Series(values, index=time, name="x")
uneven_data = even_data.drop(time[[5, 6, 20]])
unsorted_data = even_data.iloc[::-1]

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
def test_point_counting_detectors_raise_on_uneven_data(detector):
    with pytest.raises(UnevenSpacingError, match=name(detector)):
        detector.detect(uneven_data)


def test_uneven_spacing_error_suggests_resampling_at_the_median_step():
    with pytest.raises(UnevenSpacingError, match=r'data\.resample\("10min"\)'):
        DiffDetector().detect(uneven_data)


def test_uneven_spacing_error_on_numeric_index_suggests_interpolating():
    data = pd.Series(np.arange(4.0), index=[0.0, 1.0, 2.0, 4.0])
    with pytest.raises(UnevenSpacingError, match="interpolating"):
        DiffDetector().detect(data)


def test_resampled_data_is_accepted():
    resampled = uneven_data.resample("10min").mean()
    DiffDetector().detect(resampled)


@pytest.mark.parametrize("detector", ANY_SPACING + [RangeDetector()], ids=name)
def test_detectors_using_time_or_values_only_accept_uneven_data(detector):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detector.detect(uneven_data)


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_unsorted_data(detector):
    with pytest.raises(UnsortedIndexError):
        detector.detect(unsorted_data)


duplicate_data = pd.concat([even_data.iloc[:10], even_data.iloc[9:]])


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_duplicate_index(detector):
    with pytest.raises(DuplicateIndexError, match=r"groupby\(level=0\)"):
        detector.detect(duplicate_data)


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_neighbour_comparing_detectors_raise_on_missing_index_values(detector):
    data = even_data.copy()
    data.index = data.index.insert(3, pd.NaT).delete(4)
    with pytest.raises(UnsortedIndexError, match="NaN or NaT"):
        detector.detect(data)


def test_unsorted_duplicates_are_reported_as_unsorted():
    with pytest.raises(UnsortedIndexError, match="sort_index"):
        DiffDetector().detect(duplicate_data.iloc[::-1])


def test_range_detector_accepts_duplicate_index():
    result = RangeDetector(max_value=1.0).detect(duplicate_data)
    pd.testing.assert_series_equal(result, duplicate_data > 1.0)


def test_combined_detector_with_range_only_accepts_duplicate_index():
    CombinedDetector([RangeDetector(max_value=1.0)]).detect(duplicate_data)


def test_range_detector_accepts_unsorted_data():
    result = RangeDetector(max_value=1.0).detect(unsorted_data)
    pd.testing.assert_series_equal(result, unsorted_data > 1.0)


string_index_data = pd.Series([0.0, 2.0, 0.5], index=["a", "b", "c"], name="x")


@pytest.mark.parametrize("detector", EVEN_SPACING + ANY_SPACING, ids=name)
def test_string_index_raises(detector):
    with pytest.raises(UnsupportedIndexError, match=name(detector)):
        detector.detect(string_index_data)


def test_unsupported_index_error_suggests_converting_date_strings():
    with pytest.raises(UnsupportedIndexError, match=r"pd\.to_datetime"):
        GradientDetector().detect(string_index_data)


def test_unsupported_index_error_suggests_values_only_for_counting_detectors():
    with pytest.raises(UnsupportedIndexError, match=r"data\.to_numpy\(\)"):
        DiffDetector().detect(string_index_data)
    with pytest.raises(UnsupportedIndexError) as error:
        GradientDetector().detect(string_index_data)
    assert "to_numpy" not in str(error.value)


@pytest.mark.parametrize(
    "detector",
    [RangeDetector(max_value=1.0), CombinedDetector([RangeDetector(max_value=1.0)])],
    ids=name,
)
def test_range_detector_accepts_any_index(detector):
    result = detector.detect(string_index_data)
    pd.testing.assert_series_equal(result, string_index_data > 1.0)


def test_combined_detector_with_a_counting_detector_refuses_string_index():
    combined = CombinedDetector([RangeDetector(), DiffDetector()])
    with pytest.raises(UnsupportedIndexError, match="DiffDetector"):
        combined.detect(string_index_data)


def test_combined_detector_leaves_requirements_to_its_detectors():
    combined = CombinedDetector([RangeDetector(), DiffDetector()])
    with pytest.raises(UnsortedIndexError, match="DiffDetector"):
        combined.detect(unsorted_data)
    with pytest.raises(UnevenSpacingError, match="DiffDetector"):
        combined.detect(uneven_data)


@pytest.mark.parametrize(
    "detector",
    [DiffDetector(), RollingStandardDeviationDetector(), GradientDetector()],
    ids=name,
)
def test_fit_checks_requirements_too(detector):
    with pytest.raises(UnsortedIndexError):
        detector.fit(unsorted_data)


@pytest.mark.parametrize(
    "detector", [DiffDetector(), RollingStandardDeviationDetector()], ids=name
)
def test_fit_raises_on_uneven_data(detector):
    with pytest.raises(UnevenSpacingError):
        detector.fit(uneven_data)


class DefaultDetector(Detector):
    def _fit(self, data):
        self.fitted_with = data
        return self

    def _detect(self, data):
        return data.frame > 0


def test_detector_without_requires_receives_indexed_data_in_fit_and_detect():
    detector = DefaultDetector().fit(unsorted_data)
    assert type(detector.fitted_with) is IndexedData
    result = detector.detect(unsorted_data)
    pd.testing.assert_series_equal(result, unsorted_data > 0)


def test_detector_without_requires_refuses_string_index():
    with pytest.raises(UnsupportedIndexError, match="DefaultDetector"):
        DefaultDetector().detect(string_index_data)


class EvenSpacingDetector(Detector):
    requires = EvenlySpacedData

    def _detect(self, data: SeriesData) -> pd.DataFrame:
        return data.frame > 0


def test_custom_detector_requirement_is_checked():
    with pytest.raises(UnevenSpacingError, match="EvenSpacingDetector"):
        EvenSpacingDetector().detect(uneven_data)


def test_subclass_can_relax_requirement():
    class AnySpacingDetector(EvenSpacingDetector):
        requires = SeriesData

    AnySpacingDetector().detect(uneven_data)


def test_gradient_subclass_that_relaxes_requirement_gets_a_hint():
    class UnsortedGradientDetector(GradientDetector):
        requires = IndexedData

    with pytest.raises(TypeError, match="requires = SortedData"):
        UnsortedGradientDetector().detect(unsorted_data)


class OldStyleDetector(Detector):
    def _detect(self, data):
        return data.diff() > 0


def test_old_style_detector_gets_a_hint_to_use_frame():
    with pytest.raises(AttributeError, match=r"data\.frame"):
        OldStyleDetector().detect(even_data)


class SubclassCallingSuper(DiffDetector):
    def _detect(self, data: SeriesData) -> pd.DataFrame:
        return super()._detect(data) & (data.frame > 0)


def test_subclass_can_pass_data_to_super():
    detector = SubclassCallingSuper(max_diff=0.5)
    expected = DiffDetector(max_diff=0.5).detect(even_data) & (even_data > 0)
    pd.testing.assert_series_equal(detector.detect(even_data), expected)


def test_range_detector_accepts_period_index():
    data = pd.Series(
        [0.0, 2.0, 0.5], index=pd.period_range("2020", periods=3, freq="h")
    )
    result = RangeDetector(max_value=1.0).detect(data)
    pd.testing.assert_series_equal(result, data > 1.0, check_names=False)


def test_uneven_period_index_suggests_resampling_at_the_period():
    index = pd.period_range("2020", periods=5, freq="h").delete(2)
    data = pd.Series(np.arange(4.0), index=index)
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
