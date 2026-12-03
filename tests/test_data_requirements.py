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
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)
from tsod.data import EvenlySpacedData, SeriesData

rng = np.random.default_rng(0)
values = rng.normal(size=30)
time = pd.date_range("2020", periods=30, freq="10min")
even_data = pd.Series(values, index=time, name="x")
uneven_data = even_data.drop(time[[5, 6, 20]])
unsorted_data = even_data.iloc[::-1]

EVEN_SPACING = [
    DiffDetector(),
    RollingStandardDeviationDetector(window_size=3),
    ConstantValueDetector(),
    HampelDetector(window_size=2),
]
ANY_SPACING = [GradientDetector(), ConstantGradientDetector()]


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


def test_range_detector_accepts_unsorted_data():
    result = RangeDetector(max_value=1.0).detect(unsorted_data)
    pd.testing.assert_series_equal(result, unsorted_data > 1.0)


@pytest.mark.parametrize("detector", [RangeDetector(), DiffDetector()], ids=name)
def test_non_numeric_index_raises(detector):
    data = pd.Series(np.arange(3.0), index=["a", "b", "c"])
    with pytest.raises(UnsupportedIndexError):
        detector.detect(data)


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


class UnhintedDetector(Detector):
    def _fit(self, data):
        self.fitted_with = data
        return self

    def _detect(self, data):
        return data.frame > 0


def test_unhinted_detector_receives_series_data_in_fit_and_detect():
    detector = UnhintedDetector().fit(unsorted_data)
    assert type(detector.fitted_with) is SeriesData
    result = detector.detect(unsorted_data)
    pd.testing.assert_series_equal(result, unsorted_data > 0)


class PandasHintedDetector(Detector):
    def _detect(self, data: pd.DataFrame) -> pd.DataFrame:  # ty: ignore[incompatible-method-override]
        return data.frame > 0  # ty: ignore[invalid-explicit-return]


def test_pandas_hint_counts_as_series_data():
    PandasHintedDetector().detect(unsorted_data)


class UnresolvableHintDetector(Detector):
    def _detect(self, data: "NotDefinedAnywhere") -> pd.DataFrame:  # noqa: F821  # ty: ignore[unresolved-reference]
        return data.frame > 0


def test_unresolvable_hint_counts_as_series_data():
    UnresolvableHintDetector().detect(unsorted_data)


class OldStyleDetector(Detector):
    def _detect(self, data):
        return data.diff() > 0


def test_old_style_detector_gets_a_hint_to_use_frame():
    with pytest.raises(AttributeError, match=r"data\.frame"):
        OldStyleDetector().detect(even_data)


class SubclassCallingSuper(DiffDetector):
    def _detect(self, data: EvenlySpacedData) -> pd.DataFrame:
        return super()._detect(data) & (data.frame > 0)


def test_subclass_can_pass_data_to_super():
    detector = SubclassCallingSuper(max_diff=0.5)
    expected = DiffDetector(max_diff=0.5).detect(even_data) & (even_data > 0)
    pd.testing.assert_series_equal(detector.detect(even_data), expected)
