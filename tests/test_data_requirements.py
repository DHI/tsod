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
from tsod.custom_exceptions import (
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)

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
