"""Tests that every detector must pass.

Each test runs once per detector, on the same small hourly series. What a
detector finds, how it handles different indexes and its arguments are tested
in its own class in test_detectors.py (HampelDetector: test_hampel.py).

To test a new detector, add it to DETECTORS and give it a class in the test
file that mirrors its module in src/tsod.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tsod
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
from tsod.custom_exceptions import WrongInputDataTypeError

DETECTORS = {
    "Range": RangeDetector,
    "Diff": DiffDetector,
    "Gradient": GradientDetector,
    "ConstantGradient": ConstantGradientDetector,
    "ConstantValue": ConstantValueDetector,
    "RollingStd": RollingStandardDeviationDetector,
    "Hampel": HampelDetector,
    "Combined": lambda: CombinedDetector([RangeDetector(), DiffDetector()]),
}


@pytest.fixture
def normal_with_nans_and_spike(smooth):
    """`smooth` with NaN and a spike, so results contain True values."""
    data = smooth.copy()
    data.iloc[[3, 10, 11, 30]] = np.nan
    data.iloc[24] += 50.0
    return data


@pytest.mark.parametrize("n", [48, 1])
@pytest.mark.parametrize("name", DETECTORS)
def test_detect_returns_bool_series_like_input(name, n, normal_with_nans_and_spike):
    """Also for a single point, shorter than any window or difference."""
    data = normal_with_nans_and_spike.iloc[:n]
    result = DETECTORS[name]().fit(normal_with_nans_and_spike).detect(data)
    assert isinstance(result, pd.Series)
    assert result.dtype == bool
    assert result.name == data.name
    pd.testing.assert_index_equal(result.index, data.index)


@pytest.mark.parametrize("name", DETECTORS)
def test_detect_does_not_change_input(name, normal_with_nans_and_spike):
    original = normal_with_nans_and_spike.copy()
    detector = DETECTORS[name]().fit(normal_with_nans_and_spike)
    first = detector.detect(normal_with_nans_and_spike)
    pd.testing.assert_series_equal(normal_with_nans_and_spike, original)
    pd.testing.assert_series_equal(detector.detect(normal_with_nans_and_spike), first)


@pytest.mark.parametrize("name", DETECTORS)
def test_one_column_frame_gives_same_result_as_series(name, normal_with_nans_and_spike):
    detector = DETECTORS[name]().fit(normal_with_nans_and_spike)
    from_frame = detector.detect(normal_with_nans_and_spike.to_frame())
    assert isinstance(from_frame, pd.DataFrame)
    pd.testing.assert_series_equal(
        from_frame["value"], detector.detect(normal_with_nans_and_spike)
    )


@pytest.mark.parametrize("name", DETECTORS)
def test_columns_are_detected_one_by_one(name, normal_with_nans_and_spike, smooth):
    detector = DETECTORS[name]().fit(normal_with_nans_and_spike)
    result = detector.detect(
        pd.DataFrame({"a": normal_with_nans_and_spike, "b": smooth})
    )
    assert list(result.columns) == ["a", "b"]
    pd.testing.assert_series_equal(
        result["a"],
        detector.detect(normal_with_nans_and_spike),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        result["b"], detector.detect(smooth), check_names=False
    )


@pytest.mark.parametrize("name", DETECTORS)
def test_fit_returns_self(name, normal_with_nans_and_spike):
    detector = DETECTORS[name]()
    assert detector.fit(normal_with_nans_and_spike) is detector
    assert detector.fit(normal_with_nans_and_spike.to_frame()) is detector


@pytest.mark.parametrize("name", DETECTORS)
def test_fit_on_smooth_then_detect_finds_nothing(name, smooth):
    assert not DETECTORS[name]().fit(smooth).detect(smooth).any()


@pytest.mark.parametrize("name", DETECTORS)
def test_nan_is_not_flagged(name, normal_with_nans_and_spike):
    result = (
        DETECTORS[name]()
        .fit(normal_with_nans_and_spike)
        .detect(normal_with_nans_and_spike)
    )
    assert not result[normal_with_nans_and_spike.isna()].any()


@pytest.mark.parametrize("name", DETECTORS)
def test_all_nan_flags_nothing(name, normal_with_nans_and_spike):
    all_nan = pd.Series(np.nan, index=normal_with_nans_and_spike.index, name="value")
    assert not DETECTORS[name]().detect(all_nan).any()


@pytest.mark.parametrize("name", DETECTORS)
@pytest.mark.parametrize("path_type", [Path, str])
def test_save_and_load(name, path_type, normal_with_nans_and_spike, tmp_path):
    detector = DETECTORS[name]().fit(normal_with_nans_and_spike)
    assert type(detector).__name__ in str(detector)

    path = path_type(tmp_path / "detector.joblib")
    detector.save(path)
    loaded = tsod.load(path)
    assert type(loaded) is type(detector)
    pd.testing.assert_series_equal(
        loaded.detect(normal_with_nans_and_spike),
        detector.detect(normal_with_nans_and_spike),
    )


# --- Known gaps --------------------------------------------------------------
# xfail(strict=True): when someone fixes one, the test reports XPASS and
# fails. Then remove the mark.


@pytest.mark.parametrize(
    "name",
    [
        "Range",
        "Diff",
        "Gradient",
        "ConstantGradient",
        "Combined",
        pytest.param(
            "ConstantValue",
            marks=pytest.mark.xfail(reason="returns float64", strict=True),
        ),
        pytest.param(
            "RollingStd",
            marks=pytest.mark.xfail(reason="raises IndexError", strict=True),
        ),
        pytest.param(
            "Hampel",
            marks=pytest.mark.xfail(reason="raises ValueError", strict=True),
        ),
    ],
)
def test_detect_empty_returns_empty_bool(name):
    empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]), name="value")
    result = DETECTORS[name]().detect(empty)
    assert len(result) == 0
    assert result.dtype == bool


@pytest.mark.xfail(
    reason="not checked: Range raises AssertionError, the others accept it",
    strict=True,
)
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
@pytest.mark.parametrize("name", DETECTORS)
def test_fit_all_nan_raises(name, normal_with_nans_and_spike):
    all_nan = pd.Series(np.nan, index=normal_with_nans_and_spike.index, name="value")
    with pytest.raises(ValueError):
        DETECTORS[name]().fit(all_nan)


@pytest.mark.xfail(
    reason="not checked: detectors fail with TypeError, DataError or numba errors",
    strict=True,
)
@pytest.mark.parametrize("name", DETECTORS)
def test_non_numeric_values_raise(name, normal_with_nans_and_spike):
    text = pd.Series(
        list("abcde"),
        index=normal_with_nans_and_spike.index[:5],
        name="value",
    )
    with pytest.raises(WrongInputDataTypeError):
        DETECTORS[name]().detect(text)
