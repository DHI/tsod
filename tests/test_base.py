"""Tests of src/tsod/base.py: the Detector base class, save and load.

The tests use Recorder, a minimal detector that records the data category
(see `tsod.data`) the base class passes to `_fit` and `_detect`. No detector overrides `fit`, `detect`,
`validate` or `save`, so what is tested here holds for all of them.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import tsod
from tsod.base import Detector, require_consecutive_finite
from tsod.custom_exceptions import WrongInputDataTypeError
from tsod.data import EvenlySpacedData


class Recorder(Detector):
    """Records what the base class passes on, flags values above 0."""

    def _fit(self, data):
        self.fitted_on = data

    def _detect(self, data):
        self.detected_on = data
        return data.frame > 0


class NoFit(Detector):
    """Uses the default `_fit`."""

    def _detect(self, data):
        return data.frame > 0


class Refuses(Recorder):
    """Records the data `_check_fit_data` gets, then refuses it."""

    def _check_fit_data(self, data):
        self.checked = data
        raise ValueError("too little data")


# --- Abstract class ------------------------------------------------------------


def test_detector_cannot_be_created():
    with pytest.raises(TypeError):
        Detector()  # ty: ignore[abstract-class-instantiation]


def test_subclass_without_detect_cannot_be_created():
    class WithoutDetect(Detector):
        pass

    with pytest.raises(TypeError):
        WithoutDetect()  # ty: ignore[abstract-class-instantiation]


# --- fit -------------------------------------------------------------------------


def test_fit_passes_a_series(alternating_sign):
    detector = Recorder()
    assert detector.fit(alternating_sign) is detector
    assert isinstance(detector.fitted_on, EvenlySpacedData)
    pd.testing.assert_series_equal(detector.fitted_on.series, alternating_sign)


def test_fit_on_one_column_frame_passes_its_column(alternating_sign):
    detector = Recorder().fit(alternating_sign.to_frame())
    pd.testing.assert_series_equal(detector.fitted_on.series, alternating_sign)


def test_default_fit_does_nothing(alternating_sign):
    detector = NoFit()
    assert detector.fit(alternating_sign) is detector
    assert vars(detector) == {}


@pytest.mark.parametrize(
    "empty", [pd.Series([], dtype=float), pd.DataFrame()], ids=["series", "frame"]
)
def test_fit_empty(empty):
    with pytest.raises(ValueError, match="Input data cannot be empty"):
        Recorder().fit(empty)


def test_fit_on_several_columns(alternating_sign):
    frame = pd.DataFrame({"a": alternating_sign, "b": alternating_sign})
    with pytest.raises(ValueError, match="exactly one column"):
        Recorder().fit(frame)


# --- _check_fit_data and require_consecutive_finite ----------------------------


def test_default_check_fit_data_checks_nothing():
    detector = Recorder().fit(pd.Series([np.nan, np.nan]))
    assert detector.fitted_on.series.isna().all()


def test_check_fit_data_runs_before_fit(alternating_sign):
    detector = Refuses()
    with pytest.raises(ValueError, match="too little data"):
        detector.fit(alternating_sign)
    assert isinstance(detector.checked, EvenlySpacedData)
    assert not hasattr(detector, "fitted_on")


def test_require_consecutive_finite_accepts_one_run():
    data = pd.Series([1.0, np.nan, 2.0, 3.0, np.nan])
    require_consecutive_finite(Recorder(), data, 2)


@pytest.mark.parametrize(
    "values",
    [[1.0, np.nan, 2.0, np.nan, 3.0], [1.0, np.inf, 2.0, -np.inf, 3.0]],
    ids=["nan", "inf"],
)
def test_require_consecutive_finite_without_a_run_raises(values):
    with pytest.raises(
        ValueError,
        match=r"Recorder.fit\(\) needs at least 2 consecutive finite values; "
        "got 5 points, 3 finite.",
    ):
        require_consecutive_finite(Recorder(), pd.Series(values), 2)


def test_require_one_finite_value_of_one_missing_point():
    with pytest.raises(
        ValueError, match="needs at least 1 finite value; got 1 point, 0 finite."
    ):
        require_consecutive_finite(Recorder(), pd.Series([np.nan]), 1)


# --- detect ----------------------------------------------------------------------


def test_detect_on_series_passes_a_frame_and_returns_a_series(alternating_sign):
    detector = Recorder()
    result = detector.detect(alternating_sign)
    assert isinstance(detector.detected_on, EvenlySpacedData)
    pd.testing.assert_frame_equal(
        detector.detected_on.frame, alternating_sign.to_frame()
    )
    pd.testing.assert_series_equal(result, alternating_sign > 0)


def test_detect_on_frame_returns_a_frame(alternating_sign):
    frame = pd.DataFrame({"a": alternating_sign, "b": -alternating_sign})
    detector = Recorder()
    result = detector.detect(frame)
    assert detector.detected_on.frame is frame
    pd.testing.assert_frame_equal(result, frame > 0)


# --- validate --------------------------------------------------------------------


def test_validate_turns_series_into_frame(alternating_sign):
    pd.testing.assert_frame_equal(
        Recorder().validate(alternating_sign), alternating_sign.to_frame()
    )


@pytest.mark.parametrize(
    "wrong",
    [[1.0, 2.0, 3.0], {"value": [1.0, 2.0, 3.0]}, np.array([1.0, 2.0, 3.0])],
    ids=["list", "dict", "array"],
)
@pytest.mark.parametrize("method", ["fit", "detect"])
def test_wrong_input_type(wrong, method):
    with pytest.raises(WrongInputDataTypeError):
        getattr(Recorder(), method)(wrong)


@pytest.mark.parametrize("method", ["fit", "detect"])
def test_duplicate_column_names(method, alternating_sign):
    frame = pd.concat([alternating_sign, alternating_sign], axis=1)
    with pytest.raises(ValueError, match="must be unique"):
        getattr(Recorder(), method)(frame)


# --- __str__, save and load ------------------------------------------------------


def test_str_is_class_name():
    assert str(Recorder()) == "Recorder"


@pytest.mark.parametrize("path_type", [Path, str])
def test_save_and_load(path_type, alternating_sign, tmp_path):
    detector = Recorder().fit(alternating_sign)
    path = path_type(tmp_path / "detector.joblib")
    detector.save(path)
    loaded = tsod.load(path)
    assert type(loaded) is Recorder
    pd.testing.assert_series_equal(loaded.fitted_on.series, alternating_sign)
