"""Tests of src/tsod/hampel.py.

Same sections as the classes in test_detectors.py: what the detector finds,
which indexes it accepts and refuses, and its invalid arguments.
"""

import subprocess
import sys
import textwrap

import pandas as pd
import pytest

from tsod import HampelDetector
from tsod.custom_exceptions import (
    InvalidArgumentError,
    NotIntegerError,
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)


class TestHampelDetector:
    def test_tsod_usable_without_numba(self):
        # Run in a separate interpreter, so that blocking numba does not affect other tests
        code = textwrap.dedent(
            """
            import sys
            sys.modules["numba"] = None  # simulate an environment without numba

            import pandas as pd
            import tsod

            data = pd.Series([1.0, 2.0, 100.0, 3.0])
            anomalies = tsod.RangeDetector(min_value=0.0, max_value=10.0).detect(data)
            assert anomalies.tolist() == [False, False, True, False]

            # Creating a HampelDetector works; only detection requires numba
            detector = tsod.HampelDetector()
            try:
                detector.detect(data)
            except ImportError as e:
                assert "numba" in str(e)
            else:
                raise AssertionError("HampelDetector.detect() should raise ImportError without numba")

            # A detector restored with tsod.load() behaves the same
            import os, tempfile
            path = os.path.join(tempfile.mkdtemp(), "hampel.joblib")
            detector.save(path)
            try:
                tsod.load(path).detect(data)
            except ImportError as e:
                assert "numba" in str(e)
            else:
                raise AssertionError("loaded HampelDetector.detect() should raise ImportError without numba")
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr

    def test_spike_is_flagged(self, smooth_with_spike):
        assert HampelDetector().detect(smooth_with_spike).iloc[24]

    def test_finds_spike_in_water_level(self, water_level):
        detector = HampelDetector(window_size=5, threshold=3).fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "spike"].all()

    # --- Index: evenly spaced only, the detector counts points ----------------

    @pytest.mark.parametrize(
        "index_name",
        [
            "range_index",
            "float_index",
            "datetime_index_across_dst",
            "timedelta_index",
            "period_index",
        ],
    )
    def test_accepts_evenly_spaced_index(
        self, index_name, request, smooth, smooth_with_spike
    ):
        index = request.getfixturevalue(index_name)
        expected = HampelDetector().fit(smooth).detect(smooth_with_spike)
        assert expected.iloc[24]  # the spike is flagged on the hourly index

        result = (
            HampelDetector()
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    def test_refuses_missing_timestamp(self, smooth, datetime_index_one_missing):
        with pytest.raises(UnevenSpacingError, match=r"most common step \(1h\)"):
            HampelDetector().detect(smooth.set_axis(datetime_index_one_missing))

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            HampelDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            HampelDetector().detect(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    def test_window_size_not_integer(self):
        with pytest.raises(NotIntegerError):
            HampelDetector(window_size=2.5)  # type: ignore[arg-type]

    def test_window_size_zero(self):
        with pytest.raises(InvalidArgumentError):
            HampelDetector(window_size=0)

    def test_negative_threshold(self):
        with pytest.raises(InvalidArgumentError):
            HampelDetector(threshold=-1)
