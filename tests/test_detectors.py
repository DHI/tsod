"""Tests of each detector in src/tsod/detectors.py: one class per detector.

Each class has the same sections: what the detector finds, which indexes it
accepts and refuses, and its invalid arguments.

The index tests use the index fixtures in conftest.py. Each detector is tested
on the indexes its `requires` accepts, and once for each kind of index it
refuses; the details of each error are tested in test_data_requirements.py.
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
    RangeDetector,
    RollingStandardDeviationDetector,
)
from tsod.base import Detector
from tsod.custom_exceptions import (
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
)


@pytest.fixture
def range_data_series():
    normal_data = np.array([0, np.nan, 1, 0, 2, np.nan, 3.14, 4])
    abnormal_data = np.array([-1.0, np.nan, 2.0, np.nan, 1.0, 0.0, 4.1, 10.0])
    expected_anomalies = np.array([True, False, False, False, False, False, True, True])
    time = pd.date_range(start="2020", periods=len(normal_data), freq="1h")
    return (
        pd.Series(normal_data, index=time),
        pd.Series(abnormal_data, index=time),
        expected_anomalies,
    )


@pytest.fixture
def constant_gradient_data_series():
    normal_data = np.array([0, np.nan, 1, 1.1, 1.4, 1.5555, 3.14, 4])
    abnormal_data = np.array([-1, 2.0, 2.1, 2.2, 2.3, 2.4, 4, 10])
    expected_anomalies = np.array([False, True, True, True, True, True, False, False])
    time = pd.date_range(start="2020", periods=len(normal_data), freq="1h")
    return (
        pd.Series(normal_data, index=time),
        pd.Series(abnormal_data, index=time),
        expected_anomalies,
    )


@pytest.fixture
def constant_data_series():
    normal_data = np.array([0, np.nan, 1, 1.1, 1.4, 1.5555, 3.14, 4])
    abnormal_data = np.array([-1, np.nan, 1, 1, 1, 1, 4, 10])
    expected_anomalies = np.array([False, False, True, True, True, True, False, False])
    time = pd.date_range(start="2020", periods=len(normal_data), freq="1h")
    return (
        pd.Series(normal_data, index=time),
        pd.Series(abnormal_data, index=time),
        expected_anomalies,
    )


class TestCombinedDetector:
    def test_fit(self, range_data_series):
        normal_data, abnormal_data, labels = range_data_series
        cd = CombinedDetector([ConstantValueDetector(), RangeDetector()])
        cd.fit(normal_data)

        anomalies = cd.detect(abnormal_data)
        assert all(anomalies == labels)

    def test_access_items(self):
        cd = CombinedDetector([ConstantValueDetector(), RangeDetector()])

        assert isinstance(cd[0], Detector)
        assert isinstance(cd[0], ConstantValueDetector)
        assert isinstance(cd[1], RangeDetector)
        assert isinstance(cd[-1], RangeDetector)

    def test_flags_what_any_detector_flags(self):
        combined = CombinedDetector(
            [
                RangeDetector(min_value=0, max_value=4),
                ConstantValueDetector(window_size=4, threshold=0.001),
                RollingStandardDeviationDetector(),
            ]
        )
        time = pd.date_range(start="2020", periods=8, freq="1h")

        # 5.0, 6.0 and -1.0 are out of range
        out_of_range = pd.Series(
            [np.nan, 2.0, 3.0, 5.0, 6.0, 2.0, 3.0, -1.0], index=time
        )
        expected = [False, False, False, True, True, False, False, True]
        assert combined.detect(out_of_range).tolist() == expected

        # four constant 2.0 values, and 5.0 is out of range
        constant = pd.Series([1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 4.0, 5.0], index=time)
        expected = [False, True, True, True, True, False, False, True]
        assert combined.detect(constant).tolist() == expected

    def test_spike_is_flagged(self, smooth, smooth_with_spike):
        detector = CombinedDetector([RangeDetector(), DiffDetector()]).fit(smooth)
        assert detector.detect(smooth_with_spike).iloc[24]

    def test_load_detector_saved_by_earlier_version(self):
        path = Path(__file__).parent / "data" / "combined.joblib"
        loaded = tsod.load(path)
        assert isinstance(loaded, CombinedDetector)

    def test_example_data(self):
        # example.csv is also used by the Getting started notebook and docs page
        path = Path(__file__).parent / "data" / "example.csv"
        series = pd.read_csv(path, parse_dates=True, index_col=0).iloc[:, 0]
        combined = CombinedDetector(
            [RangeDetector(max_value=2.0), ConstantValueDetector()]
        )
        # From 2000-01-05 03:59 the logger clock runs a minute early (one
        # 59-minute step). Both detectors accept uneven steps.
        result = combined.detect(series)
        assert result.dtype == bool
        pd.testing.assert_index_equal(result.index, series.index)
        assert result.any()

    # --- Index: as strict as its strictest detector, here Diff ----------------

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
        expected = (
            CombinedDetector([RangeDetector(), DiffDetector()])
            .fit(smooth)
            .detect(smooth_with_spike)
        )
        assert expected.iloc[24]  # the spike is flagged on the hourly index

        result = (
            CombinedDetector([RangeDetector(), DiffDetector()])
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    def test_refuses_missing_timestamp(self, smooth, datetime_index_one_missing):
        with pytest.raises(UnevenSpacingError, match=r'resample\("h"\)'):
            CombinedDetector([RangeDetector(), DiffDetector()]).detect(
                smooth.set_axis(datetime_index_one_missing)
            )

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            CombinedDetector([RangeDetector(), DiffDetector()]).detect(
                smooth.set_axis(unsorted_index)
            )

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            CombinedDetector([RangeDetector(), DiffDetector()]).detect(
                smooth.set_axis(date_string_index)
            )

    # --- Invalid arguments ----------------------------------------------------

    def test_wrong_type(self):
        with pytest.raises(ValueError):
            CombinedDetector([ConstantValueDetector, RangeDetector()])  # type: ignore  # noqa


class TestRangeDetector:
    def test_min_max(self, range_data_series):
        data, _, _ = range_data_series

        detector = RangeDetector(0, 2)
        anomalies = detector.detect(data)
        expected_anomalies = [False, False, False, False, False, False, True, True]
        assert isinstance(anomalies, pd.Series)
        assert len(anomalies) == len(data)
        assert sum(anomalies) == 2
        assert (anomalies == expected_anomalies).all()

    def test_only_min_or_max(self, range_data_series):
        data, _, _ = range_data_series

        anomalies = RangeDetector(min_value=3).detect(data)
        assert sum(anomalies) == 4

        anomalies = RangeDetector(max_value=3).detect(data)
        assert sum(anomalies) == 2

    def test_quantiles(self):
        rng = np.random.default_rng(42)

        train = rng.normal(size=1000)
        test = rng.normal(size=1000)

        train[42] = -6.5
        train[560] = 10.5

        test[142] = -4.5
        test[960] = 5.5

        normal_data_incl_two_outliers = pd.Series(train)
        test_data = pd.Series(test)

        # all test data is within range of train data, no anomalies detected
        nqdetector = RangeDetector().fit(normal_data_incl_two_outliers)
        detected_anomalies = nqdetector.detect(test_data)
        assert sum(detected_anomalies) == 0

        # exclude extreme values
        detector = RangeDetector(quantiles=[0.001, 0.999]).fit(
            normal_data_incl_two_outliers
        )
        detected_anomalies = detector.detect(test_data)
        assert sum(detected_anomalies) == 2
        assert detector._min > normal_data_incl_two_outliers.min()
        assert detector._max < normal_data_incl_two_outliers.max()

    def test_spike_is_flagged(self, smooth, smooth_with_spike):
        detector = RangeDetector().fit(smooth)
        assert detector.detect(smooth_with_spike).iloc[24]

    def test_finds_out_of_range_and_spike_in_water_level(self, water_level):
        detector = RangeDetector().fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "out_of_range"].all()
        assert flagged[water_level["anomaly"] == "spike"].all()

    # --- Index: ignored, each value is checked on its own ---------------------

    @pytest.mark.parametrize(
        "index_name",
        [
            "range_index",
            "float_index",
            "datetime_index_across_dst",
            "timedelta_index",
            "period_index",
            "datetime_index_one_missing",
            "unsorted_index",
            "date_string_index",
        ],
    )
    def test_accepts_any_index(self, index_name, request, smooth, smooth_with_spike):
        index = request.getfixturevalue(index_name)
        expected = RangeDetector().fit(smooth).detect(smooth_with_spike)
        assert expected.iloc[24]  # the spike is flagged on the hourly index

        result = (
            RangeDetector()
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    # --- Invalid arguments ----------------------------------------------------

    def test_quantiles_outside_0_1(self):
        with pytest.raises(ValueError):
            RangeDetector(quantiles=[-0.1, 1.0])

    def test_min_above_max(self):
        with pytest.raises(ValueError):
            RangeDetector(min_value=2.0, max_value=1.0)


class TestDiffDetector:
    def test_fit(self, range_data_series):
        normal_data, abnormal_data, expected_anomalies = range_data_series

        detector = DiffDetector().fit(normal_data)
        detected_anomalies = detector.detect(abnormal_data)
        assert sum(detected_anomalies) == 2

    def test_fit_negative_direction(self, range_data_series):
        normal_data, abnormal_data, _ = range_data_series
        normal_data.iloc[:] = [0, 1, 2, 3, 4, 5, 6, 7]
        detector = DiffDetector(direction="negative").fit(
            normal_data
        )  # pos max=2, neg_max=-1
        abnormal_data.iloc[4] = 2.0  # neg jump iloc[4->5] with -2
        detected_anomalies = detector.detect(abnormal_data)
        expected_is_anomaly = np.array(
            [False, False, False, False, False, True, False, False]
        )
        assert all(detected_anomalies.values == expected_is_anomaly)

    def test_fit_positive_direction_on_all_negative(self, range_data_series):
        normal_data, abnormal_data, _ = range_data_series
        normal_data.iloc[:] = [0, -1, -2, -3, -4, -5, -6, -7]
        detector = DiffDetector(direction="positive").fit(
            normal_data
        )  # max_diff set to 0
        detected_anomalies = detector.detect(abnormal_data)
        expected_is_anomaly = np.array(
            [False, False, False, False, False, False, True, True]
        )
        assert all(detected_anomalies.values == expected_is_anomaly)

    def test_spike_is_flagged(self, smooth, smooth_with_spike):
        detector = DiffDetector().fit(smooth)
        assert detector.detect(smooth_with_spike).iloc[24]

    def test_finds_spike_in_water_level(self, water_level):
        detector = DiffDetector().fit(water_level["clean"])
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
        expected = DiffDetector().fit(smooth).detect(smooth_with_spike)
        assert expected.iloc[24]  # the spike is flagged on the hourly index

        result = (
            DiffDetector()
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    def test_refuses_missing_timestamp(self, smooth, datetime_index_one_missing):
        with pytest.raises(UnevenSpacingError, match=r'resample\("h"\)'):
            DiffDetector().detect(smooth.set_axis(datetime_index_one_missing))

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            DiffDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            DiffDetector().detect(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            DiffDetector(direction="up")


class TestRollingStandardDeviationDetector:
    def test_fit_and_max_std(self):
        rng = np.random.default_rng(42)
        normal_data = pd.Series(rng.normal(scale=1.0, size=1000)) + 10.0 * np.sin(
            np.linspace(0, 10, num=1000)
        )
        abnormal_data = pd.Series(rng.normal(scale=2.0, size=100))

        all_data = pd.concat([normal_data, abnormal_data], ignore_index=True)

        detector = RollingStandardDeviationDetector()
        anomalies = detector.detect(normal_data)
        assert sum(anomalies) == 0

        detector.fit(normal_data)
        anomalies = detector.detect(normal_data)
        assert sum(anomalies) == 0

        anomalies = detector.detect(all_data)
        assert sum(anomalies) > 0

        # Manual specification
        detector = RollingStandardDeviationDetector(max_std=2.0)
        anomalies = detector.detect(normal_data)
        assert sum(anomalies) == 0

        anomalies = detector.detect(all_data)
        assert sum(anomalies) > 0

    def test_spike_is_flagged(self, smooth, smooth_with_spike):
        detector = RollingStandardDeviationDetector().fit(smooth)
        assert detector.detect(smooth_with_spike).iloc[24]

    def test_finds_noise_in_water_level(self, water_level):
        detector = RollingStandardDeviationDetector(window_size=6)
        detector.fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "noise"].all()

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
        expected = (
            RollingStandardDeviationDetector().fit(smooth).detect(smooth_with_spike)
        )
        assert expected.iloc[24]  # the spike is flagged on the hourly index

        result = (
            RollingStandardDeviationDetector()
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    def test_refuses_missing_timestamp(self, smooth, datetime_index_one_missing):
        with pytest.raises(UnevenSpacingError, match=r'resample\("h"\)'):
            RollingStandardDeviationDetector().detect(
                smooth.set_axis(datetime_index_one_missing)
            )

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            RollingStandardDeviationDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            RollingStandardDeviationDetector().detect(
                smooth.set_axis(date_string_index)
            )

    # --- Invalid arguments ----------------------------------------------------

    def test_window_size_below_2(self):
        with pytest.raises(ValueError):
            RollingStandardDeviationDetector(window_size=1)


class TestConstantValueDetector:
    def test_window_size(self, constant_data_series):
        good_data, abnormal_data, _ = constant_data_series

        detector = ConstantValueDetector(2, 0.0001)
        anomalies = detector.detect(good_data)

        assert len(anomalies) == len(good_data)
        assert sum(anomalies) == 0

        detector = ConstantValueDetector(3, 0.0001)
        anomalies = detector.detect(abnormal_data)

        assert len(anomalies) == len(abnormal_data)
        assert sum(anomalies) == 4

        detector = ConstantValueDetector(4, 0.0001)
        anomalies = detector.detect(abnormal_data)

        assert len(anomalies) == len(abnormal_data)
        assert sum(anomalies) == 4

    def test_large_threshold(self, constant_data_series):
        good_data, abnormal_data, _ = constant_data_series

        detector = ConstantValueDetector(2, 0.1)
        anomalies = detector.detect(good_data)

        assert len(anomalies) == len(good_data)
        assert sum(anomalies) == 0

        detector = ConstantValueDetector(window_size=3, threshold=3)
        anomalies = detector.detect(abnormal_data)

        assert len(anomalies) == len(abnormal_data)
        assert [False, False, True, True, True, True, True, False] == anomalies.tolist()

    def test_edge_cases(self, constant_data_series):
        # Edge case: window size larger than data length
        _, abnormal_data, _ = constant_data_series
        detector = ConstantValueDetector(window_size=20, threshold=0.0001)
        anomalies = detector.detect(abnormal_data)
        assert len(anomalies) == len(abnormal_data)
        assert sum(anomalies) == 0

        # Empty series
        empty_data = pd.Series([], dtype=float)
        detector = ConstantValueDetector(window_size=3, threshold=0.0001)
        anomalies = detector.detect(empty_data)
        assert len(anomalies) == 0

    def test_finds_constant_in_water_level(self, water_level):
        detector = ConstantValueDetector(window_size=6, threshold=1e-4)
        detector.fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "constant"].all()

    # --- Index: sorted; steps may vary, the detector compares neighbours -----

    @pytest.mark.parametrize(
        "index_name",
        [
            "range_index",
            "float_index",
            "datetime_index_across_dst",
            "timedelta_index",
            "period_index",
            "datetime_index_one_missing",
        ],
    )
    def test_accepts_sorted_index(self, index_name, request, smooth):
        index = request.getfixturevalue(index_name)
        data = smooth.copy()
        data.iloc[20:25] = 1.0  # five constant values
        expected = ConstantValueDetector().detect(data)
        assert expected.iloc[20:25].all()

        result = ConstantValueDetector().detect(data.set_axis(index))
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            ConstantValueDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            ConstantValueDetector().detect(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    def test_window_size_below_2(self):
        with pytest.raises(ValueError):
            ConstantValueDetector(window_size=1)

    def test_negative_threshold(self):
        with pytest.raises(ValueError):
            ConstantValueDetector(threshold=-1)


class TestConstantGradientDetector:
    def test_window_size(self, constant_gradient_data_series):
        good_data, abnormal_data, _ = constant_gradient_data_series

        detector = ConstantGradientDetector(3)
        anomalies = detector.detect(good_data)

        assert len(anomalies) == len(good_data)
        assert sum(anomalies) == 0

        detector = ConstantGradientDetector(3)
        anomalies = detector.detect(abnormal_data)

        assert len(anomalies) == len(abnormal_data)
        assert sum(anomalies) == 5

    def test_finds_interpolated_in_water_level(self, water_level):
        detector = ConstantGradientDetector(window_size=10).fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "interpolated"].all()

    # --- Index: sorted; steps may vary, gradients use the time between points

    def test_non_uniform_dt(self):
        ind = pd.DatetimeIndex(
            [
                "2020-01-01 01:00:30",
                "2020-01-01 01:01:00",
                "2020-01-01 01:02:00",
                "2020-01-01 01:03:00",
                "2020-01-01 01:04:30",
            ]
        )
        x = pd.Series(index=ind, data=[30, 60, 120, 180, 270])
        anoms = ConstantGradientDetector(window_size=2).detect(x)
        assert anoms.sum() == 5

    @pytest.mark.xfail(
        reason="PR #98: the threshold is absolute on gradients per second, "
        "so slow changes look constant",
        strict=True,
    )
    def test_monthly_data_gives_no_alarms(self, smooth):
        monthly = smooth.set_axis(pd.date_range("2020-01-01", periods=48, freq="MS"))
        assert not ConstantGradientDetector().detect(monthly).any()

    @pytest.mark.parametrize(
        "index_name",
        [
            "range_index",
            "float_index",
            "datetime_index_across_dst",
            "timedelta_index",
            "period_index",
            "datetime_index_one_missing",
        ],
    )
    def test_accepts_sorted_index(self, index_name, request, smooth):
        index = request.getfixturevalue(index_name)
        data = smooth.copy()
        data.iloc[20:25] = np.arange(5.0)  # five points on a straight line
        result = ConstantGradientDetector().detect(data.set_axis(index))
        pd.testing.assert_index_equal(result.index, index)
        assert result.dtype == bool
        assert result.iloc[20:24].all()

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            ConstantGradientDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            ConstantGradientDetector().detect(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    def test_window_size_below_2(self):
        with pytest.raises(ValueError):
            ConstantGradientDetector(window_size=1)


class TestGradientDetector:
    def test_constant_gradient(self, constant_gradient_data_series):
        good_data, _, _ = constant_gradient_data_series

        detector = GradientDetector(1.0)
        anomalies = detector.detect(good_data)

        assert len(anomalies) == len(good_data)
        assert sum(anomalies) == 0

    def test_sudden_jump(self):
        # fmt: off
        normal_data = np.array([-0.5, -0.6, 0.6, 0.6, 0.1, 0.6, 0.4, 0.8, 0.7, 1.5,
                                1.6, 1.1, 0.3, 2.1, 0.7, 0.3, -1.7, -0.3, 0.0, -1.0])
        abnormal_data = np.array([-0.5, -1.5, 1.5, 0.6, 0.1, 0.6, 0.4, 0.8, 0.7, 1.5,
                                  1.6, 1.1, 0.3, 2.1, 0.7, 0.3, -1.7, -0.3, 0.0, -1.0])
        # fmt: on

        expected_anomalies = np.repeat(False, len(normal_data))
        expected_anomalies[2] = True
        time = pd.date_range(start="2020", periods=len(normal_data), freq="1h")

        normal_data = pd.Series(normal_data, index=time)
        abnormal_data = pd.Series(abnormal_data, index=time)

        detector = GradientDetector()

        anomalies = detector.detect(normal_data)
        assert sum(anomalies) == 0

        # Default is to accept any gradient
        anomalies = detector.detect(abnormal_data)
        assert sum(anomalies) == 0

        # Max gradient 2.0/h
        detector.fit(normal_data)
        anomalies = detector.detect(abnormal_data)
        assert sum(anomalies) == 1

        # Fit and detect with direction positive
        detector = GradientDetector(direction="positive")
        detector.fit(normal_data)  # max 1.7
        anomalies = detector.detect(abnormal_data)
        assert detector._max_gradient * 3600 == normal_data.diff().max()
        assert sum(anomalies) == 1
        assert anomalies.iloc[2] is np.True_

        # Fit and detect with direction negative
        detector = GradientDetector(direction="negative")
        detector.fit(normal_data)  # min -1.4
        anomalies = detector.detect(abnormal_data)
        assert detector._max_gradient * 3600 == -normal_data.diff().min()
        assert sum(anomalies) == 0

    def test_spike_is_flagged(self, smooth, smooth_with_spike):
        detector = GradientDetector().fit(smooth)
        assert detector.detect(smooth_with_spike).iloc[24]

    def test_finds_spike_in_water_level(self, water_level):
        detector = GradientDetector().fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "spike"].all()

    # --- Index: sorted; steps may vary, gradients use the time between points

    def test_uneven_steps(self, smooth):
        # Missing samples: the gradient uses the time between points
        data = smooth.drop(smooth.index[[5, 6, 20, 35]])
        assert not GradientDetector().fit(data).detect(data).any()

    def test_range_index_is_per_step(self):
        data = pd.Series([0.0, 1.0, 2.0, 10.0, 11.0])
        anomalies = GradientDetector(max_gradient=2.0).detect(data)
        assert anomalies.tolist() == [False, False, False, True, False]

    def test_numeric_index_is_per_index_unit(self):
        # Steps of 1, 2, 1 and 5 index units with a rate of 1 per unit,
        # except the jump at 4.0
        data = pd.Series([0.0, 1.0, 3.0, 20.0, 15.0], index=[0.0, 1.0, 3.0, 4.0, 9.0])
        anomalies = GradientDetector(max_gradient=1.5).detect(data)
        assert anomalies.tolist() == [False, False, False, True, False]

    def test_timedelta_index_is_per_second(self):
        index = pd.to_timedelta([0, 10, 20], unit="s")
        data = pd.Series([0.0, 10.0, 100.0], index=index)
        anomalies = GradientDetector(max_gradient=5.0).detect(data)
        assert anomalies.tolist() == [False, False, True]

    def test_period_index_is_per_period(self):
        # A missing month makes one step two periods long
        index = pd.PeriodIndex(["2020-01", "2020-02", "2020-04", "2020-05"], freq="M")
        data = pd.Series([0.0, 1.0, 3.0, 10.0], index=index)
        anomalies = GradientDetector(max_gradient=1.5).detect(data)
        assert anomalies.tolist() == [False, False, False, True]

    def test_period_index_with_a_multiple_is_per_base_unit(self):
        # "2h" periods: the gradient is per hour, so a rise of 2 per period is 1
        index = pd.period_range("2020-01-01", periods=3, freq="2h")
        data = pd.Series([0.0, 2.0, 6.0], index=index)
        anomalies = GradientDetector(max_gradient=1.5).detect(data)
        assert anomalies.tolist() == [False, False, True]

    def test_fit_on_range_index_is_per_step(self):
        normal = pd.Series([0.0, 1.0, 3.0, 4.0])
        detector = GradientDetector().fit(normal)
        assert detector._max_gradient == 2.0

    @pytest.mark.parametrize(
        "index_name",
        [
            "range_index",
            "float_index",
            "datetime_index_across_dst",
            "timedelta_index",
            "period_index",
            "datetime_index_one_missing",
        ],
    )
    def test_accepts_sorted_index(self, index_name, request, smooth, smooth_with_spike):
        index = request.getfixturevalue(index_name)
        result = (
            GradientDetector()
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.iloc[24]

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            GradientDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            GradientDetector().detect(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            GradientDetector(direction="up")
