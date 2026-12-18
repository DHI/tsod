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
    SeasonalProfileDetector,
)
from tsod.base import Detector
from tsod.custom_exceptions import (
    GridMismatchError,
    InvalidArgumentError,
    NotFittedError,
    NotIntegerError,
    UnevenSpacingError,
    UnsortedIndexError,
    UnsupportedIndexError,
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

    def test_load_detector_saved_by_earlier_version(self):
        path = Path(__file__).parent / "data" / "combined.joblib"
        loaded = tsod.load(path)
        assert isinstance(loaded, CombinedDetector)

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

    @pytest.mark.parametrize(
        ("kwargs", "n_flagged"),
        [({"min_value": 3}, 4), ({"max_value": 3}, 2)],
        ids=["min_only", "max_only"],
    )
    def test_only_min_or_max(self, kwargs, n_flagged, range_data_series):
        data, _, _ = range_data_series
        assert RangeDetector(**kwargs).detect(data).sum() == n_flagged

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

    @pytest.mark.parametrize(
        "kwargs",
        [{"quantiles": [-0.1, 1.0]}, {"min_value": 2.0, "max_value": 1.0}],
        ids=["quantiles_outside_0_1", "min_above_max"],
    )
    def test_invalid_arguments(self, kwargs):
        with pytest.raises(ValueError):
            RangeDetector(**kwargs)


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

    def test_jump_is_per_sample_whatever_the_time_between(self):
        index = pd.to_datetime(
            [
                "2020-01-01 00:00",
                "2020-01-01 00:10",
                "2020-01-02 00:00",
                "2020-01-02 00:10",
            ]
        )
        data = pd.Series([0.0, 0.1, 5.0, 5.1], index=index)  # jumps across a day
        result = DiffDetector(max_diff=1.0).detect(data)
        assert result.tolist() == [False, False, True, False]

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
    def test_accepts_sorted_index(self, index_name, request, smooth, smooth_with_spike):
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

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            DiffDetector().detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            DiffDetector().detect(smooth.set_axis(date_string_index))

    # --- Fit on too little data -----------------------------------------------

    def test_fit_on_one_point_raises(self):
        with pytest.raises(ValueError, match="got 1 point, 1 finite"):
            DiffDetector().fit(pd.Series([1.0]))

    @pytest.mark.parametrize("direction", ["both", "positive", "negative"])
    def test_fit_without_consecutive_values_raises(self, direction):
        data = pd.Series([1.0, np.nan, 2.0, np.nan, 3.0])
        with pytest.raises(ValueError, match="at least 2 consecutive finite"):
            DiffDetector(direction=direction).fit(data)

    # --- Invalid arguments ----------------------------------------------------

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            DiffDetector(direction="up")


class TestRollingStandardDeviationDetector:
    @pytest.mark.parametrize(
        ("max_std", "fit"),
        [(np.inf, True), (2.0, False)],
        ids=["fitted", "max_std"],
    )
    def test_flags_noisier_data(self, max_std, fit):
        rng = np.random.default_rng(42)
        normal_data = pd.Series(rng.normal(scale=1.0, size=1000)) + 10.0 * np.sin(
            np.linspace(0, 10, num=1000)
        )
        abnormal_data = pd.Series(rng.normal(scale=2.0, size=100))
        all_data = pd.concat([normal_data, abnormal_data], ignore_index=True)

        detector = RollingStandardDeviationDetector(max_std=max_std)
        if fit:
            detector.fit(normal_data)

        assert not detector.detect(normal_data).any()
        assert detector.detect(all_data).any()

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
        with pytest.raises(UnevenSpacingError, match=r"most common step \(1h\)"):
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

    # --- Fit on too little data -----------------------------------------------

    def test_fit_on_fewer_points_than_window_raises(self, smooth):
        with pytest.raises(ValueError, match="at least 10 consecutive finite"):
            RollingStandardDeviationDetector(window_size=10).fit(smooth.iloc[:9])

    def test_fit_without_a_full_window_raises(self, smooth):
        data = smooth.copy()
        data.iloc[4::5] = np.nan  # a NaN in every window of 10
        with pytest.raises(ValueError, match="got 48 points, 39 finite"):
            RollingStandardDeviationDetector(window_size=10).fit(data)

    # --- Invalid arguments ----------------------------------------------------

    def test_window_size_below_2(self):
        with pytest.raises(ValueError):
            RollingStandardDeviationDetector(window_size=1)


class TestConstantValueDetector:
    @pytest.mark.parametrize(
        ("window_size", "series", "n_flagged"),
        [
            (2, "normal", 0),  # no two neighbours are equal
            (3, "abnormal", 4),  # the four 1.0 values
            (4, "abnormal", 4),  # still the four 1.0 values
            (5, "abnormal", 0),  # four constant values are fewer than the window
            (20, "abnormal", 0),  # window longer than the data
        ],
    )
    def test_window_size(self, window_size, series, n_flagged, constant_data_series):
        normal_data, abnormal_data, _ = constant_data_series
        data = {"normal": normal_data, "abnormal": abnormal_data}[series]

        anomalies = ConstantValueDetector(window_size, threshold=0.0001).detect(data)

        assert len(anomalies) == len(data)
        assert anomalies.sum() == n_flagged

    @pytest.mark.parametrize(
        ("window_size", "threshold", "series", "expected"),
        [
            (2, 0.1, "normal", [False] * 8),
            (3, 3, "abnormal", [False, False, True, True, True, True, True, False]),
        ],
    )
    def test_large_threshold(
        self, window_size, threshold, series, expected, constant_data_series
    ):
        normal_data, abnormal_data, _ = constant_data_series
        data = {"normal": normal_data, "abnormal": abnormal_data}[series]

        anomalies = ConstantValueDetector(window_size, threshold).detect(data)

        assert anomalies.tolist() == expected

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

    @pytest.mark.parametrize(
        "kwargs",
        [{"window_size": 1}, {"threshold": -1}],
        ids=["window_size_below_2", "negative_threshold"],
    )
    def test_invalid_arguments(self, kwargs):
        with pytest.raises(ValueError):
            ConstantValueDetector(**kwargs)


class TestConstantGradientDetector:
    @pytest.mark.parametrize(
        ("series", "n_flagged"),
        [("normal", 0), ("abnormal", 5)],
    )
    def test_window_size(self, series, n_flagged, constant_gradient_data_series):
        normal_data, abnormal_data, _ = constant_gradient_data_series
        data = {"normal": normal_data, "abnormal": abnormal_data}[series]

        anomalies = ConstantGradientDetector(3).detect(data)

        assert len(anomalies) == len(data)
        assert anomalies.sum() == n_flagged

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

    def test_default_flags_nothing(self, smooth_with_spike):
        # max_gradient defaults to inf
        assert not GradientDetector().detect(smooth_with_spike).any()

    @pytest.mark.parametrize(
        ("direction", "max_per_hour", "flagged"),
        [
            ("both", 2.0, [2]),  # largest change: the drop of 2.0
            ("positive", 1.8, [2]),  # largest rise: 1.8
            ("negative", 2.0, []),  # largest drop: 2.0; the jump to 1.5 is a rise
        ],
    )
    def test_fit_sets_threshold_per_direction(self, direction, max_per_hour, flagged):
        time = pd.date_range("2020", periods=20, freq="1h")
        # fmt: off
        normal = pd.Series([-0.5, -0.6, 0.6, 0.6, 0.1, 0.6, 0.4, 0.8, 0.7, 1.5,
                            1.6, 1.1, 0.3, 2.1, 0.7, 0.3, -1.7, -0.3, 0.0, -1.0], index=time)
        # fmt: on
        abnormal = normal.copy()
        abnormal.iloc[1] = -1.5  # a rise of 3.0 into point 2
        abnormal.iloc[2] = 1.5

        detector = GradientDetector(direction=direction).fit(normal)

        assert detector._max_gradient * 3600 == pytest.approx(max_per_hour)
        assert np.flatnonzero(detector.detect(abnormal)).tolist() == flagged

    def test_spike_is_flagged(self, smooth, smooth_with_spike):
        detector = GradientDetector().fit(smooth)
        assert detector.detect(smooth_with_spike).iloc[24]

    def test_finds_spike_in_water_level(self, water_level):
        detector = GradientDetector().fit(water_level["clean"])
        flagged = detector.detect(water_level["water_level"])
        assert flagged[water_level["anomaly"] == "spike"].all()

    # --- Index: sorted; steps may vary, gradients use the time between points

    def test_gradient_uses_the_time_across_a_gap(self, datetime_index_one_missing):
        # Rises 1 per hour of time, so 2 across the two-hour gap. Counted per
        # step, the gap would give the largest gradient, 2 per hour.
        hours = (
            datetime_index_one_missing - datetime_index_one_missing[0]
        ) / pd.Timedelta("1h")
        rising = pd.Series(hours, index=datetime_index_one_missing)
        detector = GradientDetector().fit(rising)
        assert detector._max_gradient == pytest.approx(1 / 3600)

    @pytest.mark.parametrize(
        ("index_name", "per_unit"),
        [
            ("range_index", 1.0),  # per step
            ("float_index", 10.0),  # steps of 0.1 index units
            ("timedelta_index", 0.1),  # steps of 10 s, per second
            ("datetime_index_across_dst", 1 / 3600),  # hourly, per second
            ("period_index", 1.0),  # hourly periods, per hour
            ("period_index_2h", 0.5),  # 2h periods, per hour (the base unit)
        ],
    )
    def test_gradient_per_index_unit(self, index_name, per_unit, request):
        index = request.getfixturevalue(index_name)
        rising = pd.Series(np.arange(48.0), index=index)  # rises 1 per step
        detector = GradientDetector().fit(rising)
        assert detector._max_gradient == pytest.approx(per_unit)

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

    # --- Fit on too little data -----------------------------------------------

    def test_fit_on_one_point_raises(self, smooth):
        with pytest.raises(ValueError, match="at least 2 consecutive finite"):
            GradientDetector().fit(smooth.iloc[:1])

    # --- Invalid arguments ----------------------------------------------------

    def test_invalid_direction(self):
        with pytest.raises(ValueError):
            GradientDetector(direction="up")


class TestSeasonalProfileDetector:
    # daily_cycle is hourly, so a day is 24 steps
    def test_flags_daytime_level_held_through_the_night(self, daily_cycle):
        # The night minimum of day 7 (hours 15-21, values 5-7) stays at 12 instead.
        # Each value is normal for the series overall, but not at that time of day.
        night_hours = np.arange(7 * 24 + 15, 7 * 24 + 22)
        flow = daily_cycle.copy()
        flow[night_hours] = 12.0

        anomalies = SeasonalProfileDetector(period=24).fit(daily_cycle).detect(flow)

        assert anomalies[night_hours].all()

    def test_flags_anomaly_repeated_every_cycle(self, daily_cycle):
        # Without fit, a value repeated in every cycle would become the slot median
        every_hour_3 = np.arange(3, len(daily_cycle), 24)
        flow = daily_cycle.copy()
        flow[every_hour_3] += 3.0

        anomalies = SeasonalProfileDetector(period=24).fit(daily_cycle).detect(flow)

        assert anomalies[every_hour_3].all()

    def test_detects_a_single_value(self, daily_cycle):
        detector = SeasonalProfileDetector(period=24).fit(daily_cycle.iloc[: 7 * 24])
        night_value_at_day_level = daily_cycle.iloc[[10 * 24 + 18]] + 8.0

        assert detector.detect(night_value_at_day_level).all()

    def test_perfectly_repeating_cycle_has_no_anomalies(self):
        flow = pd.Series(np.tile([1.0, 3.0, 2.0, 5.0], 10))
        assert not SeasonalProfileDetector(period=4).fit(flow).detect(flow).any()

    @pytest.mark.parametrize(
        ("direction", "expect_high_flagged", "expect_low_flagged"),
        [
            ("both", True, True),
            ("positive", True, False),
            ("negative", False, True),
        ],
    )
    def test_direction_selects_which_deviations_are_flagged(
        self, daily_cycle, direction, expect_high_flagged, expect_low_flagged
    ):
        high_index, low_index = 3 * 24 + 5, 9 * 24 + 5
        flow = daily_cycle.copy()
        flow[high_index] += 3.0
        flow[low_index] -= 3.0

        detector = SeasonalProfileDetector(period=24, direction=direction)
        anomalies = detector.fit(daily_cycle).detect(flow)

        assert anomalies[high_index] == expect_high_flagged
        assert anomalies[low_index] == expect_low_flagged

    def test_missing_values_are_not_anomalies(self, daily_cycle):
        missing_index, anomaly_index = 4 * 24 + 2, 8 * 24 + 2
        flow = daily_cycle.copy()
        flow[missing_index] = np.nan
        flow[anomaly_index] += 3.0

        anomalies = SeasonalProfileDetector(period=24).fit(daily_cycle).detect(flow)

        assert not anomalies[missing_index]
        assert anomalies[anomaly_index]

    def test_spread_is_shared_by_all_slots(self, daily_cycle):
        # Hour 4 is almost noise-free, so a deviation of 0.2 is large for that hour
        # alone, but small compared with the noise level of the whole cycle (0.1).
        flow = daily_cycle.copy()
        flow[np.arange(4, len(flow), 24)] = 10.0
        deviating = flow.copy()
        deviating[6 * 24 + 4] = 10.2

        anomalies = SeasonalProfileDetector(period=24).fit(flow).detect(deviating)

        assert not anomalies[6 * 24 + 4]

    def test_any_deviation_from_a_perfectly_repeating_cycle_is_an_anomaly(self):
        flow = pd.Series(np.tile([1.0, 2.0], 10))
        deviating = flow.copy()
        deviating[6] = 1.5

        anomalies = SeasonalProfileDetector(period=2).fit(flow).detect(deviating)

        assert anomalies[anomalies].index.tolist() == [6]

    def test_detect_before_fit_raises(self, daily_cycle):
        with pytest.raises(NotFittedError):
            SeasonalProfileDetector(period=24).detect(daily_cycle)

    def test_fit_on_fewer_than_four_cycles_raises(self, daily_cycle):
        with pytest.raises(ValueError, match="slot 0 has 3"):
            SeasonalProfileDetector(period=24).fit(daily_cycle.iloc[: 3 * 24])

    def test_fit_with_missing_values_in_a_slot_raises(self, daily_cycle):
        four_cycles = daily_cycle.iloc[: 4 * 24].copy()
        four_cycles[24 + 5] = np.nan

        with pytest.raises(ValueError, match="slot 5 has 3"):
            SeasonalProfileDetector(period=24).fit(four_cycles)

    # --- Grid: slots come from the index values, on the grid of the fit data ---

    @pytest.fixture
    def hourly_detector(self, daily_cycle):
        """Fitted on the first 7 days of daily_cycle, on an hourly DatetimeIndex."""
        index = pd.date_range("2020-01-01", periods=len(daily_cycle), freq="h")
        return SeasonalProfileDetector(period=24).fit(
            daily_cycle.set_axis(index).iloc[: 7 * 24]
        )

    @pytest.fixture
    def hourly_flow(self, daily_cycle):
        """daily_cycle on an hourly DatetimeIndex, with a daytime value at 18:00 on day 10."""
        index = pd.date_range("2020-01-01", periods=len(daily_cycle), freq="h")
        flow = daily_cycle.set_axis(index)
        flow.iloc[10 * 24 + 18] += 8.0
        return flow

    def test_batch_starting_mid_cycle_uses_the_slots_of_the_fit_data(
        self, hourly_detector, hourly_flow
    ):
        batch = hourly_flow.iloc[10 * 24 + 7 : 10 * 24 + 20]

        anomalies = hourly_detector.detect(batch)

        assert anomalies[hourly_flow.index[10 * 24 + 18]]
        pd.testing.assert_series_equal(
            anomalies, hourly_detector.detect(hourly_flow)[batch.index]
        )

    def test_batch_before_the_fit_data(self, hourly_detector, hourly_flow):
        batch = hourly_flow.iloc[10 * 24 :]
        thirty_days_earlier = batch.set_axis(batch.index - pd.Timedelta(days=30))

        anomalies = hourly_detector.detect(thirty_days_earlier)

        assert anomalies.iloc[18]
        assert anomalies.tolist() == hourly_detector.detect(batch).tolist()

    def test_gaps_in_the_batch_do_not_shift_the_slots(
        self, hourly_detector, hourly_flow
    ):
        batch = hourly_flow.iloc[10 * 24 :]
        with_gaps = batch.drop(batch.index[[2, 5, 6, 11]])

        anomalies = hourly_detector.detect(with_gaps)

        pd.testing.assert_series_equal(
            anomalies, hourly_detector.detect(batch)[with_gaps.index]
        )

    def test_coarser_grid_that_is_a_multiple_of_the_step(
        self, hourly_detector, hourly_flow
    ):
        every_2_hours = hourly_flow.iloc[10 * 24 :: 2]

        anomalies = hourly_detector.detect(every_2_hours)

        assert anomalies[hourly_flow.index[10 * 24 + 18]]
        pd.testing.assert_series_equal(
            anomalies, hourly_detector.detect(hourly_flow)[every_2_hours.index]
        )

    def test_refuses_grid_shifted_by_half_a_step(self, hourly_detector, hourly_flow):
        shifted = hourly_flow.shift(30, freq="min")
        with pytest.raises(GridMismatchError, match="steps of 1h"):
            hourly_detector.detect(shifted)

    def test_refuses_finer_step(self, hourly_detector, hourly_flow):
        every_30_min = hourly_flow.resample("30min").interpolate()
        with pytest.raises(GridMismatchError, match="of 671 index values are"):
            hourly_detector.detect(every_30_min)

    def test_refuses_a_single_value_off_the_grid(self, hourly_detector, hourly_flow):
        batch = hourly_flow.iloc[10 * 24 :]
        jittered = batch.set_axis(
            batch.index.where(
                batch.index != batch.index[3], batch.index[3] + pd.Timedelta("1s")
            )
        )
        with pytest.raises(GridMismatchError, match="1 of 96 index values is"):
            hourly_detector.detect(jittered)

    def test_refuses_another_kind_of_index(self, hourly_detector, hourly_flow):
        with pytest.raises(GridMismatchError, match="RangeIndex|numeric index"):
            hourly_detector.detect(hourly_flow.reset_index(drop=True))

    def test_refuses_another_period_frequency(self, daily_cycle):
        hourly = daily_cycle.set_axis(
            pd.period_range("2020-01-01", periods=len(daily_cycle), freq="h")
        )
        detector = SeasonalProfileDetector(period=24).fit(hourly)
        daily = hourly.iloc[:20].set_axis(
            pd.period_range("2020-01-01", periods=20, freq="D")
        )
        with pytest.raises(GridMismatchError, match="freq h"):
            detector.detect(daily)

    def test_float_index_far_from_the_fit_data(self, daily_cycle):
        index = pd.Index(np.arange(len(daily_cycle)) * 0.1)
        flow = daily_cycle.set_axis(index)
        detector = SeasonalProfileDetector(period=24).fit(flow.iloc[: 7 * 24])
        batch = flow.iloc[10 * 24 :].copy()
        batch.iloc[18] += 8.0
        cycles_later = batch.set_axis(batch.index + 24 * 0.1 * 1000)

        anomalies = detector.detect(cycles_later)

        assert anomalies.iloc[18]
        assert anomalies.tolist() == detector.detect(batch).tolist()

    # --- Index: sorted; fit needs evenly spaced data to find the grid ---------

    @pytest.mark.parametrize(
        "index_name",
        [
            "range_index",
            "float_index",
            "datetime_index_across_dst",
            "timedelta_index",
            "period_index",
            "period_index_2h",
        ],
    )
    def test_accepts_evenly_spaced_index(
        self, index_name, request, smooth, smooth_with_spike
    ):
        # 48 points, so period 12 gives the 4 cycles needed in each slot
        index = request.getfixturevalue(index_name)
        expected = (
            SeasonalProfileDetector(period=12).fit(smooth).detect(smooth_with_spike)
        )
        assert expected.iloc[24]  # the spike is flagged on the hourly index

        result = (
            SeasonalProfileDetector(period=12)
            .fit(smooth.set_axis(index))
            .detect(smooth_with_spike.set_axis(index))
        )
        pd.testing.assert_index_equal(result.index, index)
        assert result.tolist() == expected.tolist()

    def test_detect_accepts_missing_timestamp(
        self, smooth, smooth_with_spike, datetime_index_one_missing
    ):
        detector = SeasonalProfileDetector(period=12).fit(smooth)
        with_gap = smooth_with_spike.drop(smooth_with_spike.index[20])
        assert with_gap.index.equals(datetime_index_one_missing[:47])

        assert detector.detect(with_gap).tolist() == (
            detector.detect(smooth_with_spike)
            .drop(smooth_with_spike.index[20])
            .tolist()
        )

    def test_fit_refuses_missing_timestamp(self, smooth, datetime_index_one_missing):
        with pytest.raises(UnevenSpacingError, match=r"most common step \(1h\)"):
            SeasonalProfileDetector(period=12).fit(
                smooth.set_axis(datetime_index_one_missing)
            )

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            SeasonalProfileDetector(period=12).fit(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            SeasonalProfileDetector(period=12).fit(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    @pytest.mark.parametrize("period", [24.0, "24", True])
    def test_period_not_integer(self, period):
        with pytest.raises(NotIntegerError):
            SeasonalProfileDetector(period=period)

    @pytest.mark.parametrize("period", [1, 0, -24])
    def test_period_below_2(self, period):
        with pytest.raises(InvalidArgumentError):
            SeasonalProfileDetector(period=period)

    @pytest.mark.parametrize("threshold", [0, -3.0])
    def test_threshold_not_positive(self, threshold):
        with pytest.raises(InvalidArgumentError):
            SeasonalProfileDetector(period=24, threshold=threshold)

    def test_unknown_direction(self):
        with pytest.raises(ValueError, match="not a valid direction"):
            SeasonalProfileDetector(period=24, direction="up")
