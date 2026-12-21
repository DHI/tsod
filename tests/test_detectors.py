"""Tests of each detector in src/tsod/detectors.py: one class per detector.

Each class has the same sections: what the detector finds, which indexes it
accepts and refuses, and its invalid arguments.

The index tests use the index fixtures in conftest.py. Each detector is tested
on the indexes its `requires` accepts, and once for each kind of index it
refuses; the details of each error are tested in test_data_requirements.py.
"""

import datetime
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
    GapDetector,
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


class TestGapDetector:
    # datetime_index_one_missing is hourly without 20:00, so the step to the
    # point at 21:00 (position 20) is 2 h and every other step is 1 h.

    def test_flags_first_point_after_gap(self, smooth, datetime_index_one_missing):
        data = smooth.set_axis(datetime_index_one_missing)
        result = GapDetector(max_step="90min").detect(data)
        assert result.index[result].tolist() == [pd.Timestamp("2020-01-01 21:00")]

    @pytest.mark.parametrize(
        "max_step",
        [
            "90min",
            pd.Timedelta("90min"),
            datetime.timedelta(minutes=90),
            np.timedelta64(90, "m"),
        ],
    )
    def test_max_step_as_time_span(self, max_step, smooth, datetime_index_one_missing):
        data = smooth.set_axis(datetime_index_one_missing)
        assert GapDetector(max_step=max_step).detect(data).sum() == 1

    def test_step_equal_to_max_step_is_not_flagged(
        self, smooth, datetime_index_one_missing
    ):
        data = smooth.set_axis(datetime_index_one_missing)
        assert not GapDetector(max_step="2h").detect(data).any()

    def test_without_max_step_or_fit_raises(self, smooth):
        with pytest.raises(ValueError, match="needs max_step"):
            GapDetector().detect(smooth)

    def test_fit_learns_largest_step(self, smooth, datetime_index_one_missing):
        gap_data = smooth.set_axis(datetime_index_one_missing)

        detector = GapDetector().fit(smooth)  # hourly, no gap
        assert str(detector) == "GapDetector(max_step:0 days 01:00:00)"
        assert detector.detect(gap_data).tolist() == [i == 20 for i in range(48)]

        detector = GapDetector().fit(gap_data)  # the 2 h step is now allowed
        assert not detector.detect(gap_data).any()

    def test_fit_replaces_given_max_step(self, smooth):
        detector = GapDetector(max_step="5h").fit(smooth)
        assert str(detector) == "GapDetector(max_step:0 days 01:00:00)"

    def test_fit_quantile_ignores_one_gap_in_training_data(
        self, smooth, datetime_index_one_missing
    ):
        gap_data = smooth.set_axis(datetime_index_one_missing)
        detector = GapDetector(quantile=0.95).fit(gap_data)
        assert detector.detect(gap_data).tolist() == [i == 20 for i in range(48)]

    def test_fit_needs_two_points(self, smooth):
        with pytest.raises(ValueError, match="at least two data points"):
            GapDetector().fit(smooth.iloc[:1])

    def test_one_point_flags_nothing(self, smooth):
        assert not GapDetector(max_step="90min").detect(smooth.iloc[:1]).any()

    def test_values_are_ignored(self, datetime_index_one_missing):
        all_nan = pd.Series(np.nan, index=datetime_index_one_missing)
        result = GapDetector(max_step="90min").detect(all_nan)
        assert result.tolist() == [i == 20 for i in range(48)]

    def test_frame_gets_same_flags_in_every_column(
        self, smooth, datetime_index_one_missing
    ):
        series = smooth.set_axis(datetime_index_one_missing)
        frame = pd.DataFrame({"a": series, "b": np.nan})
        result = GapDetector(max_step="90min").detect(frame)
        expected = GapDetector(max_step="90min").detect(series)
        assert result["a"].tolist() == expected.tolist()
        assert result["b"].tolist() == expected.tolist()

    # --- Steps that vary on the calendar --------------------------------------

    def test_monthly_timestamps(self):
        """Fitted on any stretch, the 31-day months are allowed."""
        index = pd.date_range("2020-01-01", periods=24, freq="MS")
        data = pd.Series(np.arange(24.0), index=index)
        detector = GapDetector().fit(data.iloc[:3])
        assert str(detector) == "GapDetector(max_step:31 days 00:00:00)"
        assert not detector.detect(data).any()
        result = detector.detect(data.drop(index=index[[5]]))
        assert result.index[result].tolist() == [index[6]]

    def test_daily_local_timestamps_fitted_without_the_25_hour_day(self):
        """The documented limit: fit on summer data flags the autumn DST day."""
        index = pd.date_range(
            "2020-06-01", periods=180, freq="D", tz="Europe/Copenhagen"
        )
        data = pd.Series(np.arange(180.0), index=index)
        result = GapDetector().fit(data.iloc[:30]).detect(data)
        assert result.index[result].tolist() == [
            pd.Timestamp("2020-10-26", tz="Europe/Copenhagen")
        ]
        assert not GapDetector(max_step="25h").detect(data).any()

    def test_periods_are_counted_in_periods(self):
        index = pd.period_range("2020-01-01", periods=10, freq="2h")
        data = pd.Series(np.arange(10.0), index=index)
        detector = GapDetector().fit(data)
        assert str(detector) == "GapDetector(max_step:1.0)"  # one period, not 2 h
        result = detector.detect(data.drop(index=index[[5]]))
        assert result.index[result].tolist() == [index[6]]

    # --- Index: sorted; steps may vary, the detector compares them -------------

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
    def test_accepts_sorted_index(self, index_name, request, smooth):
        index = request.getfixturevalue(index_name)
        data = smooth.set_axis(index)
        result = GapDetector().fit(data).detect(data.drop(index[20]))
        assert result.index[result].tolist() == [index[21]]

    @pytest.mark.parametrize(
        ("index_name", "max_step"),
        [
            ("range_index", 1.5),
            ("float_index", 0.15),
            ("timedelta_index", "15s"),  # steps of 10 s
            ("period_index", 1),
            ("period_index_2h", 1),  # one "2h" period
        ],
    )
    def test_max_step_per_index(self, index_name, max_step, request, smooth):
        index = request.getfixturevalue(index_name)
        data = smooth.set_axis(index).drop(index[20])
        result = GapDetector(max_step=max_step).detect(data)
        assert result.index[result].tolist() == [index[21]]

    def test_number_on_time_index_raises(self, smooth, datetime_index_one_missing):
        # A number would otherwise be read as nanoseconds.
        data = smooth.set_axis(datetime_index_one_missing)
        with pytest.raises(TypeError, match="must be a time span for a DatetimeIndex"):
            GapDetector(max_step=15).detect(data)

    def test_time_span_on_numeric_index_raises(self, smooth):
        with pytest.raises(TypeError, match="must be a number for a RangeIndex"):
            GapDetector(max_step="15min").detect(smooth.reset_index(drop=True))

    @pytest.mark.parametrize("max_step", ["1h", 1.5])
    def test_period_index_needs_whole_periods(self, max_step, smooth, period_index):
        with pytest.raises(
            TypeError, match="must be a whole number of periods for a PeriodIndex"
        ):
            GapDetector(max_step=max_step).detect(smooth.set_axis(period_index))

    def test_refuses_unsorted_index(self, smooth, unsorted_index):
        with pytest.raises(UnsortedIndexError):
            GapDetector(max_step="90min").detect(smooth.set_axis(unsorted_index))

    def test_refuses_date_strings(self, smooth, date_string_index):
        with pytest.raises(UnsupportedIndexError):
            GapDetector(max_step="90min").detect(smooth.set_axis(date_string_index))

    # --- Invalid arguments ----------------------------------------------------

    @pytest.mark.parametrize(
        "max_step", [0, -1, np.nan, "0min", "-15min", pd.NaT, "fifteen minutes"]
    )
    def test_max_step_not_larger_than_zero(self, max_step):
        with pytest.raises(ValueError):
            GapDetector(max_step=max_step)

    @pytest.mark.parametrize("max_step", ["2", "1.5", "-15"])
    def test_string_without_unit(self, max_step):
        # pandas would read "2" as 2 nanoseconds
        with pytest.raises(TypeError, match="has no unit"):
            GapDetector(max_step=max_step)

    @pytest.mark.parametrize("quantile", [0, -0.1, 1.1, np.nan])
    def test_quantile_outside_zero_to_one(self, quantile):
        with pytest.raises(ValueError, match="quantile"):
            GapDetector(quantile=quantile)
