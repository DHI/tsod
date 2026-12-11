import numpy as np
import pandas as pd
import pytest

from tsod.data import (
    EvenlySpacedData,
    IndexedData,
    SeriesData,
    SortedData,
    categorize,
)


def frame(index):
    return pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)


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
def test_evenly_spaced_index_of_any_supported_type(index_name, request):
    index = request.getfixturevalue(index_name)
    assert type(categorize(frame(index))) is EvenlySpacedData


def test_monthly_periods_are_even():
    """Unlike calendar months as timestamps (test_calendar_months_are_uneven)."""
    index = pd.period_range("2020-01", periods=4, freq="M")
    assert type(categorize(frame(index))) is EvenlySpacedData


def test_duplicate_timestamps_are_not_sorted():
    index = pd.DatetimeIndex(
        ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 01:00", "2020-01-01 02:00"]
    )
    assert type(categorize(frame(index))) is IndexedData


def test_duplicate_pair_is_not_sorted():
    index = pd.DatetimeIndex(["2020-01-01", "2020-01-01"])
    assert type(categorize(frame(index))) is IndexedData


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([0.0, np.nan, 2.0]),
        pd.DatetimeIndex(["2020-01-01", "NaT", "2020-01-02"]),
        pd.DatetimeIndex(["NaT", "1960-01-01", "1960-01-02"]),
        pd.PeriodIndex(["2020-01", "NaT", "2020-03"], freq="M"),
    ],
    ids=["nan", "nat", "leading-nat-before-1970", "period-nat"],
)
def test_missing_index_values_are_not_sorted(index):
    assert type(categorize(frame(index))) is IndexedData


def test_integer_index_spanning_the_int64_range_is_sorted():
    info = np.iinfo(np.int64)
    index = pd.Index([info.min + 1, info.max])
    assert isinstance(categorize(frame(index)), SortedData)


def test_missing_sample_is_uneven(datetime_index_one_missing):
    assert type(categorize(frame(datetime_index_one_missing))) is SortedData


@pytest.mark.parametrize("jitter", ["1ns", "-1ns", "1s"])
def test_any_jitter_in_a_time_index_is_uneven(jitter):
    index = pd.date_range("2020", periods=5, freq="10min", unit="ns")
    jittered = index.insert(2, index[2] + pd.Timedelta(jitter)).delete(3)
    assert type(categorize(frame(jittered))) is SortedData


def test_calendar_months_are_uneven():
    index = pd.date_range("2020", periods=4, freq="MS")
    assert type(categorize(frame(index))) is SortedData


@pytest.mark.parametrize(
    "index",
    [
        pd.Index(np.arange(0, 10, 0.1)),
        pd.Index(np.linspace(0, 1, 101)),
        pd.Index(1e6 + np.arange(0, 10, 0.1)),
    ],
    ids=["arange", "linspace", "large-offset"],
)
def test_float_rounding_in_the_index_is_even(index):
    assert type(categorize(frame(index))) is EvenlySpacedData


def test_float_jitter_within_tolerance_is_even():
    index = pd.Index([0.0, 1.0, 2.0009, 3.0, 4.0])
    assert type(categorize(frame(index))) is EvenlySpacedData


def test_float_jitter_in_the_first_step_is_even():
    # Steps 1.0009 and 0.9991 are each within 0.1 % of the median step (1.0),
    # though 0.18 % apart from each other.
    index = pd.Index([0.0, 1.0009, 2.0, 3.0, 4.0])
    assert type(categorize(frame(index))) is EvenlySpacedData


def test_float_jitter_beyond_tolerance_is_uneven():
    index = pd.Index([0.0, 1.0, 2.0011, 3.0, 4.0])
    assert type(categorize(frame(index))) is SortedData


def test_integer_index_with_equal_steps_is_even():
    index = pd.Index([10, 20, 30, 40])
    assert type(categorize(frame(index))) is EvenlySpacedData


def test_integer_steps_above_2_to_the_53_are_exact():
    start = 2**53
    assert type(categorize(frame(pd.Index([start, start + 1, start + 2])))) is (
        EvenlySpacedData
    )
    assert type(categorize(frame(pd.Index([start, start + 1, start + 3])))) is (
        SortedData
    )


def test_constant_float_index_is_not_sorted():
    index = pd.Index([1.0, 1.0, 1.0])
    assert type(categorize(frame(index))) is IndexedData


def test_categories_are_a_hierarchy():
    assert issubclass(EvenlySpacedData, SortedData)
    assert issubclass(SortedData, IndexedData)
    assert issubclass(IndexedData, SeriesData)


def test_series_returns_single_column():
    data = SeriesData(pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
    pd.testing.assert_series_equal(data.series, data.frame["x"])


def test_series_raises_for_several_columns():
    data = SeriesData(pd.DataFrame({"a": [1.0], "b": [2.0]}))
    with pytest.raises(ValueError, match="exactly one column"):
        data.series


def test_missing_period_is_uneven():
    index = pd.period_range("2020", periods=5, freq="h").delete(2)
    assert type(categorize(frame(index))) is SortedData


def test_unsorted_index_is_not_sorted(unsorted_index):
    assert type(categorize(frame(unsorted_index))) is IndexedData


def test_unsorted_periods_are_not_sorted():
    index = pd.period_range("2020", periods=3, freq="h")[::-1]
    assert type(categorize(frame(index))) is IndexedData


def test_date_strings_are_series_data(date_string_index):
    assert type(categorize(frame(date_string_index))) is SeriesData


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([True, False]),
        pd.MultiIndex.from_tuples([("a", 1), ("a", 2)]),
        pd.CategoricalIndex(["a", "b"]),
        pd.interval_range(0, 2),
    ],
    ids=["bool", "multiindex", "categorical", "interval"],
)
def test_other_index_types_are_series_data(index):
    assert type(categorize(frame(index))) is SeriesData
