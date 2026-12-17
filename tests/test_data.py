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
    "values",
    [
        np.arange(0, 10, 0.1),
        np.linspace(0, 1, 101),
        np.round(np.arange(0, 10, 0.1), 1),
        np.cumsum(np.full(1000, 0.1)),
        np.array([float(f"{1e6 + 0.1 * i:.1f}") for i in range(1000)]),
        1e6 + np.arange(0, 10, 0.25),
    ],
    ids=[
        "arange",
        "linspace",
        "rounded",
        "cumsum",
        "parsed_near_1e6",
        "binary_fraction",
    ],
)
def test_float_steps_that_differ_only_by_rounding_are_even(values):
    assert type(categorize(frame(pd.Index(values)))) is EvenlySpacedData


def test_jitter_beyond_rounding_in_a_float_index_is_uneven():
    index = pd.Index([0.0, 1.0, 2.0 + 1e-9, 3.0, 4.0])
    assert type(categorize(frame(index))) is SortedData


def test_missing_step_in_a_float_index_is_uneven():
    index = pd.Index(np.delete(np.arange(100) * 0.1, 50))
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


def sorted_data(index) -> SortedData:
    data = categorize(frame(index))
    assert isinstance(data, SortedData)
    return data


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_datetime_steps_are_timedeltas_in_the_resolution_of_the_index(unit):
    index = pd.date_range("2020", periods=3, freq="10min", unit=unit)
    steps = sorted_data(index).index_steps
    assert steps.dtype == np.dtype(f"m8[{unit}]")
    assert (steps == np.timedelta64(10, "m")).all()


def test_datetime_steps_across_dst_are_the_time_that_passes(
    datetime_index_across_dst,
):
    steps = sorted_data(datetime_index_across_dst).index_steps
    assert (steps == np.timedelta64(1, "h")).all()


def test_datetime_steps_with_a_calendar_frequency_are_the_time_that_passes():
    """A monthly freq on the index does not make every step one month."""
    index = pd.date_range("2020-01", periods=4, freq="MS")
    steps = sorted_data(index).index_steps
    assert (steps == np.array([31, 29, 31], dtype="m8[D]")).all()


def test_timedelta_steps_are_timedeltas(timedelta_index):
    steps = sorted_data(timedelta_index).index_steps
    assert steps.dtype.kind == "m"
    assert len(set(steps)) == 1


@pytest.mark.parametrize(
    ("freq", "step"),
    [("M", 1), ("h", 1), ("2h", 2), ("Q", 1), ("Y", 1)],
)
def test_period_steps_count_base_units_of_the_frequency(freq, step):
    """One month is one step, whatever its length; "2h" counts hours."""
    index = pd.period_range("2020-01", periods=5, freq=freq)
    steps = sorted_data(index).index_steps
    assert steps.dtype == np.int64
    assert (steps == step).all()


def test_numeric_steps_keep_the_dtype_of_the_index():
    assert sorted_data(pd.Index([0, 2, 5])).index_steps.tolist() == [2, 3]
    float_steps = sorted_data(pd.Index([0.0, 0.5, 2.0])).index_steps
    assert float_steps.dtype == np.float64
    assert float_steps.tolist() == [0.5, 1.5]


def test_steps_of_one_point_are_empty():
    index = pd.date_range("2020", periods=1, freq="h")
    assert len(sorted_data(index).index_steps) == 0


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (pd.date_range("2020", periods=2, freq="h"), True),
        (pd.timedelta_range("0s", periods=2, freq="s"), True),
        (pd.period_range("2020", periods=2, freq="M"), True),
        (pd.RangeIndex(2), False),
        (pd.Index([0.0, 0.5]), False),
    ],
    ids=["datetime", "timedelta", "period", "range", "float"],
)
def test_is_time_index(index, expected):
    data = categorize(frame(index))
    assert isinstance(data, IndexedData)
    assert data.is_time_index is expected
