"""Test data shared by the test files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DATA_DIR = Path(__file__).parent / "data"


@pytest.fixture
def smooth():
    """48 hourly points of a smooth signal with a little noise: no anomalies."""
    rng = np.random.default_rng(0)
    values = np.sin(np.linspace(0, 4 * np.pi, 48)) + 0.1 * rng.normal(size=48)
    index = pd.date_range("2020-01-01", periods=48, freq="1h")
    return pd.Series(values, index=index, name="value")


@pytest.fixture
def smooth_with_spike(smooth):
    """A copy of the smooth signal with a spike at position 24."""
    data = smooth.copy()
    data.iloc[24] += 50.0
    return data


@pytest.fixture
def water_level():
    """Measured water level (10-minute steps) with injected, labelled anomalies.

    Columns: water_level (with anomalies), clean (without), anomaly (the label:
    "", "spike", "constant", "interpolated", "out_of_range" or "noise").
    """
    return pd.read_csv(
        DATA_DIR / "water_level_labelled.csv",
        index_col=0,
        parse_dates=True,
        keep_default_na=False,
        dtype={"anomaly": str},
    )


@pytest.fixture
def daily_cycle():
    """Hourly flow over 14 days: a daily sine cycle (5 to 15) plus small seeded noise.

    On a RangeIndex, so position and label are the same.
    """
    rng = np.random.default_rng(42)
    profile = 10 + 5 * np.sin(2 * np.pi * np.arange(24) / 24)
    return pd.Series(np.tile(profile, 14) + rng.normal(0, 0.1, 24 * 14), name="flow")


# --- Small series ---------------------------------------------------------------


@pytest.fixture
def alternating_sign():
    """4 hourly values with alternating sign: half are > 0."""
    index = pd.date_range("2020-01-01", periods=4, freq="1h")
    return pd.Series([-1.0, 2.0, -3.0, 4.0], index=index, name="value")


@pytest.fixture
def normal_with_nans_and_spike(smooth):
    """`smooth` with NaN and a spike, so results contain True values."""
    data = smooth.copy()
    data.iloc[[3, 10, 11, 30]] = np.nan
    data.iloc[24] += 50.0
    return data


# (normal, abnormal, expected anomalies), hourly, for one detector each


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


# --- Indexes: 48 points, to put on `smooth` with smooth.set_axis(...) -----------


@pytest.fixture
def range_index():
    return pd.RangeIndex(48)


@pytest.fixture
def float_index():
    """Steps of 0.1, which floats store only rounded, so steps differ in the last bits."""
    return pd.Index(np.arange(48) * 0.1)


@pytest.fixture
def datetime_index_across_dst():
    """Hourly, crossing the DST change on 2020-03-29: steps are equal in UTC."""
    return pd.date_range("2020-03-28", periods=48, freq="h", tz="Europe/Copenhagen")


@pytest.fixture
def timedelta_index():
    return pd.timedelta_range(0, periods=48, freq="10s")


@pytest.fixture
def period_index():
    return pd.period_range("2020-01-01", periods=48, freq="h")


@pytest.fixture
def period_index_2h():
    """Periods of two hours: one step is two of the frequency's base unit."""
    return pd.period_range("2020-01-01", periods=48, freq="2h")


@pytest.fixture
def datetime_index_one_missing():
    """Hourly, with the timestamp at position 20 missing."""
    return pd.date_range("2020-01-01", periods=49, freq="h").delete(20)


@pytest.fixture
def unsorted_index():
    return pd.date_range("2020-01-01", periods=48, freq="h")[::-1]


@pytest.fixture
def date_string_index():
    """Datetimes as text, as from a CSV read without parse_dates."""
    return pd.date_range("2020-01-01", periods=48, freq="h").strftime("%Y-%m-%d %H:%M")
