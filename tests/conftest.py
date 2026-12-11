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


# --- Indexes: 48 points, to put on `smooth` with smooth.set_axis(...) -----------


@pytest.fixture
def range_index():
    return pd.RangeIndex(48)


@pytest.fixture
def float_index():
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
