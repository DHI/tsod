"""Test data shared by the test files."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from .indexes import INDEXES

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


# --- Indexes -------------------------------------------------------------------


@pytest.fixture(params=list(INDEXES))
def index(request):
    """One of the indexes in tests/indexes.py, by name.

    A test that asks for `index` runs once per index. To run it on some
    indexes only, name them with indirect parametrization, e.g. with
    `accepted_by()` or `refused_by()` from tests/indexes.py:

        @pytest.mark.parametrize("index", ["range", "int"], indirect=True)
    """
    return INDEXES[request.param].index
