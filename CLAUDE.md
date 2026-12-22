# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`tsod` is a Python library for anomaly detection in time series data, specifically tailored for the water domain. It provides simple, consistent APIs for detecting anomalies using rule-based and statistical algorithms. The project prioritizes ease of use, computational speed for real-time detection, and operational deployment.

## Development Commands

This project uses [uv](https://docs.astral.sh/uv/) for Python package management, following the same setup as mikeio and modelskill.

### Quick Start
```bash
# Install dependencies and sync environment
uv sync

# Run tests
make test

# Run linting
make lint

# Run linting, type checking (ty) and tests
make check
```

### Testing
```bash
# Run all tests
uv run pytest

# Run all tests with coverage
make coverage
# or: uv run pytest --cov=tsod tests

# Run a single test file
uv run pytest tests/test_common.py

# Run a specific test
uv run pytest tests/test_detectors.py::TestRangeDetector::test_name

# Select the common tests for one detector
uv run pytest tests/test_common.py -k Diff
```

### Linting
```bash
# Run ruff linter (configured in pyproject.toml)
make lint
# or: uv run ruff check .

# Auto-fix issues
uv run ruff check --fix .

# Format code
make format
# or: uv run ruff format .
```

### Installation
```bash
# Sync all dependencies including dev group (default)
# This includes test and docs dependencies
uv sync

# Sync only test dependencies (used in CI)
uv sync --group test --no-dev

# Build the package
make build
# or: uv build
```

### Documentation
```bash
# Build documentation (Sphinx)
make docs
# or: cd docs && uv run make html
```

### Available Make Targets
- `make check` - Run linting, type checking and tests
- `make typecheck` - Type check `src` and `tests` with ty (or: `uv run ty check src tests`)
- `make test` - Run tests
- `make lint` - Run linting
- `make format` - Format code with ruff
- `make coverage` - Generate HTML coverage report
- `make build` - Build the package
- `make docs` - Build documentation
- `make clean` - Clean build artifacts

## Architecture

### Core Design Pattern

All anomaly detectors follow a scikit-learn-inspired API:

1. **Base class**: `Detector` (abstract base class in `src/tsod/base.py`)
   - `fit(data)`: Train detector on "normal" data (optional for some detectors)
   - `detect(data)`: Returns pd.Series of booleans (True = anomaly)
   - `validate(data)`: Ensures input is pd.Series or pd.DataFrame
   - `save(path)` / `load(path)`: Persistence using joblib

2. **Concrete detectors** (in `src/tsod/detectors.py`):
   - Must implement `_detect(data)` method, and set the class attribute `requires` to the category it needs (see Data categories)
   - Optionally override `_fit(data)` for training
   - All work with pandas Series as primary data structure

### Two Types of Anomaly Detection

The library distinguishes between:
- **Outlier detection** (unsupervised): Training data may contain outliers; detector identifies them
- **Novelty detection** (semi-supervised): Training data is "clean"; new observations are classified as normal/anomaly

### Detector Categories

1. **Range-based**: `RangeDetector` - detects values outside min/max thresholds or quantiles
2. **Change-based**:
   - `DiffDetector` - jumps between consecutive samples (per sample, whatever the time between them)
   - `GradientDetector` - rate of change per second (DatetimeIndex), per base unit of the frequency (PeriodIndex) or per index unit (numeric index)
3. **Pattern-based**:
   - `ConstantValueDetector` - stuck sensors
   - `ConstantGradientDetector` - linear interpolation artifacts
4. **Statistical**:
   - `RollingStandardDeviationDetector` - high variation windows
   - `HampelDetector` (in `src/tsod/hampel.py`) - median absolute deviation, optimized with numba
   - `SeasonalProfileDetector` - values unusual for their position in a repeating cycle of `period` steps (slot median, MAD spread shared by all slots), learned in `fit()`. Slots come from the index values on the grid of the fit data (first value and step), so `detect()` data may have gaps but must be on that grid (`GridMismatchError`); `detect()` before `fit()` raises `NotFittedError`
5. **Combined**: `CombinedDetector` - combines multiple detectors with OR logic

### Key Implementation Details

- **Time handling**: detectors read index steps from the public `SortedData.index_steps` (never from the index directly): `timedelta64` for a DatetimeIndex/TimedeltaIndex (elapsed time, also with a calendar `freq`), base units of the frequency for a PeriodIndex (1 per month for "M", 2 for "2h"), index units for a numeric index. `GradientDetector` and `ConstantGradientDetector` (via `_gradient`) calculate rates per second for a DatetimeIndex/TimedeltaIndex, per base unit of the frequency for a PeriodIndex (per hour for "2h") and per index unit for a numeric index
- **Performance**: `HampelDetector` uses `@jit(nopython=True)` from numba for speed. numba is a default dependency but is imported defensively in `hampel.py`: without numba, a stand-in `jit` makes `HampelDetector.detect()` raise `ImportError`, and the rest of tsod stays usable (covered by `test_tsod_usable_without_numba`)
- **Validation**: Input validation happens in base class before `_fit()` or `_detect()`
- **Too little data to fit**: a detector returns a `FitRequirement` (`src/tsod/fit_requirements.py`) from the property `fit_requirement` (default `None`: no check). `Detector.fit()` calls its `unmet(data)` after the `requires` check and before `_fit()`, and raises `ValueError("<Detector>.fit() needs <unmet>")` when it returns a string. `ConsecutiveFinite(n)` needs a run of n finite values (NaN and infinite count as missing): 1 for `RangeDetector`, 2 for `DiffDetector` and `GradientDetector`, `window_size` for `RollingStandardDeviationDetector`. Other rules (e.g. enough values per slot of a cycle) are new `FitRequirement` subclasses, tested in `tests/test_fit_requirements.py`
- **Data categories**: `src/tsod/data.py` defines `SeriesData` (any index) ⊃ `IndexedData` (datetime/timedelta/period/numeric index) ⊃ `SortedData` ⊃ `EvenlySpacedData`. `Detector.fit()`/`detect()` call `categorize()` and check the result against the class attribute `requires` (default `IndexedData`; `RangeDetector` and `CombinedDetector` set `SeriesData`): any other index raises `UnsupportedIndexError` when it is `IndexedData`; an index that is not strictly increasing raises when it is `SortedData`: `UnsortedIndexError` (unsorted, or NaN/NaT in the index) or `DuplicateIndexError` (repeated values); `RangeDetector` and `CombinedDetector` accept both; uneven data raises `UnevenSpacingError` when it is `EvenlySpacedData`. Every index error states the requirement only: no description of the data, never a suggested fix (#117; the user guide explains fixes). `_fit`/`_detect` keep the hint `data: SeriesData`; narrowing it in a subclass would break the Liskov rule and fail `ty`. Detectors read the pandas object from `data.frame` (or `data.series` in `_fit`). Every `_fit`/`_detect` receives a category object, never plain pandas (accessing a pandas attribute on it raises an `AttributeError` pointing to `data.frame`). Evenly spaced means every step in `SortedData.index_steps` is equal, for every index type, or a DatetimeIndex with `freq` set (ADR-006: a calendar frequency such as "MS" or business days counts as even, although its `index_steps` differ; tsod never infers `freq`, so monthly timestamps without `freq` are uneven, monthly periods are always even). Integer, time and period steps are compared as integers, never as floats, so they are exact (also above 2**53). Float steps may differ by rounding only: at most 4 ULP of the largest index value (`SortedData._step_tolerance` in `data.py`, in the unit of the steps, derived from the float format, not a tuning parameter; `SortedData.is_evenly_spaced()` applies it), so a float index with step 0.1 is evenly spaced
- **Missing data**: Most detectors handle NaN values via numpy's `nanquantile`, `nanmedian`, etc.

## Code Style

- Follow PEP8 (enforced by ruff with NumPy and Pandas rules enabled)
- Specific ignores in `pyproject.toml`: E501 (line length), E741, PD011
- Use NumPy-style docstrings (enabled checks are commented out in pyproject.toml but intended for future)
- All public methods should have docstrings with Parameters/Returns sections

## Testing

- `tests/test_base.py`: the `Detector` base class in `src/tsod/base.py` (what `fit`/`detect` pass to `_fit`/`_detect`, `validate`, invalid input, `__str__`, save/load), tested once with a minimal `Recorder` detector. No detector overrides `fit`, `detect`, `validate` or `save`, so these hold for all
- `tests/test_common.py`: tests every detector must pass, on its own code (output type, Series vs DataFrame, fit/detect, NaN, save/load). Each test is `@pytest.mark.parametrize("name", DETECTORS)` on one small hourly series
- `tests/test_detectors.py`: one class per detector in `src/tsod/detectors.py` (`TestRangeDetector`, ...), and `tests/test_hampel.py` (`TestHampelDetector`) for `src/tsod/hampel.py`. Each class has the sections: what the detector finds, index, invalid arguments. Written out explicitly, no shared groups
- Index tests: `tests/conftest.py` has one fixture per index (`range_index`, `float_index`, `datetime_index_across_dst`, `timedelta_index`, `period_index`, `period_index_2h`, `datetime_index_one_missing`, `unsorted_index`, `date_string_index`; 48 points, for `smooth.set_axis(...)`). Each detector class has `test_accepts_<category>_index`, parametrized over the names of the index fixtures its `requires` accepts and reading each with `request.getfixturevalue`, and one `test_refuses_...` per kind of index it refuses (`test_refuses_missing_timestamp`, `test_refuses_unsorted_index`, `test_refuses_date_strings`), which takes the fixture as an argument. The details of each error (duplicates, NaN/NaT, messages) are tested once in `test_data_requirements.py`, and the categories of edge-case indexes in `test_data.py`
- `tests/test_data.py`: `categorize()` and the data categories in `src/tsod/data.py`. `tests/test_fit_requirements.py`: the fit requirements in `src/tsod/fit_requirements.py`. `tests/test_data_requirements.py`: how detectors check data against `requires` (error types and messages, custom detectors)
- `tests/conftest.py`: all fixtures (`smooth`, `smooth_with_spike`, `water_level`, `alternating_sign`, `normal_with_nans_and_spike`, `daily_cycle`, the `*_data_series` triples and the index fixtures); test files define none
- Today's failures are marked `xfail(strict=True)`. After fixing one, remove the mark (the test then fails as XPASS)
- **Adding a detector**: add it to `DETECTORS` in `test_common.py`, and add a `Test<Detector>` class to the test file that mirrors its module in `src/tsod`
- Test data: build it in memory where possible. Stored files in `tests/data/`: `example.csv` (used by the Getting started notebook, not by tests), `water_level_labelled.csv` (water level with injected anomalies labelled in column `anomaly`, plus the `clean` series), `combined.joblib` (detector saved by an earlier version)
- CI runs on Ubuntu and Windows with Python 3.10, 3.14 and 3.15

## Important Conventions

- **Index types**: every detector except `RangeDetector` needs a DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric index. The `requires` attribute shows what else a detector needs: `RangeDetector` accepts any index, any order and duplicates; Gradient, ConstantGradient, ConstantValue and Diff need sorted data; RollingStd and Hampel count points in a window and need evenly spaced data; SeasonalProfile needs sorted data, and its `fit()` checks for evenly spaced data
- **Return values**: `detect()` returns booleans of the input's type (Series or DataFrame), never modifies input
- **Direction parameter**: Several detectors support `direction="both|positive|negative"` for asymmetric detection
- **Window sizes**: Window-based detectors use integer window sizes (number of points, not time spans)
