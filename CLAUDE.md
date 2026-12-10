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
uv run pytest tests/test_detectors.py

# Run a specific test
uv run pytest tests/test_detectors.py::test_name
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
   - `validate(data)`: Ensures input is pd.Series, pd.DataFrame or a 1-D np.ndarray (which gets a RangeIndex, so it is `EvenlySpacedData`; `detect()` then returns a bool array)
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
   - `DiffDetector` - sudden shifts (ignores time axis)
   - `GradientDetector` - rate of change per second (requires DatetimeIndex)
3. **Pattern-based**:
   - `ConstantValueDetector` - stuck sensors
   - `ConstantGradientDetector` - linear interpolation artifacts
4. **Statistical**:
   - `RollingStandardDeviationDetector` - high variation windows
   - `HampelDetector` (in `src/tsod/hampel.py`) - median absolute deviation, optimized with numba
5. **Combined**: `CombinedDetector` - combines multiple detectors with OR logic

### Key Implementation Details

- **Time handling**: Some detectors (e.g., `GradientDetector`) require `pd.DatetimeIndex` and calculate rates per second
- **Performance**: `HampelDetector` uses `@jit(nopython=True)` from numba for speed. numba is a default dependency but is imported defensively in `hampel.py`: without numba, a stand-in `jit` makes `HampelDetector.detect()` raise `ImportError`, and the rest of tsod stays usable (covered by `test_tsod_usable_without_numba`)
- **Validation**: Input validation happens in base class before `_fit()` or `_detect()`
- **Data categories**: `src/tsod/data.py` defines `SeriesData` (any index) ⊃ `IndexedData` (datetime/timedelta/period/numeric index) ⊃ `SortedData` ⊃ `EvenlySpacedData`. `Detector.fit()`/`detect()` call `categorize()` and check the result against the class attribute `requires` (default `IndexedData`; `RangeDetector` and `CombinedDetector` set `SeriesData`): any other index raises `UnsupportedIndexError` when it is `IndexedData`; an index that is not strictly increasing raises when it is `SortedData`: `UnsortedIndexError` (unsorted, or NaN/NaT in the index) or `DuplicateIndexError` (repeated values); `RangeDetector` and `CombinedDetector` accept both; uneven data raises `UnevenSpacingError` (suggesting a resample) when it is `EvenlySpacedData`. `_fit`/`_detect` keep the hint `data: SeriesData`; narrowing it in a subclass would break the Liskov rule and fail `ty`. Detectors read the pandas object from `data.frame` (or `data.series` in `_fit`). Every `_fit`/`_detect` receives a category object, never plain pandas (accessing a pandas attribute on it raises an `AttributeError` pointing to `data.frame`). Evenly spaced means every index step is exactly equal; each step of a float index may differ from the median step by `FLOAT_TOLERANCE` (relative, 1e-3). Integer, time and period steps are compared as integers, never as floats, so they stay exact above 2**53
- **Missing data**: Most detectors handle NaN values via numpy's `nanquantile`, `nanmedian`, etc.

## Code Style

- Follow PEP8 (enforced by ruff with NumPy and Pandas rules enabled)
- Specific ignores in `pyproject.toml`: E501 (line length), E741, PD011
- Use NumPy-style docstrings (enabled checks are commented out in pyproject.toml but intended for future)
- All public methods should have docstrings with Parameters/Returns sections

## Testing

- Tests in `tests/` directory
- Fixtures defined in test files (e.g., `data_series`, `range_data`)
- Helper functions in `tests/data_generation.py` for creating test data
- CI runs on Ubuntu and Windows with Python 3.10, 3.14 and 3.15

## Important Conventions

- **Index types**: every detector except `RangeDetector` needs a DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric index. The `requires` attribute shows what else a detector needs: `RangeDetector` accepts any index, any order and duplicates; Gradient and ConstantGradient need sorted data (and still a DatetimeIndex for now); Diff, RollingStd, ConstantValue and Hampel count points and need evenly spaced data
- **Return values**: `detect()` returns booleans of the input's type (Series, DataFrame or array), never modifies input
- **Direction parameter**: Several detectors support `direction="both|positive|negative"` for asymmetric detection
- **Window sizes**: Window-based detectors use integer window sizes (number of points, not time spans)
