# tsod Changelog

## [Unreleased]

### Added
- `SeasonalProfileDetector`: flags values that are unusual for their position in a repeating cycle (e.g. daytime flow at night). `fit()` learns the median of each slot of the cycle and a robust spread shared by all slots, from evenly spaced data covering at least 4 cycles. `detect()` places each value in its slot from the index, on the grid of the fit data, so it can check short batches and data with gaps; values off that grid raise `GridMismatchError`.
- User guide page "Custom detectors": how to write a detector, and how to migrate one written for tsod 0.3.
- Data categories (`tsod.data`): `fit()` and `detect()` sort input into `SeriesData`, `IndexedData`, `SortedData` or `EvenlySpacedData`, and each detector declares the category it needs in the class attribute `requires`.
- `SortedData.index_steps`: the steps between neighbouring index values, as `timedelta64` for a datetime or timedelta index, base units of the frequency for a period index (1 per month for monthly periods) and index units for a numeric index.

### Fixed
- `ConstantValueDetector`, `RollingStandardDeviationDetector` and `HampelDetector` return an empty boolean result for empty input. Before, they returned float64 or raised `IndexError` / `ValueError`.
- `RangeDetector` raises `ValueError` for quantiles outside [0, 1] (was `AssertionError`) and for `min_value` above `max_value` (was accepted).
- `RollingStandardDeviationDetector` raises `ValueError` for `window_size` below 2 (was accepted).
- `fit()` raises `ValueError` when the data is too short or has too many missing values to learn a threshold (#104). Before, `DiffDetector`, `GradientDetector` and `RollingStandardDeviationDetector` learned `NaN` and never flagged anything, and `RangeDetector` raised `AssertionError` on all-NaN data. Infinite values count as missing. Detectors declare what `fit()` needs in the new property `fit_requirement`, using the new module `tsod.fit_requirements` (`ConsecutiveFinite`, or a custom `FitRequirement`).

### Changed
- Index errors (`UnsupportedIndexError`, `UnsortedIndexError`, `DuplicateIndexError`, `UnevenSpacingError`) state the requirement the data does not meet, and suggest no fix; the user guide ("Index requirements") explains how to fix the data (#117).
- **Breaking:** `_fit()` and `_detect()` receive a data category instead of a `pd.Series`/`pd.DataFrame`; read the pandas data from `data.series` or `data.frame`. Custom detectors written for tsod 0.3 must be updated: see the new "Custom detectors" page in the user guide.
- **Breaking:** every detector except `RangeDetector` raises `UnsupportedIndexError` unless the index is a DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric index. `RangeDetector` accepts any index.
- **Breaking:** every detector except `RangeDetector` requires a strictly increasing index. It raises `UnsortedIndexError` for an unsorted index (e.g. after `pd.concat` without `ignore_index=True`) or one holding NaN/NaT, and `DuplicateIndexError` for repeated index values. `DuplicateIndexError` replaces the unused `NonUniqueTimeStampsError`.
- **Breaking:** RollingStd and Hampel detectors count data points and raise `UnevenSpacingError` unless every index step is equal, so missing samples and jitter both raise, for any index type. Float steps may differ by floating-point rounding only, so a float index with step 0.1 is accepted. A DatetimeIndex with a frequency set (`index.freq`, as after `resample("ME")` or `asfreq()`) is also evenly spaced: each step is one period, such as a month or a business day (ADR-006). The message states the requirement only; the user guide ("Uneven data", "Calendar frequencies", "Time zones") explains the choices.
- `GradientDetector` and `ConstantGradientDetector` no longer require a DatetimeIndex: with a numeric index the gradient is per index unit (per step for a RangeIndex), and with a PeriodIndex per base unit of the frequency (per hour for "2h" periods). A TimedeltaIndex works like a DatetimeIndex (per second).
- `str(GradientDetector)` shows `max_gradient` as stored instead of converting it to per hour.
- numba is imported defensively: tsod can be imported and used without numba installed, and only `HampelDetector.detect()` requires it (raises `ImportError` with an installation hint). numba remains a default dependency, so standard installs are unaffected.

## [0.3.0] - 2026-02-04

### Added
- Added support for anomaly detection on multicolumn dataframes
- Direction aware fit-methods for gradient and diff detectors

### Fixed
- Consistent gradient calculations with using dt > 1 
- Formatting, doc-strings and type hints

### Changed
- Enhanced constantValueDetector performance through algorithm optimization
- Documentation changed from Sphinx to Quarto
- Migrate to uv package manager with src/layout
- Updated notebooks exampels