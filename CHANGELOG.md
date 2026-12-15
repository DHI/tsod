# tsod Changelog

## [Unreleased]

### Added

### Fixed
- `ConstantValueDetector` flags a series of exactly `window_size` equal values, e.g. a batch of three points for the default window. Before, the early exit for short series skipped it.
- `ConstantValueDetector`, `RollingStandardDeviationDetector` and `HampelDetector` return an empty boolean result for empty input. Before, they returned float64 or raised `IndexError` / `ValueError`.
- `RangeDetector` raises `ValueError` for quantiles outside [0, 1] (was `AssertionError`) and for `min_value` above `max_value` (was accepted).
- `RollingStandardDeviationDetector` raises `ValueError` for `window_size` below 2 (was accepted).

### Changed
- `GradientDetector` and `ConstantGradientDetector` no longer require a DatetimeIndex: with a numeric index the gradient is per index unit (per step for a RangeIndex). A TimedeltaIndex works like a DatetimeIndex (per second).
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