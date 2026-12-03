# ADR-005: Data categories checked against a `requires` attribute

**Status**: Draft

**Date**: 2026-12

## Context

Detectors silently assumed things about the index of their input. `DiffDetector`, `RollingStandardDeviationDetector`, `ConstantValueDetector` and `HampelDetector` count data points (`diff()`, integer `rolling()` windows, the Hampel loop) and never look at the index. On data with gaps or jitter they still run, but "one step" or "a window of 10 points" no longer means a fixed time span, so the results look valid while being wrong. Raw logger data usually has such gaps. Other assumptions (a numeric or time index, increasing order) were checked in some detectors (e.g. inside `_gradient`) and not in others.

We wanted each detector to state what data it needs, and the library to check that once, in one place, before the detector runs.

This decision amends the consequences of [ADR-003](003-time-aware-detectors.md): time-agnostic detectors no longer accept any index. ADR-003's split between time-aware and time-agnostic detectors stands.

## Decision

Users still pass a `pd.Series` or `pd.DataFrame`. Internally, `fit()` and `detect()` sort the input into the most specific of three nested *data categories* (`tsod.data`):

```
SeriesData                DatetimeIndex, TimedeltaIndex or numeric index, any order
└── SortedData            index sorted in increasing order
    └── EvenlySpacedData  every index step exactly equal and non-zero
```

Each detector declares the category it needs in the class attribute `requires` (default `SeriesData`). The base class checks the category against `requires` and raises `UnsupportedIndexError`, `UnsortedIndexError` or `UnevenSpacingError`. `UnevenSpacingError` suggests resampling at the data's median step.

`_fit()` and `_detect()` always receive the category object, hinted as `data: SeriesData`, and read the pandas data from `data.frame` or `data.series`.

Even spacing is strict: datetime, timedelta and integer steps must match exactly. A float index may deviate from an exact grid by `FLOAT_TOLERANCE` (relative, 1e-9) to absorb rounding.

## Alternatives Considered

**Declare the requirement in the type hint of `data`** (e.g. `def _detect(self, data: EvenlySpacedData)`), read at runtime with `typing.get_type_hints`. This was implemented first, so the signature would be both the documentation and the check. Rejected because a subclass that narrows a parameter type breaks the Liskov substitution principle: the base promises to accept any `SeriesData`, so type checkers (ty) flagged every detector, and would flag custom detectors in users' projects too. The narrow hint brought no typing benefit, since the categories add no attributes. It also needed reflection with a fallback for hints that cannot be resolved.

**Generic base class** (`class DiffDetector(Detector[EvenlySpacedData])`). Type-correct, but every class declaration changes, the requirement is written twice (generic parameter and hint), and custom detectors must learn the generic. Rejected as heavier than needed.

**Hint `data: Any` in the base class.** Silences the type checker with a two-line change, but keeps the reflection and gives up typing on the base signature. Rejected.

**Ignore the `incompatible-method-override` rule.** Hides real override bugs in tsod and does nothing for users' type checkers. Rejected.

**Pass plain pandas to detectors without a category hint**, to keep custom detectors written for tsod 0.3 working. Rejected: it needs a second code path (a `pd.Series` for `_fit`, a `pd.DataFrame` for `_detect`), and a subclass calling `super()._detect(data)` breaks when parent and child get different types. We accepted breaking custom detectors and documented the migration instead (user guide, "Custom detectors").

**Warn instead of raising on uneven data.** Implemented first. Rejected because a warning still returns results whose windows do not span fixed times, and warnings are easy to miss in operational pipelines.

**Check inside each detector.** Rejected: duplicated code, inconsistent messages, and the requirement stays hidden in the implementation.

## Consequences

**Positive**: Requirements are visible in one line per detector and enforced in one place. Detectors no longer check the index themselves. Errors are raised before detection and say how to fix the data. Custom detectors get the same checks by setting `requires`. Categorising costs about 1 ms for 1M points with a time index, 15 ms with a float index.

**Negative**:

- Breaking for custom detectors: `_fit()`/`_detect()` receive a category instead of pandas. Accessing a pandas attribute on it raises an `AttributeError` that points to `data.frame`.
- Breaking for users: unsorted data raises in every detector except `RangeDetector`, and point-counting detectors raise on uneven data, so raw logger data must be resampled first, which leaves NaN where samples are missing.
- Calendar frequencies (monthly, yearly) are even on the calendar but not in seconds, so they raise.
- A detector declares one requirement for both `_fit()` and `_detect()`.

**Open questions** (PR #102 review):

- Should `DiffDetector` accept uneven data, as ADR-003's rationale suggests?
- Should `SortedData` reject duplicate index values?
- How should calendar frequencies be handled?
- Should a looser float tolerance replace the grid check?
