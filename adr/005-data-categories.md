# ADR-005: Data categories checked against a `requires` attribute

**Status**: Draft

**Date**: 2026-12

## Context

Detectors silently assumed things about the index of their input. `DiffDetector`, `RollingStandardDeviationDetector` and `HampelDetector` count data points (`diff()`, integer `rolling()` windows, the Hampel loop) and never look at the index. On data with gaps or jitter they still run, but "one step" or "a window of 10 points" no longer means a fixed time span, so the results look valid while being wrong. Raw logger data usually has such gaps. Other assumptions (a numeric or time index, increasing order) were checked in some detectors (e.g. inside `_gradient`) and not in others.

We wanted each detector to state what data it needs, and the library to check that once, in one place, before the detector runs.

This decision amends [ADR-003](003-time-aware-detectors.md): time-agnostic detectors no longer accept any index, and the point-counting ones require evenly spaced data. ADR-003's split between time-aware and time-agnostic detectors stands.

## Decision

Users still pass a `pd.Series` or `pd.DataFrame`. Internally, `fit()` and `detect()` sort the input into the most specific of four nested *data categories* (`tsod.data`):

```
SeriesData                    any index, any order
└── IndexedData               DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric index, any order
    └── SortedData            index strictly increasing: sorted, no duplicates, no NaN/NaT
        └── EvenlySpacedData  every index step exactly equal
```

Each detector declares the category it needs in the class attribute `requires` (default `IndexedData`). Only `RangeDetector` and `CombinedDetector` declare `SeriesData`: Range never reads the index, and Combined leaves the check to its detectors. The default is `IndexedData` rather than `SeriesData`, so a custom detector accepts an index of strings or other objects only when its author says so. The base class checks the category against `requires` and raises `UnsupportedIndexError`, `UnsortedIndexError`, `DuplicateIndexError` or `UnevenSpacingError`. `UnevenSpacingError` reports facts only: how many steps differ from the most common step, that step, and the first pair of index values with another step. How to make the steps equal is left to the user guide.

`_fit()` and `_detect()` always receive the category object, hinted as `data: SeriesData`, and read the pandas data from `data.frame` or `data.series`.

`SortedData` excludes duplicate index values. Detectors that compare neighbours would otherwise divide by a zero time step or count a repeated timestamp as a step, so duplicates raise `DuplicateIndexError` up front, with a hint to combine them (`data.groupby(level=0).mean()`). `RangeDetector` looks at each value on its own and still accepts them.

Even spacing is strict for every index type: all steps must be exactly equal. Datetime, timedelta, period and integer steps are compared as integers so they stay exact above 2**53. Float steps get no tolerance either, so a float index with step 0.1 is uneven. A tolerance would be a heuristic that differs from the time indexes, and the user can always make the index exact, e.g. by scaling it to whole numbers.

## Alternatives Considered

**Declare the requirement in the type hint of `data`** (e.g. `def _detect(self, data: EvenlySpacedData)`), read at runtime with `typing.get_type_hints`. This was implemented first, so the signature would be both the documentation and the check. Rejected because a subclass that narrows a parameter type breaks the Liskov substitution principle: the base promises to accept any `SeriesData`, so type checkers (ty) flagged every detector, and would flag custom detectors in users' projects too. The narrow hint brought no typing benefit, since the categories add no attributes. It also needed reflection with a fallback for hints that cannot be resolved.

**Generic base class** (`class DiffDetector(Detector[EvenlySpacedData])`). Type-correct, but every class declaration changes, the requirement is written twice (generic parameter and hint), and custom detectors must learn the generic. Rejected as heavier than needed.

**Hint `data: Any` in the base class.** Silences the type checker with a two-line change, but keeps the reflection and gives up typing on the base signature. Rejected.

**Ignore the `incompatible-method-override` rule.** Hides real override bugs in tsod and does nothing for users' type checkers. Rejected.

**Pass plain pandas to detectors without a category hint**, to keep custom detectors written for tsod 0.3 working. Rejected: it needs a second code path (a `pd.Series` for `_fit`, a `pd.DataFrame` for `_detect`), and a subclass calling `super()._detect(data)` breaks when parent and child get different types. We accepted breaking custom detectors and documented the migration instead (user guide, "Custom detectors").

**Suggest the fix in `UnevenSpacingError`** (a resample at the median step for a time index, a reindex for an integer index, a scale to whole numbers for a float index). Implemented first. Rejected in the PR #102 review: the suggestion has to guess an aggregation (`.mean()` is wrong for rainfall, which must be summed), its integer reindex dropped values off the grid, and it gave resample calls that fail for monthly data and for daily data across a DST change. The guide explains the choices instead.

**Warn instead of raising on uneven data.** Implemented first. Rejected because a warning still returns results whose windows do not span fixed times, and warnings are easy to miss in operational pipelines.

**Check inside each detector.** Rejected: duplicated code, inconsistent messages, and the requirement stays hidden in the implementation.

## Consequences

**Positive**: Requirements are visible in one line per detector and enforced in one place. Detectors no longer check the index themselves. Errors are raised before detection and say how to fix the data. Custom detectors get the same checks by setting `requires`. Categorising costs about 3 ms for 1M points with a time index, 7 ms with a float index.

**Negative**:

- Breaking for custom detectors: `_fit()`/`_detect()` receive a category instead of pandas. Accessing a pandas attribute on it raises an `AttributeError` that points to `data.frame`.
- Breaking for users: unsorted data and duplicate timestamps raise in every detector except `RangeDetector`, and point-counting detectors raise on uneven data, so raw logger data must be resampled first, which leaves NaN where samples are missing.
- Calendar frequencies (monthly, yearly) are even on the calendar but not in seconds, so they raise.
- A detector declares one requirement for both `_fit()` and `_detect()`.

`ConstantValueDetector` requires `SortedData`, not `EvenlySpacedData` (agreed in the PR #102 review): its window is a number of neighbouring values that must be equal, and a stuck sensor repeats its value whatever the time between samples. Requiring even spacing would make users resample first, and the NaN that resampling leaves would break up constant runs.

`DiffDetector` requires `SortedData` too (agreed in the PR #102 review). It finds jumps: the change from one sample to the next, whatever the time between them, as ADR-003 intended. On evenly spaced data it would only differ from `GradientDetector` by the unit of its threshold. Requiring even spacing would not make it handle gaps either: resampling leaves NaN in a gap, so a jump across it would never be flagged. Data logged only when the value changes is uneven by design, and a jump per sample is what matters there.

**Open questions** (PR #102 review):

- How should calendar frequencies be handled?
