# ADR-006: Accept 1-D numpy arrays

**Status**: Draft

**Date**: 2026-12

## Context

This decision extends [ADR-004](004-support-both-pandas-series-and-dataframe.md) with a third input type, and reverses the alternative [ADR-002](002-pandas-series-primary-data-structure.md) rejected ("Support multiple input formats", which included numpy arrays).

With the data categories of [ADR-005](005-data-categories.md), every detector except `RangeDetector` checks the index, and the point-counting detectors require evenly spaced data. Users then need an explicit way to say "treat the rows as evenly spaced steps": for values without a meaningful index, or with an index tsod cannot check (e.g. strings). Users of numpy and scikit-learn (whose API tsod follows, [ADR-001](001-scikit-learn-api-pattern.md)) also hold such values as arrays and had to wrap them in a Series first.

## Decision

`fit()`, `detect()` and `validate()` accept a 1-D `np.ndarray` besides a `pd.Series` and a `pd.DataFrame`.

- `validate()` wraps the array in a Series with a `RangeIndex`. Its values therefore count as evenly spaced steps (`EvenlySpacedData`), and every detector accepts it. Gradients are per step.
- `detect()` returns a boolean `np.ndarray` of the same length, keeping input and output types the same as in ADR-004. An `@overload` gives type checkers that return type.
- An array with more than one dimension raises `ValueError`, pointing to a `pd.DataFrame` for several columns.
- When a point-counting detector refuses an index of an unsupported type, `UnsupportedIndexError` suggests passing the values only, e.g. `data.to_numpy()`.

## Alternatives Considered

**Keep pandas only (ADR-002)**: Users could get the same behaviour with `pd.Series(values)` or `data.reset_index(drop=True)`. Rejected because an array is the natural form for values without an index, and the error message can name it as a single, clear route.

**Accept 2-D arrays as several columns**: Rejected. The axis orientation is ambiguous, column names are lost, and a `pd.DataFrame` already covers the case.

**Accept any array-like (lists, tuples)**: Rejected to keep validation narrow; they still raise `WrongInputDataTypeError`.

**Return a Series for array input**: Rejected, because it breaks the input/output symmetry of ADR-004.

## Consequences

**Positive**: numpy users pass their data directly. There is one explicit way to treat rows as evenly spaced steps when the index is missing or can't be checked. The result has the input's type, as for Series and DataFrames.

**Negative**:

- An array bypasses the checks of ADR-005: values taken from unevenly spaced data count as evenly spaced. Passing an array states that the rows are evenly spaced steps; tsod cannot verify it.
- The gradient detectors compute gradients per step, not per unit of time.
- A third input type in `validate()` and in the `detect()` overloads.
