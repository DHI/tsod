# ADR-006: Time zones and calendar frequencies are stated by the user

**Status**: Draft

**Date**: 2026-12

## Context

tsod measures time steps as elapsed time, and `RollingStandardDeviationDetector` and `HampelDetector` require all steps to be equal ([ADR-005](005-data-categories.md)). Two common kinds of water data do not fit that rule, and ADR-005 left calendar frequencies as an open question.

**Naive local time.** dfs files hold no time zone, and mikeio1d returns timestamps without one. Data in a fixed offset, such as UTC or standard time all year, is unaffected. Data that follows local clock time is not:

| Hourly naive local data | What tsod sees | Result |
|---|---|---|
| Spring | one step of 2 h, where 1 h passed | `UnevenSpacingError` in RollingStd and Hampel. Gradient detectors compute half the true rate at that step, without an error |
| Autumn, both 02:00 rows kept | a repeated timestamp | `DuplicateIndexError` |
| Autumn, the second 02:00 overwrote the first | equal steps | no error, one hour is lost |

**Calendar frequencies.** Monthly, yearly and business-day data, and daily data with a time zone across a DST change, are regular on the calendar but not in elapsed time. They raise `UnevenSpacingError`, even when they come straight from pandas: a user who runs `data.resample("ME").mean()` has made the data monthly on purpose and expects tsod to accept it as evenly spaced.

The hint in `DuplicateIndexError`, `data.groupby(level=0).mean()`, is unsafe for the autumn case: it averages two different hours into one value.

A window must never span other steps than the user thinks, without an error.

## Decision

1. **tsod never converts time.** It has no time zone argument and does not guess one. Users attach the time zone to naive local data before detection, resolving ambiguous and nonexistent times according to how the data was recorded:

   ```python
   data = data.tz_localize("Europe/Copenhagen", ambiguous="infer")
   ```

   This is enough for hourly or finer data. Converting to UTC afterwards is optional, because steps are elapsed time either way.

2. **A calendar frequency set on the index counts as evenly spaced.** A time index is considered evenly spaced if consecutive timestamps have equal elapsed durations, or if the index has a valid pandas frequency defining regular calendar spacing (`index.freq` is set).

   tsod does not infer calendar frequencies. It accepts an existing `index.freq`, which pandas validates against the index. For data without frequency metadata, users must explicitly establish the intended frequency. `resample()` sets it, so `data.resample("ME").mean()` is accepted as it is. Users can establish a calendar frequency with `asfreq()`, e.g. `data.asfreq("MS")`, provided the timestamps align with the chosen frequency. This also inserts missing periods with NaN. Otherwise, users must choose an appropriate conversion.

   Window-based detectors count observations, not elapsed time. A window of 12 observations is 12 months for monthly data, 12 hours for hourly data and 12 business days for business-day data. With a calendar frequency, "evenly spaced" means that each step is one period of that frequency, not a fixed duration.

   Naive local time still raises at a DST change: pandas does not allow `freq="h"` on a naive index with a missing or repeated hour.

3. **`UnevenSpacingError` and `DuplicateIndexError` state facts and suggest no fix.** `UnevenSpacingError` also names the pattern when it recognises one, e.g. steps of 23 h or 25 h at a DST change, or steps of 28 to 31 days as in monthly data without `freq`. `DuplicateIndexError` says how many values repeat and where the first one is. The user guide explains the choices. The hints in `UnsupportedIndexError` and `UnsortedIndexError` (`pd.to_datetime`, `sort_index()`, dropping NaN/NaT) stay: they need no guess about the data.

Points 2 and 3 amend ADR-005: point 2 its rule that even spacing is strict for every index type, point 3 the `groupby` hint in `DuplicateIndexError`. The rest of ADR-005 stands.

Relative time (a `TimedeltaIndex` or a numeric index) needs no conversion if it counts elapsed time. Subtracting the start from naive local timestamps does not give that: the missing and repeated hours remain.

## Alternatives Considered

| | `resample("ME")` output accepted | Gaps accepted without an error | "Evenly spaced" means | Easy to change later |
|---|---|---|---|---|
| Elapsed time only, name the pattern in the error | no | no | equal elapsed steps | yes |
| **Accept an explicit `freq`** | yes | no | equal elapsed steps, or a frequency the user set | yes |
| Accept an inferred frequency | yes | yes, if the gaps are regular | equal elapsed steps, or any pattern pandas finds | no |
| tsod converts time | no | no | equal elapsed steps | no |

**Elapsed time only**, with the pattern named in the error, as in the first draft of this ADR. Rejected: data from pandas' own `resample("ME")` would raise, and users would have to convert it again with `to_period()`.

**Accept a frequency found by `pd.infer_freq`.** The most convenient option for complete calendar data. Rejected: tsod does not infer calendar frequencies. For data without frequency metadata, users must explicitly establish the intended frequency.

**Convert time in tsod**, with a `tz` argument. Rejected: it needs the same `ambiguous` and `nonexistent` choices as pandas, and no default is right for all loggers.

## Consequences

**Positive**: Output of `resample()` with a calendar frequency is accepted without conversion. tsod needs no time zone code and no frequency inference. No error suggests a step that gives wrong values.

**Negative**:

- "Evenly spaced" gets a second meaning for a `DatetimeIndex`: equal elapsed steps, or a frequency set on the index. A set `freq` is trusted as the user's statement, also an unusual one such as business hours.
- `freq` is lost when data is read from a file, and `tz_localize` with a DST time zone drops it. Users set it again, e.g. with `asfreq("D")` after localizing daily data.
- Steps of `EvenlySpacedData` with a calendar frequency are equal periods, not equal durations. A detector that needs a fixed elapsed duration per step must not rely on `EvenlySpacedData` alone, and must use the elapsed time between points, as the Gradient detectors do.
- Users must know which time zone their data is in, and convert it themselves.
- tsod cannot detect every DST problem. Gradient detectors accept the 2 h step in spring, and an overwritten hour in autumn leaves no trace. Only the guide can warn about these.
- `ambiguous="infer"` raises when the repeated hour was overwritten. The user must then choose, e.g. `ambiguous="NaT"`, then drop that row and resample the gap it leaves.
- The pattern recognition is extra code to maintain.

**Reversal**: adding inferred frequencies or a `tz` argument later would not break existing code. Removing the `freq` rule would break users who rely on it.

## Implementation

Not done yet:

- `SortedData.is_evenly_spaced()` in `data.py`: also return `True` for a `DatetimeIndex` whose `freq` is set. `freq` survives `Detector.validate()`, so `categorize()` sees it.
- Tests: monthly data with `freq` is evenly spaced, without `freq` it is not (`test_calendar_months_are_uneven`). Add `CustomBusinessDay` with holidays, and naive local time at a DST change, which still raises.
- `UnevenSpacingError`: remove the `resample()`/`reindex()` suggestion, which already contradicts ADR-005, and name recognised patterns.
- `DuplicateIndexError`: replace the `groupby` hint with the facts.
- User guide: rewrite the calendar section around `freq` and `asfreq`, and drop the `daily.tz_localize(None)` advice. Add naive local time. Explain when repeated timestamps can be averaged and when they are a DST change.
- CLAUDE.md: update "monthly periods are even, monthly timestamps are not".
- When this ADR is accepted, set the status of ADR-005 to "Accepted, amended by ADR-006".
