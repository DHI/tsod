# ADR-006: Time zones and calendar frequencies are converted by the user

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

**Calendar frequencies.** Monthly, yearly and business-day data, and daily data with a time zone across a DST change, are regular on the calendar but not in elapsed time. They raise `UnevenSpacingError`.

The hint in `DuplicateIndexError`, `data.groupby(level=0).mean()`, is unsafe for the autumn case: it averages two different hours into one value.

A window must never span another time than the user thinks, without an error.

## Decision

1. **tsod never converts time.** It has no time zone argument and does not guess one. Users attach the time zone to naive local data before detection:

   ```python
   data = data.tz_localize("Europe/Copenhagen", ambiguous="infer")
   ```

   This is enough for hourly or finer data. Converting to UTC afterwards is optional, because steps are elapsed time either way.

2. **Calendar data stays uneven.** Users convert it: `to_period()` for daily, monthly and yearly data, `reset_index(drop=True)` for business days (pandas has deprecated business-day periods).

3. **Errors state facts and suggest no fix.** `UnevenSpacingError` also names the pattern when it recognises one, e.g. steps of 23 h or 25 h at a DST change, or steps of 28 to 31 days as in monthly data. `DuplicateIndexError` says how many values repeat and where the first one is. The user guide explains the choices.

Point 3 amends ADR-005, which gives `DuplicateIndexError` the `groupby` hint. The rest of ADR-005 stands.

Relative time (a `TimedeltaIndex` or a numeric index) needs no conversion if it counts elapsed time. Subtracting the start from naive local timestamps does not give that: the missing and repeated hours remain.

## Alternatives Considered

Scored 1 to 5 per criterion. The scores are judgements, based on tests of how pandas handles each case.

| | No silent wrong results (30%) | User effort (25%) | Fits ADR-005 (15%) | Cost (15%) | Easy to change later (15%) | Total |
|---|---|---|---|---|---|---|
| Document only | 5 | 2 | 5 | 5 | 5 | 4.25 |
| **Document, and name the pattern in the error** | 5 | 3 | 5 | 4 | 5 | **4.35** |
| Accept an explicit `freq` | 5 | 3 | 3 | 3 | 3 | 3.60 |
| Accept an inferred frequency | 4 | 4 | 2 | 3 | 2 | 3.25 |
| tsod converts time | 3 | 3 | 3 | 2 | 2 | 2.70 |

The first two rows assume the `groupby` hint is removed. With the hint they lose a point on silent wrong results.

**Document only.** The smallest change, and nearly as good. Rejected because users meet the error before the guide, and an error that names the pattern tells them which section to read.

**Accept a `DatetimeIndex` whose `freq` is set and matches.** Rejected: `freq` is lost when data is read from CSV, so setting it takes the same effort as `to_period()`, and "evenly spaced" would get a second meaning.

**Accept a frequency found by `pd.infer_freq`.** The most convenient option for complete calendar data. Rejected for now: one missing month makes it return `None`, so the error and the guide are still needed, it does not help naive local data, and removing it later would break users.

**Convert time in tsod**, with a `tz` argument. Rejected: it needs the same `ambiguous` and `nonexistent` choices as pandas, and no default is right for all loggers.

## Consequences

**Positive**: "Evenly spaced" keeps one meaning for every index type. tsod needs no time zone code beyond recognising patterns for the error text. No error suggests a step that gives wrong values.

**Negative**:

- Users must know which time zone their data is in, and convert it themselves.
- tsod cannot detect every DST problem. Gradient detectors accept the 2 h step in spring, and an overwritten hour in autumn leaves no trace. Only the guide can warn about these.
- `ambiguous="infer"` raises when the repeated hour was overwritten. The user must then choose, e.g. `ambiguous="NaT"`, then drop that row and resample the gap it leaves.
- The pattern recognition is extra code to maintain.

**Reversal**: easy. Accepting calendar frequencies or adding a `tz` argument later would not break existing code. Reconsider inferred frequencies if users with monthly or yearly data keep running into the error.

## Implementation

Not done yet:

- `UnevenSpacingError`: remove the `resample()`/`reindex()` suggestion, which already contradicts ADR-005, and name recognised patterns.
- `DuplicateIndexError`: replace the `groupby` hint with the facts.
- User guide: add naive local time, yearly data and business days. Explain when repeated timestamps can be averaged and when they are a DST change.
- When this ADR is accepted, set the status of ADR-005 to "Accepted, amended by ADR-006".
