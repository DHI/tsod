"""What `fit()` needs from the data to learn from it.

A detector declares a fit requirement in its property `fit_requirement`.
`Detector.fit()` checks the data against it after the `requires` check and
before `_fit()`, and raises `ValueError` when the requirement is not met:
``<Detector>.fit() needs <what is missing>``.
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .data import SeriesData


class FitRequirement(ABC):
    """A condition the data passed to `fit()` must meet.

    Subclasses implement `unmet`, which describes what is missing. `fit()`
    adds the detector's name, so every message starts the same way.
    """

    @abstractmethod
    def unmet(self, data: SeriesData) -> str | None:
        """Describe what `data` lacks, or return None if it meets the requirement.

        Parameters
        ----------
        data : SeriesData
            The data passed to `_fit()`; read the values from `data.series`.

        Returns
        -------
        str or None
            What is missing, completing the sentence
            ``<Detector>.fit() needs ...``, or None.
        """


class ConsecutiveFinite(FitRequirement):
    """At least `n` consecutive finite values (neither NaN nor infinite).

    For detectors whose `_fit()` learns from runs of neighbouring values:
    1 for a threshold on the values themselves, 2 for differences between
    neighbours, the window size for a rolling window.

    Parameters
    ----------
    n : int
        Consecutive finite values one learned value needs, at least 1.
    """

    def __init__(self, n: int):
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        self.n = n

    def unmet(self, data: SeriesData) -> str | None:
        series = data.series
        finite = pd.Series(np.isfinite(series.to_numpy(dtype=float, na_value=np.nan)))
        if (finite.rolling(self.n).sum() == self.n).any():
            return None
        needs = (
            "1 finite value" if self.n == 1 else f"{self.n} consecutive finite values"
        )
        points = "point" if len(series) == 1 else "points"
        return f"at least {needs}; got {len(series)} {points}, {finite.sum()} finite."

    def __repr__(self) -> str:
        return f"ConsecutiveFinite({self.n})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ConsecutiveFinite) and other.n == self.n

    def __hash__(self) -> int:
        return hash((ConsecutiveFinite, self.n))
