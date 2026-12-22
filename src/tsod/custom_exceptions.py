class WrongInputDataTypeError(Exception):
    def __init__(
        self, message="Input data must be a pandas.Series or pandas.DataFrame."
    ):
        self.message = message
        super().__init__(self.message)


class NotFittedError(Exception):
    def __init__(self, message="Please call fit() before detect().", tip=""):
        self.message = " ".join([message, tip])
        super().__init__(self.message)


class NoRangeDefinedError(NotFittedError):
    def __init__(
        self, message="Or specify min/max range when instantiating detector object."
    ):
        super().__init__(message)


class InvalidArgumentError(Exception):
    def __init__(self, argument_name, requirement):
        self.message = f"{argument_name} must be {requirement}."
        super().__init__(self.message)


class NotIntegerError(InvalidArgumentError):
    def __init__(self, argument_name):
        super().__init__(argument_name, "an integer")


class WrongInputSizeError(ValueError):
    pass


class UnsupportedIndexError(TypeError):
    """The index is not a DatetimeIndex, TimedeltaIndex, PeriodIndex or numeric index."""


class UnsortedIndexError(ValueError):
    """The index is not sorted in increasing order."""


class DuplicateIndexError(ValueError):
    """The index holds the same value more than once."""


class UnevenSpacingError(ValueError):
    """A detector that requires evenly spaced data got unevenly spaced data."""


class GridMismatchError(ValueError):
    """The index of the data to detect is not on the grid of the data the detector was fitted on."""
