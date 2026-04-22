"""Custom exceptions for the fincontagion library."""


class FinContagionError(Exception):
    """Base error for all library-level exceptions."""


class ValidationError(FinContagionError, ValueError):
    """Input data has the wrong shape, type, or values."""


class DataDownloadError(FinContagionError):
    """Could not download price data from a provider."""


class EmptyDataError(FinContagionError):
    """Data exists but is empty after filtering/cleaning."""


class InvalidParameterError(FinContagionError, ValueError):
    """One or more function parameters are invalid."""


class EstimationError(FinContagionError):
    """Model parameter estimation failed."""
