"""From downloaded files, or from a seed, to the worlds that the detectors read."""

from graphsentinel.errors import UserError


class DataError(UserError, ValueError):
    """A file or a table is not what it should be, or it is not there."""
