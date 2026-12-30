"""From downloaded files, or from a seed, to the worlds that the detectors read."""

from typing import Final

from graphsentinel.errors import UserError

# A file, or the tables of a data set, wait in a folder with this prefix until they are whole. A process
# that is killed leaves it behind.
UNFINISHED: Final = ".unfinished-"


class DataError(UserError, ValueError):
    """A file or a table is not what it should be, or it is not there."""
