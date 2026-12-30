"""What the service remembers: operations, analyses and decisions, in one SQLite file that only grows."""

from math import inf


def wal_is_safe(version: tuple[int, int, int]) -> bool:
    """Tell whether SQLite has the fix of its WAL-reset bug: 3.51.3, and also 3.44.6 and 3.50.7."""
    return version >= (3, 51, 3) or version[2] >= {44: 6, 50: 7}.get(version[1], inf)
