"""Breaks the ties between rows with what they say, so that their position means nothing."""

from collections.abc import Iterable
from hashlib import blake2b
from typing import Final

import numpy as np

from graphsentinel.contracts.arrays import Ints

_PERSON: Final = b"graphsentinel"  # another one would give every event another name


def fingerprints(rows: Iterable[str]) -> Ints:
    """Return 63 bits of the BLAKE2b of each text: they fit in a signed integer and are never negative."""
    digests = (blake2b(row.encode(), digest_size=8, person=_PERSON).digest() for row in rows)
    return (np.frombuffer(b"".join(digests), dtype=">u8") >> 1).astype(np.int64)
