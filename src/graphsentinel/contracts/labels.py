"""Classes of the targets, with the instant at which each one became known."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Self

import numpy as np

from graphsentinel.contracts.arrays import Ints, Mask

NEVER: Final = np.iinfo(np.int64).max


@dataclass(frozen=True, slots=True)
class Labels:
    """Class of each target and when it became known.

    An unknown class never turns into a number: classes only come out through
    `select`, which leaves out every target whose class was not known in time.
    """

    _illicit: Mask
    _known_at: Ints

    @classmethod
    def from_optional(cls, illicit: Sequence[bool | None], known_at: Ints) -> Self:
        values = np.array([bool(value) for value in illicit], dtype=np.bool_)
        unknown = np.array([value is None for value in illicit], dtype=np.bool_)
        if len(values) != len(known_at):
            raise ValueError("every class needs the instant at which it became known")
        return cls(values, np.where(unknown, NEVER, known_at))

    def __len__(self) -> int:
        return len(self._known_at)

    def known(self, before: int = NEVER) -> Mask:
        """Tell which targets had a class strictly before that instant."""
        return self._known_at < before

    def select(self, targets: Ints, before: int = NEVER) -> tuple[Ints, Mask]:
        """Return the targets whose class was known before that instant, and whether each is illicit."""
        kept = targets[self.known(before)[targets]]
        return kept, self._illicit[kept]

    def take(self, positions: Ints) -> Self:
        """Reorder or repeat classes; each one travels with the instant at which it became known."""
        return type(self)(self._illicit[positions], self._known_at[positions])

    def hide(self, which: Mask) -> Self:
        """Return the same classes, with those targets as unknown."""
        return type(self)(self._illicit, np.where(which, NEVER, self._known_at))

    def unknown_as_licit(self, known_at: Ints) -> Self:
        """Make the common mistake on purpose. Only the control that measures its damage may call this."""
        unknown = ~self.known()
        return type(self)(self._illicit & ~unknown, np.where(unknown, known_at, self._known_at))
