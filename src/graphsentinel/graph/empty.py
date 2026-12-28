"""A past in which nothing happened."""

from collections.abc import Sequence
from dataclasses import dataclass

from graphsentinel.contracts.history import Activity, Direction, PastEvent


@dataclass(frozen=True, slots=True)
class NoHistory:
    cut: int

    def recent(self, account: int, limit: int) -> Sequence[PastEvent]:
        return ()

    def last(self, account: int, direction: Direction) -> PastEvent | None:
        return None

    def activity(self, account: int, direction: Direction, minutes: int) -> Activity:
        return Activity(0, 0, 0)

    def pair_events(self, payer: int, payee: int, minutes: int) -> int:
        return 0

    def without(self, events: frozenset[int]) -> "NoHistory":
        return self
