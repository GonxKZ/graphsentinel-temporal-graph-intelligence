"""Methods that order the candidates of a case by how much they matter, one module each."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from graphsentinel.components import Family
from graphsentinel.contracts.arrays import Floats
from graphsentinel.explain.cases import Case


@dataclass(frozen=True, slots=True)
class RankerSpec[C: Case]:
    """The value called `RANKER`."""

    rank: Callable[[C, int], Floats]  # importance of each candidate; the number is the seed
    case: type[C] | None = None  # absent when any case will do
    needs: tuple[str, ...] = ()  # attributes without which the method makes no sense

    def fits(self, case: Case) -> bool:
        return (self.case is None or isinstance(case, self.case)) and set(
            self.needs
        ) <= case.attributes.keys()


RANKERS: Final = Family[RankerSpec[Any]]("graphsentinel.explain.rankers", "RANKER", RankerSpec)
