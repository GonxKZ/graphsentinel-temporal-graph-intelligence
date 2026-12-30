"""What part of the laundering reaches the queue, as far as the audits of the other operations can tell."""

from dataclasses import dataclass, fields

from scipy.stats import beta

from graphsentinel.contracts.monitoring import Span


@dataclass(frozen=True, slots=True)
class Reviewed:
    """Cases of one side of the threshold. Undecided: still open, or closed with an "I do not know"."""

    illicit: int
    licit: int
    undecided: int = 0

    def __post_init__(self) -> None:
        if any(getattr(self, one.name) < 0 for one in fields(self)):
            raise ValueError("a number of cases cannot be negative")

    @property
    def cases(self) -> int:
        return self.illicit + self.licit + self.undecided


@dataclass(frozen=True, slots=True)
class Audit:
    """Between which limits the sensitivity is: the part of the illicit operations that gave an alert.

    It is measured against the verdicts. If whoever reviews is wrong, no interval sees it.
    """

    all_licit: Span  # if everything undecided turned out to be licit
    all_illicit: Span  # if it turned out to be illicit
    bounds: Span  # whatever it turns out to be, also if the alerts and the audits go different ways

    def enough_for(self, sensitivity: float) -> bool:
        """Tell whether the audits let anybody claim at least this sensitivity."""
        return self.bounds.low >= sensitivity


def audited_sensitivity(alerts: Reviewed, audits: Reviewed, under: int, confidence: float = 0.95) -> Audit:
    """Bound the sensitivity with the audits of a random part of the `under` operations below the threshold.

    All of them must have had the same chance of being audited: a period in which it changed has to be
    split. The limits are the exact ones of Clopper and Pearson, because with so few findings the
    usual interval is wrong much more often than it says.
    """
    if audits.cases > under:
        raise ValueError(f"there cannot be more audits than operations, {audits.cases} of {under}")
    caught = (alerts.illicit, alerts.illicit + alerts.undecided)
    hits = (audits.illicit, audits.illicit + audits.undecided)

    def low(caught: int, hits: int) -> float:
        missed = under * _upper(hits, audits.cases, confidence)
        return caught / (caught + missed) if caught else 0.0

    def high(caught: int, hits: int) -> float:
        missed = under * _lower(hits, audits.cases, confidence)
        return caught / (caught + missed) if caught + missed else 1.0

    return Audit(
        all_licit=Span(low=low(caught[0], hits[0]), high=high(caught[0], hits[0])),
        all_illicit=Span(low=low(caught[1], hits[1]), high=high(caught[1], hits[1])),
        bounds=Span(low=low(caught[0], hits[1]), high=high(caught[1], hits[0])),
    )


def _lower(hits: int, cases: int, confidence: float) -> float:
    return float(beta.ppf((1 - confidence) / 2, hits, cases - hits + 1)) if hits else 0.0


def _upper(hits: int, cases: int, confidence: float) -> float:
    return float(beta.ppf((1 + confidence) / 2, hits + 1, cases - hits)) if hits < cases else 1.0
