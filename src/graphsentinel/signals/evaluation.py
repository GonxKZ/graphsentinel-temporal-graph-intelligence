"""Choose the constants of the signals, and compare each signal with what happened afterwards.

The scores have to be of days that the model had not learnt from: it already knew the answer of the others,
and with them any derived risk would look good. `unseen` makes sure of it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from itertools import product
from typing import Final

import numpy as np
from scipy.optimize import minimize

from graphsentinel.contracts.arrays import Floats, Ints, Mask
from graphsentinel.contracts.events import Attempts, EventLog
from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.contracts.timing import Period
from graphsentinel.graph.columns import DAY, WEEK
from graphsentinel.signals.accounts import account_risks, fell_before, highest, latest
from graphsentinel.signals.risk import joined, only

HALF_LIVES: Final = (DAY, 3 * DAY, WEEK)
PRIOR_EVENTS: Final = (1, 5, 20)
USUAL: Final = (3 * DAY, 5)  # what stays when the days that there are cannot tell them apart
THRESHOLDS: Final = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
HALF_SEEN: Final = 3  # an attempt with fewer operations in sight has nothing to join
DRAWS: Final = 2000

DERIVED: Final = "derived"
FELL_BEFORE: Final = "fell_before"


def unseen(parts: Sequence[tuple[Period, ScoredEvents]]) -> ScoredEvents:
    """Join what several models said, each one of days later than those that it learnt from."""
    if any(np.any(scored.minute < period.train_end) for period, scored in parts):
        raise ValueError("a model already knows the answer of the days that it learnt from")
    every = ScoredEvents(
        *(np.concatenate([getattr(one, name.name) for _, one in parts]) for name in fields(ScoredEvents))
    )
    if len(np.unique(every.event)) != len(every.event):
        raise ValueError("two models scored the same operation")
    return only(every, np.argsort(every.event))


def by_holder(log: EventLog, scored: ScoredEvents, owner: Ints) -> tuple[EventLog, ScoredEvents]:
    """Put the holder in the place of each account, so that a signal adds up all the accounts of a holder."""
    holders = int(owner.max()) + 1
    return (
        replace(log, payer=owner[log.payer], payee=owner[log.payee], accounts=holders),
        replace(scored, payer=owner[scored.payer], payee=owner[scored.payee]),
    )


@dataclass(frozen=True, slots=True)
class Outcome:
    """Who took part in laundering during a stretch, among those who operated in it.

    Whoever has operations of unknown class and none of laundering is left out: nobody knows.
    """

    ends: Ints  # one row each: an account, or the payer and the payee of a pair
    guilty: Mask
    block: Ints  # those of one scheme share it, because they are not independent cases


def outcome(log: EventLog, attempts: Attempts, start: int, end: int, *, pairs: bool = False) -> Outcome:
    events = log.between(start, end)
    payer, payee = log.payer[events], log.payee[events]
    code = payer * log.accounts + payee if pairs else np.concatenate([payer, payee])
    event = events if pairs else np.concatenate([events, events])
    names, who = np.unique(code, return_inverse=True)
    ends = np.stack(np.divmod(names, log.accounts), axis=1) if pairs else names[:, None]
    known, illicit = log.labels.select(events)
    crimes = known[illicit]
    crime = np.isin(event, crimes)
    guilty = np.bincount(who, crime, len(names)) > 0
    doubtful = np.bincount(who, ~log.labels.known()[event], len(names)) > 0
    block = len(crimes) + ends[:, 0]
    block[who[crime]] = _schemes(log, attempts, crimes)[np.searchsorted(crimes, event[crime])]
    kept = guilty | ~doubtful
    if not guilty.any():
        raise ValueError("nobody is known to launder in that stretch, so there is nobody to foresee")
    return Outcome(ends[kept], guilty[kept], block[kept])


def _schemes(log: EventLog, attempts: Attempts, crimes: Ints) -> Ints:
    """Number laundering operations: the same number for a known attempt or for a chain of shared accounts."""
    attempt = np.full(len(log), -1, dtype=np.int64)
    here = attempts.event < len(log)  # a log that was cut comes with the attempts of the whole file
    attempt[attempts.event[here]] = attempts.attempt[here]
    named = crimes[attempt[crimes] >= 0]
    # Each attempt works as one more account, which all of its operations share.
    payer = np.concatenate([log.payer[crimes], log.payer[named]])
    payee = np.concatenate([log.payee[crimes], log.accounts + attempt[named]])
    return joined(payer, payee)[: len(crimes)]


def signals(
    log: EventLog, scored: ScoredEvents, ends: Ints, now: int, settings: RiskSettings, label_delay: int
) -> dict[str, Floats]:
    """Return what was known at `now` of each entity: the derived risk and the simple rules to beat."""
    prior = settings.prior_risk
    of_accounts = {
        DERIVED: account_risks(scored, log.accounts, now, settings).risk,
        "highest": highest(scored, log.accounts, now, prior),
        "latest": latest(scored, log.accounts, now, prior),
        FELL_BEFORE: fell_before(log, now, label_delay).astype(np.float64),
    }
    return {name: both_ends(risk, ends) for name, risk in of_accounts.items()}


def both_ends(risk: Floats, ends: Ints) -> Floats:
    """Join the ends of each pair as `relation_risk` does. An account alone keeps its risk."""
    return 1 - np.prod(1 - risk[ends], axis=1)


def average_precision(guilty: Mask, risk: Floats, times: Floats | None = None) -> float:
    """Average the precision at each risk that finds somebody guilty. Equal risks are found together.

    With `times`, each entity counts as if it were there that many times. NaN when nobody guilty is left.
    """
    return _precision(guilty, _cuts(guilty, risk), np.ones(len(risk)) if times is None else times)


def _cuts(guilty: Mask, risk: Floats) -> Ints:
    """Number each entity by the first cut that includes it, with one cut at each risk of a guilty one."""
    cuts = np.unique(risk[guilty])
    return len(cuts) - np.searchsorted(cuts, risk, side="right")


def _precision(guilty: Mask, cut: Ints, weight: Floats) -> float:
    """Weigh each entity, so that a new draw of them needs no sorting."""
    count = int(cut[guilty].max()) + 1  # beyond the last cut there is nobody guilty
    seen = np.cumsum(np.bincount(cut, weight, count)[:count])
    found = np.cumsum(np.bincount(cut[guilty], weight[guilty], count))
    if not found[-1]:
        return float("nan")
    precision = np.divide(found, seen, out=np.zeros(count), where=seen > 0)
    return float(np.diff(found, prepend=0) @ precision / found[-1])


def found_among(guilty: Mask, risk: Floats, size: int) -> float:
    """Return the part of the guilty that is among the `size` riskiest. Chance decides between equals."""
    if not size:
        return 0.0
    last = np.partition(risk, -size)[-size]
    above, tied = risk > last, risk == last
    lucky = (size - above.sum()) / tied.sum()
    return float((guilty[above].sum() + lucky * guilty[tied].sum()) / guilty.sum())


def _drawn(found: Outcome, risks: Sequence[Floats], draws: int, seed: int) -> Floats:
    """Draw whole blocks again and again. Return the average precision of each risk in each draw."""
    rng = np.random.default_rng(seed)
    names, block = np.unique(found.block, return_inverse=True)
    cuts = [_cuts(found.guilty, risk) for risk in risks]
    rows: list[list[float]] = []
    for _ in range(draws):
        times = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))
        weight = times[block].astype(np.float64)
        rows.append([_precision(found.guilty, cut, weight) for cut in cuts])
    return np.array(rows)


@dataclass(frozen=True, slots=True)
class Verdict:
    """How well a signal orders who was going to launder."""

    signal: str
    average_precision: float
    found: float  # part of the guilty among its first `Comparison.looked`
    lead: float  # average precision of the derived risk minus that of this signal
    interval: tuple[float, float]  # of the lead, in 95 of every 100 draws


@dataclass(frozen=True, slots=True)
class Comparison:
    entities: int
    guilty: int
    looked: int  # as many as those who fell before: with the same size for all, the signals can be compared
    verdicts: tuple[Verdict, ...]


def compare(found: Outcome, risks: Mapping[str, Floats], *, draws: int = DRAWS, seed: int = 0) -> Comparison:
    """Compare each signal with the derived risk, on the same entities and in the same draws."""
    names, looked = list(risks), int(np.count_nonzero(risks[FELL_BEFORE]))
    drawn = _drawn(found, [risks[name] for name in names], draws, seed)
    leads = drawn[:, [names.index(DERIVED)]] - drawn
    low, high = np.nanquantile(leads, [0.025, 0.975], axis=0)
    precision = [average_precision(found.guilty, risks[name]) for name in names]
    return Comparison(
        entities=len(found.guilty),
        guilty=int(found.guilty.sum()),
        looked=looked,
        verdicts=tuple(
            Verdict(
                signal=name,
                average_precision=precision[place],
                found=found_among(found.guilty, risks[name], looked),
                lead=precision[names.index(DERIVED)] - precision[place],
                interval=(float(low[place]), float(high[place])),
            )
            for place, name in enumerate(names)
        ),
    )


@dataclass(frozen=True, slots=True)
class Choice:
    settings: RiskSettings
    tried: tuple[tuple[RiskSettings, float], ...]  # with the average precision of each
    told_apart: bool  # False: none beats the usual ones by more than luck gives, and the usual ones stay


def choose_settings(
    log: EventLog,
    scored: ScoredEvents,
    found: Outcome,
    now: int,
    base: RiskSettings,
    *,
    draws: int = DRAWS,
    seed: int = 0,
) -> Choice:
    """Choose the half-life and the weight of the prior that best foresee who falls after `now`.

    The best of nine always looks good. It wins only if its lead is larger than the largest one that
    all of them reach by luck in 95 of every 100 draws.
    """
    constants = list(product(HALF_LIVES, PRIOR_EVENTS))
    tried = [
        base.model_copy(update={"half_life_minutes": half_life, "prior_events": events})
        for half_life, events in constants
    ]
    risks = [both_ends(account_risks(scored, log.accounts, now, one).risk, found.ends) for one in tried]
    precision = np.array([average_precision(found.guilty, risk) for risk in risks])
    usual = constants.index(USUAL)
    lead, drawn = precision - precision[usual], _drawn(found, risks, draws, seed)
    luck = (drawn - drawn[:, [usual]] - lead).max(axis=1)
    best = int(precision.argmax())
    told_apart = bool(lead[best] > np.nanquantile(luck, 0.95))
    pairs = tuple(zip(tried, precision.tolist(), strict=True))
    return Choice(tried[best if told_apart else usual], pairs, told_apart)


@dataclass(frozen=True, slots=True)
class GroupScore:
    """What the groups show of the attempts that were half seen at some instant, with one threshold."""

    threshold: float
    attempts: int
    found: float  # part of what was in sight of an attempt that its group holds; the average of all
    clean: float  # part of that group that belongs to the attempt; the average of those with a group
    both: float  # harmonic mean of the two in each attempt, zero without a group; the average of all
    groups: int
    alien: int  # groups without any operation of an attempt


def group_scores(
    scored: ScoredEvents,
    attempts: Attempts,
    now: int,
    settings: RiskSettings,
    thresholds: Sequence[float] = THRESHOLDS,
) -> tuple[GroupScore, ...]:
    """Try each threshold with the operations that could be seen at `now`, also of the attempts."""
    lately = only(scored, (scored.minute >= now - settings.group_minutes) & (scored.minute < now))
    attempt = np.full(len(lately.event), -1, dtype=np.int64)
    in_sight = np.isin(attempts.event, lately.event)
    attempt[np.searchsorted(lately.event, attempts.event[in_sight])] = attempts.attempt[in_sight]
    size = np.bincount(attempt[attempt >= 0], minlength=len(attempts.kind))
    if not np.any(size >= HALF_SEEN):
        raise ValueError(f"no attempt had {HALF_SEEN} scored operations in sight")
    return tuple(_group_score(lately, attempt, size, threshold) for threshold in thresholds)


def _group_score(lately: ScoredEvents, attempt: Ints, size: Ints, threshold: float) -> GroupScore:
    kept = np.flatnonzero(lately.probability >= threshold)
    group, own = joined(lately.payer[kept], lately.payee[kept]), attempt[kept]
    total = np.bincount(group)
    half_seen = np.flatnonzero(size >= HALF_SEEN).tolist()
    found, clean, both = [0.0] * len(half_seen), list[float](), [0.0] * len(half_seen)
    for place, one in enumerate(half_seen):
        shared = np.bincount(group[own == one])
        if len(shared):
            held, wide = max((int(shared[at]), -int(total[at])) for at in np.flatnonzero(shared))
            found[place] = held / size[one]
            clean.append(held / -wide)
            both[place] = 2 * held / (size[one] - wide)
    return GroupScore(
        threshold=threshold,
        attempts=len(half_seen),
        found=float(np.mean(found)),
        clean=float(np.mean(clean)) if clean else 0.0,
        both=float(np.mean(both)),
        groups=len(total),
        alien=len(total) - len(np.unique(group[own >= 0])),
    )


def choose_threshold(scores: Sequence[GroupScore]) -> GroupScore:
    """Look at once at what is found and at what is left over. Between equals, the one that shows less."""
    return max(scores, key=lambda one: (one.both, one.threshold))


@dataclass(frozen=True, slots=True)
class FittedRelation:
    """A logistic regression over `relation_columns`. It has to beat the formula that needs no fitting."""

    weights: tuple[float, ...]  # one per column, and the intercept

    def risk(self, columns: Floats) -> Floats:
        return np.exp(-np.logaddexp(0, -(columns @ np.array(self.weights[:-1]) + self.weights[-1])))


def relation_columns(log: EventLog, risk: Floats, ends: Ints, now: int, minutes: int) -> Floats:
    """Return the logit of both risks, and the payments and the dollars already sent in that direction."""
    events = log.between(now - minutes, now)
    names = ends[:, 0] * log.accounts + ends[:, 1]
    order = np.argsort(names)
    code = log.payer[events] * log.accounts + log.payee[events]
    place = np.minimum(np.searchsorted(names[order], code), len(names) - 1)
    met = names[order][place] == code
    row, usd = order[place[met]], np.maximum(log.usd_cents[events[met]], 0) / 100
    inner = np.clip(risk[ends], 1e-12, 1 - 1e-12)
    payments = np.bincount(row, minlength=len(names)), np.bincount(row, usd, len(names))
    return np.column_stack([np.log(inner / (1 - inner)), *(np.log1p(one) for one in payments)])


def fit_relation(columns: Floats, guilty: Mask) -> FittedRelation:
    """Fit on a day whose classes are already known. A small penalty keeps the weights finite."""
    rows = np.column_stack([columns, np.ones(len(columns))])
    penalty = np.append(np.ones(columns.shape[1]), 0.0)

    def loss(weights: Floats) -> tuple[float, Floats]:
        logit = rows @ weights
        error = np.exp(-np.logaddexp(0, -logit)) - guilty
        value = np.logaddexp(0, logit).sum() - logit[guilty].sum() + penalty @ weights**2 / 2
        return float(value), rows.T @ error + penalty * weights

    return FittedRelation(tuple(minimize(loss, np.zeros(rows.shape[1]), jac=True).x.tolist()))
