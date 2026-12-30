"""Scores the operations that arrive, explains the answers and works out the risk around them."""

import sqlite3
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, fields, replace
from datetime import datetime
from typing import Annotated, Final

import numpy as np
from fastapi import Depends, Request

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import Vocabulary
from graphsentinel.contracts.explanations import Explanation
from graphsentinel.contracts.history import Activity, Direction, PastEvent
from graphsentinel.contracts.releases import Scorer
from graphsentinel.contracts.signals import AccountRisk, RiskSettings, ScoredEvents
from graphsentinel.contracts.timing import Moment
from graphsentinel.explain.occlusion import CANDIDATES_PER_ACCOUNT, explain
from graphsentinel.graph.columns import DAY, WEEK
from graphsentinel.service.logs import LOGGER, failure
from graphsentinel.service.problems import Problem
from graphsentinel.service.turns import Turns
from graphsentinel.signals.risk import account_risk, relation_risk, risky_groups
from graphsentinel.store.history import SqliteHistory
from graphsentinel.store.operations import (
    MINUTE,
    Context,
    Detail,
    Group,
    Partner,
    RawOperation,
    Relation,
    Risk,
    Scored,
    Signals,
    StoredAnalysis,
    StoredOperation,
    analyses,
    by_seq,
    explanation,
    find,
    find_account,
    insert,
    instant,
    last_seq,
    microseconds,
    partners,
    register,
    save_analysis,
    save_explanation,
    scored,
)
from graphsentinel.store.reviews import case_of, draw, open_case, register_key
from graphsentinel.store.schema import Store, StoreError, out_of_reach

AHEAD: Final = 5 * MINUTE  # how far in front of ours the clock of a sender may be
SEEN: Final = CANDIDATES_PER_ACCOUNT  # a person sees the operations that an explanation tries
PARTNERS: Final = 10
GROUP_ACCOUNTS: Final = 100  # nobody else can write while a group is being followed
GROUP_LATEST: Final = 20
NAMELESS: Final = Vocabulary(currencies=(), payment_formats=())  # for whoever does not look at the codes


@dataclass(frozen=True, slots=True)
class Answer:
    operation: StoredOperation
    analysis: StoredAnalysis
    new: bool  # this request has analysed the operation
    opened: bool  # and has opened a case


@dataclass(frozen=True, slots=True)
class Past:
    """The latest operations of the two accounts that could be seen, from the newest."""

    payer: Sequence[StoredOperation]
    payee: Sequence[StoredOperation]
    truncated: bool  # one of the two had more


@dataclass(frozen=True, slots=True)
class AccountState:
    cut: int
    activity: Mapping[tuple[Direction, int], Activity]  # by direction and minutes
    risk: Risk
    partners: Sequence[Partner]


def microseconds_now() -> int:
    return time.time_ns() // 1000


class Analyst:
    """Joins the store and the released models. It does not know which detectors they have inside."""

    def __init__(
        self,
        store: Store,
        arrival: Scorer,
        close: Scorer | None,
        audit_key: bytes,
        clock: Callable[[], int] = microseconds_now,
    ) -> None:
        self.store, self.now, self._audit_key = store, clock, audit_key
        # Each explanation holds a connection for long. One at a time, the others are for whoever reads.
        self._explanations = Turns("explanations")
        self._models = {Moment.ARRIVAL: arrival} | ({} if close is None else {Moment.CLOSE: close})
        for moment, model in self._models.items():
            told = model.manifest
            if told.timing.moment is not moment:
                raise StoreError(f"{told.model_version} does not score at {moment}")
            store.check_rates(told.vocabulary.currencies)
            with store.writing() as connection:
                register(connection, told, clock())
                register_key(connection, told.policy.audit_key_id, audit_key, clock())

    def close(self) -> None:
        """Finish the explanation that has started, forget the others and close the store."""
        self._explanations.close()
        self.store.close()

    def receive(self, raw: RawOperation) -> Answer:
        """Keep an operation and score it with what it can see, or return what was said of it before."""
        now = self.now()
        if microseconds(raw.event_time) > now + AHEAD:
            raise Problem(422, "The operation is dated more than five minutes in the future.")
        with self.store.writing() as connection:
            kept = find(connection, raw.tx_id)
            if kept is None:
                kept = insert(connection, raw, self.store.usd_cents(raw.amount_paid, raw.currency_paid), now)
            elif kept.raw != raw:
                raise Problem(409, "Another operation has that identifier.")
            elif before := analyses(connection, kept.seq):
                return Answer(kept, before[0], new=False, opened=False)
            answer = self._analyse(connection, kept, Moment.ARRIVAL, kept.seq)
        return self._given(kept, [answer])

    def again(self, tx_id: str, moment: Moment) -> Answer:
        """Analyse an operation with everything that has arrived, unless that has nothing new to say.

        One that nobody has analysed, because it was imported or because the model failed, is analysed
        first as when it arrived: its accounts have the risk of the first analysis, whoever asks for it.
        """
        with self.store.writing() as connection:
            operation = existing(connection, tx_id)
            if moment not in self._models:
                raise Problem(409, "There is no model that scores at close.", operation=operation.seq)
            ready = _cut(self._models[moment], operation) * MINUTE
            if self.now() < ready:
                detail = f"That analysis has to wait until {instant(ready).isoformat()}."
                raise Problem(409, detail, operation=operation.seq)
            made = list[Answer | None]()
            if not analyses(connection, operation.seq):
                made.append(self._analyse(connection, operation, Moment.ARRIVAL, operation.seq))
            if None not in made:
                made.append(self._analyse(connection, operation, moment, last_seq(connection)))
        return self._given(operation, made)

    def _analyse(
        self, connection: sqlite3.Connection, operation: StoredOperation, moment: Moment, graph_seq: int
    ) -> Answer | None:
        """Score an operation, keep the analysis and open a case if it is due. None: the model has failed."""
        model = self._models[moment]
        version, policy, cut = model.manifest.model_version, model.manifest.policy, _cut(model, operation)
        before = analyses(connection, operation.seq)
        alike = [one for one in before if (one.model_version, one.cut) == (version, cut)]
        if alike and alike[-1].graph_seq == graph_seq:
            return Answer(operation, alike[-1], new=False, opened=False)
        try:
            score, detail = _assess(connection, model, operation, cut, graph_seq)
        except Exception as error:
            if out_of_reach(error) or not connection.in_transaction:
                raise  # it is not the model: SQLite may have undone everything, and nothing would be kept
            LOGGER.error("a model has failed", extra={"fields": {"model": version, **failure(error)}})
            return None
        if alike and (alike[-1].score, alike[-1].detail) == (score, detail):
            return Answer(operation, alike[-1], new=False, opened=False)
        analysis = save_analysis(
            connection, operation.seq, version, score, detail, self.now(), cut=cut, graph_seq=graph_seq
        )
        due = draw(policy, self._audit_key, operation.raw.tx_id, score, first=not before)
        if due is None or case_of(connection, operation.seq):
            return Answer(operation, analysis, new=True, opened=False)
        open_case(connection, analysis, due, policy.version, self.now())
        return Answer(operation, analysis, new=True, opened=True)

    def _given(self, operation: StoredOperation, made: Sequence[Answer | None]) -> Answer:
        """Give the last analysis, out of the transaction that keeps them. None: its model has failed."""
        done = [one for one in made if one is not None]
        for one in done:
            if one.opened:  # somebody will read it, and it takes too long to wait for it here
                self._later(one.operation, one.analysis, somebody_waits=False)
        if len(done) < len(made):
            detail = "The model has failed. The operation is kept: send this again."
            raise Problem(503, detail, {"Retry-After": "5"}, operation=operation.seq)
        return replace(done[-1], new=any(one.new for one in done), opened=any(one.opened for one in done))

    def explain(self, operation: StoredOperation, analysis: StoredAnalysis) -> Future[Explanation | None]:
        """Promise the explanation of an analysis, which is worked out if nobody had asked for it.

        It looks at what the analysis saw, so it is the same whenever it is made. There is none when the
        model of the analysis is not loaded any more, or when it fails.
        """
        kept = self._explained(analysis)
        if kept is None:
            return self._later(operation, analysis, somebody_waits=True)
        done = Future[Explanation | None]()
        done.set_result(kept)
        return done

    def _explained(self, analysis: StoredAnalysis) -> Explanation | None:
        with self.store.reading() as connection:
            return explanation(connection, analysis.analysis_id)

    def _later(
        self, operation: StoredOperation, analysis: StoredAnalysis, *, somebody_waits: bool
    ) -> Future[Explanation | None]:
        return self._explanations.ask(
            lambda: self._work_out(operation, analysis), somebody_waits=somebody_waits
        )

    def _work_out(self, operation: StoredOperation, analysis: StoredAnalysis) -> Explanation | None:
        versions = {model.manifest.model_version: model for model in self._models.values()}
        if analysis.model_version not in versions:
            return None
        model = versions[analysis.model_version]
        vocabulary = model.manifest.vocabulary
        try:
            if kept := self._explained(analysis):
                return kept  # somebody else has asked for it meanwhile
            with self.store.reading() as connection:
                view = _view(connection, vocabulary, operation, analysis.cut, analysis.graph_seq)
                found = explain(model, operation.coded(vocabulary), view)
            with self.store.writing() as connection:
                save_explanation(connection, analysis.analysis_id, found, self.now())
        except Exception as error:
            told = {"model": analysis.model_version, **failure(error)}
            LOGGER.error("an explanation has failed", extra={"fields": told})
            return None  # nobody decides with one that is not kept: it could not be read again
        return found

    def account(self, bank: int, number: str, as_of: datetime | None) -> AccountState:
        """Tell what an account had done and its risk at an instant, with everything that has arrived."""
        cut = (self.now() if as_of is None else microseconds(as_of)) // MINUTE + 1
        settings = self._models[Moment.ARRIVAL].manifest.signals
        with self.store.reading() as connection:
            account = find_account(connection, bank, number)
            if account is None:
                raise Problem(404, "There is no such account.")
            now = last_seq(connection)
            view = SqliteHistory(connection, NAMELESS, cut, now)
            found = scored(connection, account, cut=cut, graph_seq=now, limit=settings.last_events)
            return AccountState(
                cut=cut,
                activity={
                    (way, size): view.activity(account, way, size)
                    for way in Direction
                    for size in (DAY, WEEK)
                },
                risk=_risk(account_risk(found.events, account, cut, settings), found),
                partners=partners(
                    connection, account, since=cut - WEEK, cut=cut, graph_seq=now, limit=PARTNERS
                ),
            )


def existing(connection: sqlite3.Connection, tx_id: str) -> StoredOperation:
    operation = find(connection, tx_id)
    if operation is None:
        raise Problem(404, "There is no such operation.")
    return operation


def past(connection: sqlite3.Connection, operation: StoredOperation, cut: int, graph_seq: int) -> Past:
    """Read again what could be seen of the two accounts with that cut and until that arrival."""
    view = _view(connection, NAMELESS, operation, cut, graph_seq)
    payer, payee = (view.recent(one, SEEN + 1) for one in (operation.payer_id, operation.payee_id))
    found = by_seq(connection, {one.event for one in (*payer, *payee)})

    def latest(some: Sequence[PastEvent]) -> list[StoredOperation]:
        return [found[one.event] for one in some[:SEEN]]

    return Past(latest(payer), latest(payee), truncated=max(len(payer), len(payee)) > SEEN)


def _cut(model: Scorer, operation: StoredOperation) -> int:
    return int(model.manifest.timing.cuts(np.array([operation.minute], dtype=np.int64))[0])


def _view(
    connection: sqlite3.Connection,
    vocabulary: Vocabulary,
    operation: StoredOperation,
    cut: int,
    graph_seq: int,
) -> SqliteHistory:
    """Return the past of an operation. At close, it would be part of it."""
    return SqliteHistory(connection, vocabulary, cut, graph_seq, frozenset({operation.seq}))


def _assess(
    connection: sqlite3.Connection, model: Scorer, operation: StoredOperation, cut: int, graph_seq: int
) -> tuple[float, Detail]:
    """Ask the model and work out the risks. It only reads."""
    vocabulary, policy = model.manifest.vocabulary, model.manifest.policy
    view = _view(connection, vocabulary, operation, cut, graph_seq)
    answer = model.assess(operation.coded(vocabulary), view)
    if not 0 <= answer.probability <= 1:
        raise ValueError("a model has to answer with a probability")
    seen = past(connection, operation, cut, graph_seq)
    events = {one.seq for one in (*seen.payer, *seen.payee)}
    detail = Detail(
        alert=answer.probability >= policy.threshold,
        interval=answer.interval,
        logits=answer.logits,
        inputs=answer.inputs,
        warnings=answer.warnings,
        context=Context(events=len(events), truncated=seen.truncated),
        signals=_signals(view, operation, answer.probability, model.manifest.signals),
    )
    return answer.probability, detail


def _signals(
    view: SqliteHistory, operation: StoredOperation, probability: float, settings: RiskSettings
) -> Signals:
    ends = operation.payer_id, operation.payee_id
    found = {one: _around(view, operation, one, settings) for one in ends}
    risks = {one: account_risk(some.events, one, view.cut, settings) for one, some in found.items()}
    payer, payee = (risks[one] for one in ends)
    both = relation_risk(payer, payee, view.pair_events(*ends, settings.group_minutes))
    return Signals(
        payer=_risk(payer, found[payer.account]),
        payee=_risk(payee, found[payee.account]),
        relation=Relation(risk=both.risk, earlier_events=both.earlier_events),
        group=_group(view, operation, probability, settings)
        if probability >= settings.group_threshold
        else None,
    )


def _around(
    view: SqliteHistory,
    operation: StoredOperation,
    account: int,
    settings: RiskSettings,
    *,
    since: int = 0,
    at_least: float = 0,
) -> Scored:
    """Return the scored operations of an account that this one can see."""
    return scored(
        view.connection,
        account,
        cut=view.cut,
        graph_seq=view.graph_seq,
        limit=settings.last_events,
        since=since,
        at_least=at_least,
        without=operation.seq,
    )


def _risk(risk: AccountRisk, found: Scored) -> Risk:
    return Risk(risk=risk.risk, interval=risk.interval, events=risk.events, withheld=found.withheld)


def _group(
    view: SqliteHistory, operation: StoredOperation, probability: float, settings: RiskSettings
) -> Group:
    """Go from each risky operation to the others of its accounts, starting from this one."""
    found = [_alone(operation, probability)]
    reached, waiting, truncated = set[int](), deque([operation.payer_id, operation.payee_id]), False
    while waiting and len(reached) < GROUP_ACCOUNTS:
        account = waiting.popleft()
        if account in reached:
            continue
        reached.add(account)
        since = view.cut - settings.group_minutes
        risky = _around(view, operation, account, settings, since=since, at_least=settings.group_threshold)
        truncated |= len(risky.events.event) == settings.last_events
        found.append(risky.events)
        waiting.extend(sorted({*risky.events.payer.tolist(), *risky.events.payee.tolist()} - reached))
    groups = risky_groups(_together(found), settings.group_threshold)
    group = next(one for one in groups if operation.seq in one.events)
    latest = by_seq(view.connection, group.events[-GROUP_LATEST:])
    return Group(
        operations=len(group.events),
        latest=tuple(latest[seq].raw.tx_id for seq in group.events[-GROUP_LATEST:]),
        accounts=len(group.accounts),
        expected_illicit=group.expected_illicit,
        density=group.density,
        first_time=instant(group.first_minute * MINUTE),
        last_time=instant(group.last_minute * MINUTE),
        usd_cents=group.usd_cents,
        truncated=truncated or not reached.issuperset(waiting),
    )


def _alone(operation: StoredOperation, probability: float) -> ScoredEvents:
    def one(value: int) -> Ints:
        return np.array([value], dtype=np.int64)

    return ScoredEvents(
        event=one(operation.seq),
        minute=one(operation.minute),
        payer=one(operation.payer_id),
        payee=one(operation.payee_id),
        usd_cents=one(operation.usd_cents),
        probability=np.array([probability]),
    )


def _together(parts: Sequence[ScoredEvents]) -> ScoredEvents:
    """Join them in canonical order. An operation may come once from each of its accounts."""
    columns = [np.concatenate([getattr(part, one.name) for part in parts]) for one in fields(ScoredEvents)]
    event, minute = columns[:2]
    order = np.lexsort((event, minute))
    chosen = order[np.diff(event[order], prepend=-1) != 0]
    return ScoredEvents(*(column[chosen] for column in columns))


def _running(request: Request) -> Analyst:
    analyst: Analyst = request.app.state.analyst
    return analyst


Running = Annotated[Analyst, Depends(_running)]
