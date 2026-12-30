"""What may be told of an operation, and the cases that people judge.

While a blind case has no decision, its score, why it was opened, its explanation and the risks that
come from it are not told. Every route that reads takes its answer from here, and `Case.hidden` is only
looked at in `_read` and in `ShownCase.of`. The store leaves those scores out of the risks of others.
"""

import asyncio
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Self

from fastapi.concurrency import run_in_threadpool

from graphsentinel.contracts.explanations import ColumnEffect, Explanation, Fidelity
from graphsentinel.contracts.timing import Strict
from graphsentinel.service.analysis import SEEN, Analyst, Answer, Past, existing, past
from graphsentinel.service.problems import Problem
from graphsentinel.store.operations import (
    MINUTE,
    Context,
    RawOperation,
    Signals,
    StoredAnalysis,
    StoredOperation,
    analyses,
    arrived_late,
    by_seq,
    instant,
    last_seq,
    microseconds,
    unseen,
)
from graphsentinel.store.reviews import (
    Case,
    Decision,
    ReusedKeyError,
    Review,
    Source,
    StaleVersionError,
    State,
    UnknownCaseError,
    Verdict,
    case_of,
    decide,
    decisions,
    find_case,
    queue,
)


class ShownOperation(RawOperation):
    seq: int  # order of arrival
    received_at: datetime
    usd_cents: int | None  # of what was paid, if somebody knows the rate of its currency

    @classmethod
    def of(cls, one: StoredOperation) -> Self:
        cents = one.usd_cents if one.usd_cents >= 0 else None
        return cls(**dict(one.raw), seq=one.seq, received_at=instant(one.received_at), usd_cents=cents)


class Effect(Strict):
    tx_id: str
    delta: float  # probability with everything, minus probability without that operation


class ShownExplanation(Strict):
    method: str
    model_version: str
    probability: float
    without_history: float
    candidates: int  # earlier operations that were removed one by one
    events: tuple[Effect, ...]
    columns: tuple[ColumnEffect, ...]
    counterfactual: tuple[str, ...] | None  # operations without which there would be no alert
    fidelity: Fidelity | None
    stability: float | None
    notes: tuple[str, ...]

    @classmethod
    def of(cls, connection: sqlite3.Connection, one: Explanation) -> Self:
        missing = one.counterfactual
        named = {effect.event for effect in one.events}.union(missing or ())
        names = {seq: operation.raw.tx_id for seq, operation in by_seq(connection, named).items()}
        return cls(
            method=one.method,
            model_version=one.model_version,
            probability=one.probability,
            without_history=one.without_history,
            candidates=one.candidates,
            events=tuple(Effect(tx_id=names[effect.event], delta=effect.delta) for effect in one.events),
            columns=one.columns,
            counterfactual=None if missing is None else tuple(names[event] for event in missing),
            fidelity=one.fidelity,
            stability=one.stability,
            notes=one.notes,
        )


class Result(Strict):
    """What a model said, and the risks that come from scores."""

    probability: float
    alert: bool  # it passed the threshold of the model
    interval: tuple[float, float]  # lowest and highest seed
    logits: tuple[float, ...]
    inputs: Mapping[str, float | None]
    warnings: tuple[str, ...]
    signals: Signals
    explanation: ShownExplanation | None  # None: nobody has asked for it here, or it cannot be made


class ShownAnalysis(Strict):
    analysis_id: int
    tx_id: str
    model_version: str
    cut: datetime  # it saw what had happened before this instant
    graph_seq: int  # among the operations that had arrived until this one
    analysed_at: datetime
    context: Context
    result: Result | None  # None: somebody has to judge the operation before anybody sees it


class ShownCase(Strict):
    analysis_id: int
    tx_id: str
    state: State
    version: int  # how many decisions it has
    verdict: Verdict | None
    queued_at: datetime
    policy_version: str
    blind: bool
    source: Source | None  # None, like the next one: it would tell what is hidden
    inclusion_probability: float | None

    @classmethod
    def of(cls, one: Case) -> Self:
        return cls(
            analysis_id=one.analysis_id,
            tx_id=one.tx_id,
            state=State.DECIDED if one.version else State.OPEN,
            version=one.version,
            verdict=one.verdict,
            queued_at=instant(one.queued_at),
            policy_version=one.policy_version,
            blind=one.blind,
            source=None if one.hidden else one.source,
            inclusion_probability=None if one.hidden else one.inclusion_probability,
        )


class ShownDecision(Strict):
    version: int
    reviewer: str
    verdict: Verdict
    reason: str
    score_visible: bool  # whether they could see the score when they decided
    decided_at: datetime

    @classmethod
    def of(cls, one: Review) -> Self:
        return cls(
            version=one.version,
            reviewer=one.reviewer,
            verdict=one.verdict,
            reason=one.reason,
            score_visible=one.score_visible,
            decided_at=instant(one.created_at),
        )


class Seen(Strict):
    """The latest operations of the two accounts that could be seen, from the newest."""

    cut: datetime
    graph_seq: int
    payer: tuple[ShownOperation, ...]
    payee: tuple[ShownOperation, ...]
    truncated: bool  # one of the two had more


class Later(Strict):
    """What was not known when the operation was scored."""

    payer: tuple[ShownOperation, ...]
    payee: tuple[ShownOperation, ...]
    # Some of them had happened before, but had not arrived. Another analysis could say something else.
    past_has_changed: bool
    analyses: tuple[ShownAnalysis, ...]


class Report(Strict):
    operation: ShownOperation
    analyses: tuple[ShownAnalysis, ...]  # only the last one has its explanation


class Sheet(Strict):
    """A case for whoever judges it. It keeps apart what was known when the operation was scored."""

    case: ShownCase
    operation: ShownOperation
    analysis: ShownAnalysis
    seen: Seen
    later: Later
    decisions: tuple[ShownDecision, ...]


class Page(Strict):
    cases: tuple[ShownCase, ...]
    next: int | None  # what `after` has to be for the next page


def answered(one: Answer) -> ShownAnalysis:
    """Tell an analysis to whoever sent the operation, always with its score: they do not judge it."""
    return _analysis(one.operation, one.analysis, _result(one.analysis))


async def report(analyst: Analyst, tx_id: str) -> Report:
    """Tell an operation and every analysis of it."""

    def look() -> tuple[StoredOperation, list[StoredAnalysis], Case | None]:
        with analyst.store.reading() as connection:
            operation = existing(connection, tx_id)
            return operation, analyses(connection, operation.seq), case_of(connection, operation.seq)

    operation, found, case = await run_in_threadpool(look)
    shown = [_read(operation, one, case) for one in found]
    if found:
        shown[-1] = await _explained(analyst, operation, found[-1], shown[-1])
    return Report(operation=ShownOperation.of(operation), analyses=tuple(shown))


def context(analyst: Analyst, tx_id: str, cut: datetime | None, graph_seq: int | None) -> Seen:
    """Read again what could be seen from an operation: on its arrival, unless they ask for another moment."""
    with analyst.store.reading() as connection:
        operation = existing(connection, tx_id)
        found = analyses(connection, operation.seq)
        first = found[0].cut if found else operation.minute
        minute, rest = (first, 0) if cut is None else divmod(microseconds(cut), MINUTE)
        if rest:
            raise Problem(422, "A cut is a whole minute: inside it nobody knows what came first.")
        until = operation.seq if graph_seq is None else graph_seq
        if not operation.seq <= until <= last_seq(connection):
            raise Problem(422, "That order of arrival is earlier than the operation, or has not come yet.")
        return _seen(minute, until, past(connection, operation, minute, until))


async def sheet(analyst: Analyst, analysis_id: int) -> Sheet:
    """Tell a case, the operation, and what was known of it then and later."""
    found, operation, scored = await run_in_threadpool(_look, analyst, analysis_id)
    explained = await _explained(analyst, operation, scored, found.analysis)
    return found.model_copy(update={"analysis": explained})


def _look(analyst: Analyst, analysis_id: int) -> tuple[Sheet, StoredOperation, StoredAnalysis]:
    """Return everything but the explanation, and what it has to be asked with."""
    with analyst.store.reading() as connection:
        case = find_case(connection, analysis_id)
        if case is None:
            raise _no_case()
        operation = by_seq(connection, [case.tx_seq])[case.tx_seq]
        others = analyses(connection, case.tx_seq)
        scored = next(one for one in others if one.analysis_id == analysis_id)
        others.remove(scored)
        limits = {"cut": scored.cut, "graph_seq": scored.graph_seq}
        seen = past(connection, operation, **limits)
        accounts = operation.payer_id, operation.payee_id
        payer, payee = (
            unseen(connection, one, **limits, without=operation.seq, limit=SEEN) for one in accounts
        )
        changed = arrived_late(connection, accounts, **limits)
        taken = decisions(connection, analysis_id)
    found = Sheet(
        case=ShownCase.of(case),
        operation=ShownOperation.of(operation),
        analysis=_read(operation, scored, case),
        seen=_seen(scored.cut, scored.graph_seq, seen),
        later=Later(
            payer=_operations(payer),
            payee=_operations(payee),
            past_has_changed=changed,
            analyses=tuple(_read(operation, one, case) for one in others),
        ),
        decisions=tuple(ShownDecision.of(one) for one in taken),
    )
    return found, operation, scored


def page(analyst: Analyst, state: State | None, after: int, limit: int) -> Page:
    with analyst.store.reading() as connection:
        found = queue(connection, state=state, after=after, limit=limit + 1)
    shown = tuple(ShownCase.of(one) for one in found[:limit])
    return Page(cases=shown, next=shown[-1].analysis_id if len(found) > limit else None)


def judge(
    analyst: Analyst, analysis_id: int, reviewer: str, key: str, decision: Decision
) -> tuple[ShownDecision, bool]:
    """Record a decision and tell whether it is new: the same request can arrive twice."""
    try:
        with analyst.store.writing() as connection:
            review, new = decide(connection, analysis_id, reviewer, key, decision, analyst.now())
    except UnknownCaseError as error:
        raise _no_case() from error
    except StaleVersionError as error:
        detail = "Somebody has decided this case since you read it. Read it again before you decide."
        raise Problem(409, detail, current_version=error.current) from error
    except ReusedKeyError as error:
        raise Problem(422, "You have already used that Idempotency-Key for another decision.") from error
    return ShownDecision.of(review), new


def _no_case() -> Problem:
    return Problem(404, "There is no such case.")


def _read(operation: StoredOperation, one: StoredAnalysis, case: Case | None) -> ShownAnalysis:
    """Tell an analysis to whoever reads, without what nobody may see yet."""
    hidden = case is not None and case.hidden
    return _analysis(operation, one, None if hidden else _result(one))


async def _explained(
    analyst: Analyst, operation: StoredOperation, one: StoredAnalysis, shown: ShownAnalysis
) -> ShownAnalysis:
    """Add its explanation to what is shown of an analysis. If its score is hidden, there is none to explain.

    It can take seconds, and many people can be waiting. None of them holds a thread meanwhile.
    """
    if shown.result is None:
        return shown
    found = await asyncio.wrap_future(await run_in_threadpool(analyst.explain, operation, one))
    if found is None:
        return shown

    def name() -> ShownExplanation:
        with analyst.store.reading() as connection:
            return ShownExplanation.of(connection, found)

    result = shown.result.model_copy(update={"explanation": await run_in_threadpool(name)})
    return shown.model_copy(update={"result": result})


def _analysis(operation: StoredOperation, one: StoredAnalysis, result: Result | None) -> ShownAnalysis:
    return ShownAnalysis(
        analysis_id=one.analysis_id,
        tx_id=operation.raw.tx_id,
        model_version=one.model_version,
        cut=instant(one.cut * MINUTE),
        graph_seq=one.graph_seq,
        analysed_at=instant(one.created_at),
        context=one.detail.context,
        result=result,
    )


def _result(one: StoredAnalysis) -> Result:
    return Result(
        probability=one.score,
        alert=one.detail.alert,
        interval=one.detail.interval,
        logits=one.detail.logits,
        inputs=one.detail.inputs,
        warnings=one.detail.warnings,
        signals=one.detail.signals,
        explanation=None,
    )


def _seen(cut: int, graph_seq: int, found: Past) -> Seen:
    return Seen(
        cut=instant(cut * MINUTE),
        graph_seq=graph_seq,
        payer=_operations(found.payer),
        payee=_operations(found.payee),
        truncated=found.truncated,
    )


def _operations(some: Sequence[StoredOperation]) -> tuple[ShownOperation, ...]:
    return tuple(ShownOperation.of(one) for one in some)
