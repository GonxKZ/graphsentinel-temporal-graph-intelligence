"""What happens to an operation from the moment it arrives, and what is said of it and of its accounts."""

import logging
import sqlite3
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.explanations import Explanation
from graphsentinel.contracts.history import Activity, Direction
from graphsentinel.contracts.signals import RiskSettings, ScoredEvents
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.service import analysis
from graphsentinel.service.analysis import Analyst, Answer
from graphsentinel.service.logs import JsonLines
from graphsentinel.service.problems import Problem
from graphsentinel.signals.risk import account_risk, relation_risk
from graphsentinel.store.history import SqliteHistory
from graphsentinel.store.operations import (
    MINUTE,
    Context,
    analyses,
    explanation,
    find,
    insert,
    instant,
    last_seq,
)
from graphsentinel.store.reviews import Decision, Source, Verdict, case_of, decide
from graphsentinel.store.schema import READERS, Store, StoreError
from tests.unit.service.serving import KEY, Clock, Toy, sent, toy
from tests.unit.store.samples import NOW, VOCABULARY, policy

START = NOW // MINUTE  # the minute from which the operations of these tests are counted
SETTINGS = RiskSettings(group_threshold=0.3)
DAY = 1440
type Start = Callable[..., Analyst]


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def model() -> Toy:
    return toy()


@pytest.fixture
def start(store: Store, clock: Clock) -> Iterator[Start]:
    """Make analysts, and close them before their store: they may still have a case to explain."""
    started = list[Analyst]()

    def make(arrival: Toy, close: Toy | None = None, store: Store = store) -> Analyst:
        started.append(Analyst(store, arrival, close, KEY, clock))
        return started[-1]

    yield make
    for one in started:
        one.close()


@pytest.fixture
def analyst(start: Start, model: Toy) -> Analyst:
    return start(model)


def at_close(delay: int = 360, version: str = "toy-close") -> Toy:
    return toy(model_version=version, timing=Timing(moment=Moment.CLOSE, delay=delay))


def refused(action: Callable[[], object]) -> tuple[int, str]:
    """Return the status and the detail of the error that has to come."""
    with pytest.raises(Problem) as caught:
        action()
    return caught.value.status_code, caught.value.detail


def told(answer: Answer) -> object:
    """Everything that an analysis says, without its number and its date."""
    return replace(answer.analysis, analysis_id=0, created_at=0)


def test_an_operation_is_kept_and_scored_with_what_happened_before(analyst: Analyst, clock: Clock) -> None:
    first = analyst.receive(sent(0.2))
    second = analyst.receive(sent(0.3, "t-2", payer=2, payee=3, minute=5))
    assert (first.new, first.opened, first.analysis.score) == (True, False, 0.2)
    assert first.analysis.detail.context == Context(events=0, truncated=False)
    assert second.operation.raw == sent(0.3, "t-2", payer=2, payee=3, minute=5)
    assert (second.operation.seq, second.operation.received_at, second.operation.usd_cents) == (
        2,
        clock.now,
        30,
    )
    assert (second.analysis.cut, second.analysis.graph_seq) == (START + 5, 2)
    assert second.analysis.score == pytest.approx(0.31)
    assert second.analysis.detail.context == Context(events=1, truncated=False)
    assert second.analysis.detail.inputs["payer_received_minutes_since_last"] == 5


def test_what_happened_in_the_same_minute_or_later_is_not_seen(analyst: Analyst) -> None:
    for number, minute in enumerate((0, 5, 6), start=1):
        analyst.receive(sent(0.1, f"t-{number}", minute=minute))
    assert analyst.receive(sent(0.1, "t-4", minute=5)).analysis.detail.context.events == 1


def test_sending_it_again_returns_the_first_analysis(start: Start, model: Toy) -> None:
    analyst = start(model, at_close(delay=0))
    first = analyst.receive(sent(0.2, minute=5))
    analyst.receive(sent(0.2, "earlier", minute=0))
    assert analyst.again("t-1", Moment.CLOSE).new
    model.fails = True  # it is not even asked
    again = analyst.receive(sent(0.2, minute=5))
    assert (again.operation, again.analysis) == (first.operation, first.analysis)
    assert not again.new
    assert not again.opened


def test_an_identifier_belongs_to_one_operation(analyst: Analyst, store: Store) -> None:
    analyst.receive(sent(0.2))
    status, _ = refused(lambda: analyst.receive(sent(0.2, payee=3)))
    assert status == 409
    with store.reading() as connection:
        assert last_seq(connection) == 1
        assert connection.execute("SELECT count(*) FROM account").fetchone()[0] == 2


def test_the_clock_of_a_sender_may_be_five_minutes_ahead(
    analyst: Analyst, store: Store, clock: Clock
) -> None:
    operation, limit = sent(0.2), clock.now + 5 * MINUTE
    late = operation.model_copy(update={"event_time": instant(limit + 1)})
    assert refused(lambda: analyst.receive(late))[0] == 422
    with store.reading() as connection:
        assert find(connection, "t-1") is None
    assert analyst.receive(operation.model_copy(update={"event_time": instant(limit)})).new


def test_a_currency_without_a_rate_is_kept(analyst: Analyst) -> None:
    for number, name in enumerate(("Token", "nobody knows it"), start=1):
        strange = sent(0.9, f"t-{number}").model_copy(update={"currency_paid": name})
        answer = analyst.receive(strange)
        assert (answer.operation.usd_cents, answer.operation.raw) == (-1, strange)
        assert answer.analysis.detail.inputs["usd"] is None


@pytest.fixture
def healthy(start: Start, tmp_path: Path) -> Analyst:
    """Another service, where nothing has ever failed."""
    return start(toy(), store=Store.open(tmp_path / "healthy.sqlite3", VOCABULARY.currencies))


@pytest.mark.parametrize("asked", [None, *Moment])
def test_an_operation_waits_for_a_model_that_fails(
    asked: Moment | None,
    start: Start,
    healthy: Analyst,
    model: Toy,
    store: Store,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Before it is sent again, others arrive and somebody may ask for another analysis of it."""
    analyst = start(model, at_close(delay=30))
    before = [sent(0.4, "t-1"), sent(0.4, "t-2", payer=2, payee=3, minute=1)]
    failing = sent(0.6, "t-3", payer=3, payee=4, minute=9)
    after = [sent(0.4, "t-4", payer=4, payee=5, minute=8), sent(0.4, "t-5", payer=1, payee=4, minute=10)]
    last = sent(0.1, "t-6", payer=3, payee=6, minute=12)
    for one in before:
        analyst.receive(one)
        healthy.receive(one)

    model.fails = True
    attempts = [partial(analyst.receive, failing)] * 2
    if asked:  # the model at close works, and even so its analysis cannot be the first one
        attempts.append(partial(analyst.again, "t-3", asked))
    for attempt in attempts:
        status, detail = refused(attempt)
        assert (status, "kept" in detail) == (503, True)
    model.fails = False
    for one in after:
        analyst.receive(one)
    with store.reading() as connection:
        kept = find(connection, "t-3")
        assert kept is not None
        assert analyses(connection, kept.seq) == []

    opened = [analyst.again("t-3", asked).opened] if asked else []
    answer = analyst.receive(failing)
    assert [*opened, answer.opened] == ([True, False] if asked else [True])
    assert answer.new is (asked is None)
    expected, *_ = [healthy.receive(one) for one in (failing, *after)]
    assert told(answer) == told(expected)
    # What it saw later would also change the risk that the next ones see.
    assert told(analyst.receive(last)) == told(healthy.receive(last))

    lines = [JsonLines().format(record) for record in caplog.records]
    assert len(lines) == len(attempts)
    assert all('"error": "MemoryError"' in line and "serving.py" in line for line in lines)
    assert "no room" not in "".join(lines)  # what the model says can repeat what somebody sent


@pytest.mark.parametrize("what", ["the disk", "the memory of SQLite"])
def test_nobody_says_that_an_operation_is_kept_if_sqlite_may_have_undone_it(
    what: str, analyst: Analyst, model: Toy, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk = sqlite3.OperationalError("disk I/O error")
    disk.sqlite_errorcode = sqlite3.SQLITE_IOERR_READ
    error = disk if what == "the disk" else MemoryError()

    def fail(_: object, view: SqliteHistory) -> None:
        if error is not disk:
            view.connection.rollback()  # it does the same by itself
        raise error

    monkeypatch.setattr(model, "assess", fail)
    with pytest.raises(type(error)):
        analyst.receive(sent(0.2))
    with store.reading() as connection:
        assert find(connection, "t-1") is None


@pytest.mark.parametrize("nonsense", [float("nan"), 1.5, -0.1])
def test_a_model_that_answers_nonsense_has_failed(nonsense: float, analyst: Analyst, model: Toy) -> None:
    model.capricious = {20: nonsense}
    assert refused(lambda: analyst.receive(sent(0.2)))[0] == 503


def test_the_risk_around_it_comes_from_the_operations_that_it_could_see(analyst: Analyst) -> None:
    earlier = [
        analyst.receive(sent(0.1, "t-1", payer=1, payee=2, minute=0)),
        analyst.receive(sent(0.2, "t-2", payer=2, payee=1, minute=3)),
        analyst.receive(sent(0.4, "t-3", payer=3, payee=1, minute=4)),
    ]
    analyst.receive(sent(0.2, "t-4", payer=1, payee=2, minute=9))  # later than the next one
    answer = analyst.receive(sent(0.25, "t-5", payer=1, payee=2, minute=7))

    def whole(name: str) -> Ints:
        return np.array([getattr(one.operation, name) for one in earlier], dtype=np.int64)

    seen = ScoredEvents(
        event=whole("seq"),
        minute=whole("minute"),
        payer=whole("payer_id"),
        payee=whole("payee_id"),
        usd_cents=whole("usd_cents"),
        probability=np.array([one.analysis.score for one in earlier]),
    )
    now = answer.operation.minute
    payer = account_risk(seen, answer.operation.payer_id, now, SETTINGS)
    payee = account_risk(seen, answer.operation.payee_id, now, SETTINGS)
    assert (payer.events, payee.events) == (3, 2)

    signals = answer.analysis.detail.signals
    for one, risk in ((signals.payer, payer), (signals.payee, payee)):
        assert (one.risk, one.interval, one.events) == (risk.risk, risk.interval, risk.events)
    both = relation_risk(payer, payee, 1)
    assert (signals.relation.risk, signals.relation.earlier_events) == (both.risk, 1)  # from 1 to 2, only t-1
    assert signals.group is None  # it is not risky enough: 0.28


def test_an_account_that_pays_itself_is_both_ends(analyst: Analyst) -> None:
    for number in (1, 2):
        answer = analyst.receive(sent(0.2, f"t-{number}", payer=1, payee=1, minute=number))
    signals = answer.analysis.detail.signals
    assert signals.payer == signals.payee
    assert signals.payer.events == 1


def test_its_group_joins_the_risky_operations_that_share_accounts(analyst: Analyst) -> None:
    analyst.receive(sent(0.9, "old", payer=3, payee=7, minute=-8 * DAY))
    analyst.receive(sent(0.4, "t-1", payer=1, payee=2, minute=0))
    analyst.receive(sent(0.4, "t-2", payer=2, payee=3, minute=1))
    analyst.receive(sent(0.4, "elsewhere", payer=5, payee=6, minute=2))
    analyst.receive(sent(0.1, "harmless", payer=3, payee=4, minute=3))
    answer = analyst.receive(sent(0.6, "t-3", payer=3, payee=7, minute=4))
    scores = (0.4, 0.42, 0.63)  # with the earlier operations that each one could see
    group = answer.analysis.detail.signals.group
    assert group is not None
    assert group.latest == ("t-1", "t-2", "t-3")
    assert (group.operations, group.accounts, group.usd_cents) == (3, 4, 140)
    assert (group.first_time, group.last_time) == (instant(START * MINUTE), instant((START + 4) * MINUTE))
    assert group.expected_illicit == pytest.approx(sum(scores))
    assert group.density == pytest.approx(sum(scores) / 3)
    assert not group.truncated


def test_a_group_that_nobody_follows_to_its_end_says_so(
    analyst: Analyst, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number in range(1, 5):
        analyst.receive(sent(0.4, f"t-{number}", payer=number, payee=number + 1, minute=number))
    monkeypatch.setattr(analysis, "GROUP_ACCOUNTS", 3)
    group = analyst.receive(sent(0.6, "last", payer=5, payee=6, minute=9)).analysis.detail.signals.group
    assert group is not None
    assert group.truncated
    assert group.latest == ("t-3", "t-4", "last")


@pytest.mark.parametrize(
    ("score", "chances", "expected"),
    [
        (0.5, {}, (Source.SCORE, False)),
        (0.5, {"blind": 1}, (Source.SCORE, True)),
        (0.4, {"blind": 1}, None),
        (0.4, {"audit": 1}, (Source.AUDIT, True)),
    ],
)
def test_a_case_is_opened_for_an_alert_and_for_an_audit(
    score: float,
    chances: dict[str, float],
    expected: tuple[Source, bool] | None,
    store: Store,
    start: Start,
) -> None:
    analyst = start(toy(policy=policy(**chances)))
    answer = analyst.receive(sent(score))
    assert answer.analysis.detail.alert is (score >= 0.5)
    assert answer.opened is (expected is not None)
    with store.reading() as connection:
        case = case_of(connection, answer.operation.seq)
    assert (case and (case.source, case.blind)) == expected
    if case:
        assert (case.analysis_id, case.policy_version) == (answer.analysis.analysis_id, "toy-policy")


def test_a_score_that_somebody_has_to_guess_is_left_out_of_the_risks(
    store: Store, start: Start, clock: Clock
) -> None:
    analyst = start(toy(policy=policy(blind=1)))
    hidden = analyst.receive(sent(0.9)).analysis.analysis_id
    before = analyst.receive(sent(0.2, "t-2", minute=2)).analysis.detail.signals.payer
    with store.writing() as connection:
        verdict = Decision(expected_version=0, verdict=Verdict.LICIT, reason="It is a salary")
        decide(connection, hidden, "somebody", "k", verdict, clock.now)
    after = analyst.receive(sent(0.2, "t-3", minute=3)).analysis.detail.signals.payer
    assert (before.events, before.withheld) == (0, 1)
    assert (after.events, after.withheld) == (2, 0)
    assert after.risk > before.risk


def test_what_arrived_later_can_change_an_analysis(analyst: Analyst, clock: Clock) -> None:
    first = analyst.receive(sent(0.3, minute=9))
    same = analyst.again("t-1", Moment.ARRIVAL)
    assert (same.analysis, same.new) == (first.analysis, False)
    analyst.receive(sent(0.3, "others", payer=5, payee=6))
    assert not analyst.again("t-1", Moment.ARRIVAL).new  # it would say the same
    analyst.receive(sent(0.3, "late", payer=2, payee=5, minute=4))
    clock.now += MINUTE
    second = analyst.again("t-1", Moment.ARRIVAL)
    assert (second.new, second.analysis.graph_seq, second.analysis.created_at) == (True, 3, clock.now)
    assert second.analysis.cut == first.analysis.cut
    assert second.analysis.score == pytest.approx(0.31)
    assert not analyst.again("t-1", Moment.ARRIVAL).new


def test_at_close_it_sees_what_happened_next_and_never_itself(start: Start, model: Toy, clock: Clock) -> None:
    analyst = start(model, at_close(delay=360))
    analyst.receive(sent(0.3))
    for number, minute in enumerate((359, 360), start=2):
        clock.now = NOW + minute * MINUTE
        analyst.receive(sent(0.3, f"t-{number}", payer=2, payee=3, minute=minute))
    clock.now = NOW + 360 * MINUTE - 1
    status, detail = refused(lambda: analyst.again("t-1", Moment.CLOSE))
    assert status == 409
    assert instant(NOW + 360 * MINUTE).isoformat() in detail
    clock.now += 1
    answer = analyst.again("t-1", Moment.CLOSE)
    assert (answer.new, answer.analysis.model_version) == (True, "toy-close")
    assert (answer.analysis.cut, answer.analysis.graph_seq) == (START + 360, 3)
    assert answer.analysis.score == pytest.approx(0.31)


def test_an_imported_operation_is_analysed_first_as_it_arrived(
    start: Start, healthy: Analyst, store: Store, model: Toy, clock: Clock
) -> None:
    """Nobody has analysed it, so the first one to ask for another moment would make its first analysis."""
    analyst = start(model, at_close(delay=30))
    history = [sent(0.2, f"t-{minute}", payer=1, payee=2 + minute, minute=minute) for minute in range(4)]
    with store.writing() as connection:
        for one in history:
            insert(connection, one, one.amount_paid, clock.now)
    expected = [healthy.receive(one) for one in history]

    at_the_end = analyst.again("t-0", Moment.CLOSE)
    assert (at_the_end.new, at_the_end.analysis.graph_seq) == (True, 4)
    assert at_the_end.analysis.score == pytest.approx(0.23)
    second = analyst.again("t-1", Moment.ARRIVAL)
    assert second.new
    assert told(second) == told(expected[1])
    assert second.analysis.detail.signals.payer.events == 1


def test_without_the_operation_or_the_model_there_is_nothing_to_analyse(analyst: Analyst) -> None:
    analyst.receive(sent(0.3))
    assert refused(lambda: analyst.again("t-2", Moment.ARRIVAL))[0] == 404
    assert refused(lambda: analyst.again("t-1", Moment.CLOSE))[0] == 409


def test_a_later_analysis_opens_a_case_that_is_not_blind_and_never_a_second_one(
    store: Store, start: Start
) -> None:
    analyst = start(toy(policy=policy(threshold=0.31, audit=0, blind=1)))
    assert not analyst.receive(sent(0.3, minute=9)).opened
    openings = list[bool]()
    for number in range(2):
        analyst.receive(sent(0.1, f"late-{number}", payer=2, payee=5, minute=number))
        openings.append(analyst.again("t-1", Moment.ARRIVAL).opened)
    assert openings == [True, False]
    with store.reading() as connection:
        case = case_of(connection, 1)
        assert case is not None
        assert not case.blind  # its score was already in sight
        assert case.analysis_id == analyses(connection, 1)[1].analysis_id


def test_an_explanation_is_worked_out_once_and_looks_at_what_was_seen(
    analyst: Analyst, model: Toy, store: Store
) -> None:
    analyst.receive(sent(0.3))
    answer = analyst.receive(sent(0.49, "t-2", minute=5))
    analyst.receive(sent(0.3, "late", minute=2))
    found = analyst.explain(answer.operation, answer.analysis).result()
    assert found is not None
    assert (found.probability, found.candidates) == (answer.analysis.score, 1)
    assert [(one.event, round(one.delta, 6)) for one in found.events] == [(1, 0.01)]
    assert found.counterfactual == (1,)  # without t-1 it would not reach 0.5
    asked = model.asked
    assert analyst.explain(answer.operation, answer.analysis).result(0) == found  # it waits for nobody
    assert model.asked == asked
    with store.reading() as connection:
        assert explanation(connection, answer.analysis.analysis_id) == found


def test_explanations_are_worked_out_one_at_a_time_and_once(
    analyst: Analyst, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each one holds a connection for as long as it lasts, and everybody who reads shares a few."""
    answers = [analyst.receive(sent(0.2, f"t-{one}", 2 * one, 2 * one + 1)) for one in range(READERS)]
    right, inside, most, made = analysis.explain, 0, 0, 0

    def slow(*asked: Any) -> Explanation:
        nonlocal inside, most, made
        inside, made = inside + 1, made + 1
        most = max(most, inside)
        time.sleep(0.05)
        inside -= 1
        return right(*asked)

    def ask(one: Answer) -> Explanation | None:
        return analyst.explain(one.operation, one.analysis).result()

    monkeypatch.setattr(analysis, "explain", slow)
    with ThreadPoolExecutor(2 * READERS) as pool:
        found = list(pool.map(ask, answers * 2))
    assert found[:READERS] == found[READERS:]
    assert None not in found
    assert (most, made) == (1, READERS)


def test_there_is_no_explanation_without_its_model(
    analyst: Analyst, start: Start, model: Toy, caplog: pytest.LogCaptureFixture
) -> None:
    answer = analyst.receive(sent(0.3))
    newer = start(toy(model_version="toy-2"))
    assert newer.explain(answer.operation, answer.analysis).result() is None
    model.fails = True
    assert analyst.explain(answer.operation, answer.analysis).result() is None
    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    model.fails = False
    assert analyst.explain(answer.operation, answer.analysis).result() is not None


def test_an_account_tells_its_activity_its_risk_and_its_partners(analyst: Analyst, clock: Clock) -> None:
    analyst.receive(sent(0.2, "t-1", payer=1, payee=2, minute=-2 * DAY))
    analyst.receive(sent(0.2, "t-2", payer=1, payee=3, minute=0))
    analyst.receive(sent(0.2, "t-3", payer=2, payee=1, minute=5))
    clock.now = NOW + 5 * MINUTE + 1  # the operation of this minute counts
    found = analyst.account(11, "A-1", None)
    assert found.cut == START + 6
    assert found.activity == {
        (Direction.SENT, DAY): Activity(1, 20, 1),
        (Direction.SENT, 7 * DAY): Activity(2, 40, 2),
        (Direction.RECEIVED, DAY): Activity(1, 20, 1),
        (Direction.RECEIVED, 7 * DAY): Activity(1, 20, 1),
    }
    assert (found.risk.events, found.risk.withheld) == (3, 0)
    assert [(one.account.number, one.sent, one.received) for one in found.partners] == [
        ("A-2", 1, 1),
        ("A-3", 1, 0),
    ]
    earlier = analyst.account(11, "A-1", instant(NOW - MINUTE))
    assert earlier.cut == START
    assert (earlier.risk.events, len(earlier.partners)) == (1, 1)
    assert refused(lambda: analyst.account(11, "A-2", None))[0] == 404


def test_it_does_not_start_with_a_model_that_does_not_fit(store: Store, model: Toy, clock: Clock) -> None:
    others = VOCABULARY.model_copy(update={"currencies": VOCABULARY.currencies[:2]})
    with pytest.raises(StoreError, match="toy-close does not score at arrival"):
        Analyst(store, at_close(), None, KEY, clock)
    with pytest.raises(StoreError, match="toy-1 does not score at close"):
        Analyst(store, model, model, KEY, clock)
    with pytest.raises(StoreError, match="other rates"):
        Analyst(store, toy(vocabulary=others), None, KEY, clock)
    Analyst(store, model, at_close(), KEY, clock)
    Analyst(store, toy(), at_close(), KEY, clock)  # the same ones, once it starts again
    with pytest.raises(StoreError, match="under the name toy-close"):
        Analyst(store, model, at_close(delay=1), KEY, clock)
