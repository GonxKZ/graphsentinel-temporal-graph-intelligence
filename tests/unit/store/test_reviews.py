"""A decision is a new row, it is taken knowing the one before, and nobody edits it later unnoticed."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from hmac import HMAC
from pathlib import Path

import pytest
from pydantic import ValidationError

from graphsentinel.contracts.releases import ReviewPolicy
from graphsentinel.store.operations import analyses
from graphsentinel.store.reviews import (
    Case,
    Decision,
    Draw,
    ReusedKeyError,
    Source,
    StaleVersionError,
    State,
    UnknownCaseError,
    Verdict,
    decide,
    decisions,
    draw,
    find_case,
    open_case,
    queue,
    seals,
)
from graphsentinel.store.schema import Store, StoreError
from tests.unit.store.samples import NOW, analysed, stored

ALERT = Draw(Source.SCORE, blind=False, inclusion_probability=1)
BLIND_ALERT = Draw(Source.SCORE, blind=True, inclusion_probability=1)
AUDIT = Draw(Source.AUDIT, blind=True, inclusion_probability=0.01)
AUDIT_ONE = Draw(Source.AUDIT, blind=True, inclusion_probability=0.1)


def opened(connection: sqlite3.Connection, tx_id: str, draw: Draw, score: float = 0.5) -> Case:
    analysis = analysed(connection, stored(connection, tx_id, 0, 1, 2), score)
    return open_case(connection, analysis, draw, "p-1", NOW)


def decision(version: int = 0, verdict: str = "illicit", reason: str = "It splits the amount") -> Decision:
    return Decision.model_validate({"expected_version": version, "verdict": verdict, "reason": reason})


@pytest.fixture
def judged(store: Store) -> Store:
    """A store with three cases and four decisions."""
    with store.writing() as connection:
        cases = [opened(connection, f"t-{one}", ALERT) for one in range(3)]
        for place, case in enumerate(cases):
            decide(connection, case.analysis_id, "ana", f"key-{place}", decision(), NOW + place)
        decide(connection, 2, "luis", "key-9", decision(1, "licit", "They are the same company"), NOW + 9)
    return store


def policy(**changes: float) -> ReviewPolicy:
    told = {"threshold": 0.5, "audit_probability": 0.1, "blind_probability": 0.3, **changes}
    return ReviewPolicy.model_validate({"version": "p-1", "audit_key_id": "k", **told})


KEY = bytes(range(32))
MANY = [f"t-{one}" for one in range(5000)]


def test_the_draw_is_the_one_of_the_design() -> None:
    """u(label) = HMAC-SHA256(key, label + tx_id) / 2^256, worked out here with another library."""
    lots = {
        label: [int(HMAC(KEY, f"{label}{one}".encode(), sha256).hexdigest(), 16) / 2**256 for one in MANY]
        for label in ("audit", "blind")
    }
    below = [draw(policy(), KEY, one, 0.4999, first=True) for one in MANY]
    above = [draw(policy(), KEY, one, 0.5, first=True) for one in MANY]
    assert below == [AUDIT_ONE if lot < 0.1 else None for lot in lots["audit"]]
    assert above == [BLIND_ALERT if lot < 0.3 else ALERT for lot in lots["blind"]]


def test_the_draws_happen_as_often_as_the_policy_says() -> None:
    """With 5,000 draws, four typical errors are 0.017 for the audits and 0.026 for the blind alerts."""
    audits = sum(draw(policy(), KEY, one, 0.1, first=True) is not None for one in MANY) / len(MANY)
    blind = sum(draw(policy(), KEY, one, 0.9, first=True) == BLIND_ALERT for one in MANY) / len(MANY)
    assert audits == pytest.approx(0.1, abs=0.017)
    assert blind == pytest.approx(0.3, abs=0.026)


def test_another_key_draws_other_operations() -> None:
    mine, theirs = (
        {one for one in MANY if draw(policy(), key, one, 0.1, first=True)} for key in (KEY, KEY[::-1])
    )
    assert len(mine & theirs) < len(mine) / 4


def test_a_later_analysis_opens_no_audit_and_no_blind_case() -> None:
    always = policy(audit_probability=1, blind_probability=1)
    assert draw(always, KEY, "t-1", 0.4, first=True) == Draw(Source.AUDIT, True, 1)
    assert draw(always, KEY, "t-1", 0.4, first=False) is None
    assert draw(always, KEY, "t-1", 0.6, first=True) == BLIND_ALERT
    assert draw(always, KEY, "t-1", 0.6, first=False) == ALERT


def test_a_policy_without_audits_opens_none() -> None:
    assert not any(draw(policy(audit_probability=0), KEY, one, 0.1, first=True) for one in MANY)


def test_a_case_tells_why_it_was_opened(store: Store) -> None:
    with store.writing() as connection:
        case = opened(connection, "t-1", AUDIT)
        assert find_case(connection, case.analysis_id) == case
        assert find_case(connection, 99) is None
        assert [case.analysis_id] == [one.analysis_id for one in analyses(connection, case.tx_seq)]
    assert (case.tx_id, case.source, case.blind, case.inclusion_probability) == ("t-1", "audit", True, 0.01)
    assert (case.policy_version, case.queued_at, case.version, case.verdict) == ("p-1", NOW, 0, None)


def test_the_queue_goes_by_order_of_arrival_and_continues_where_it_was(store: Store) -> None:
    with store.writing() as connection:
        for place, score in enumerate((0.2, 0.9, 0.5, 0.7)):
            opened(connection, f"t-{place}", ALERT, score)
        decide(connection, 2, "ana", "key", decision(), NOW)

        def ids(state: State | None, after: int = 0, limit: int = 10) -> list[int]:
            return [one.analysis_id for one in queue(connection, state=state, after=after, limit=limit)]

        assert ids(None) == [1, 2, 3, 4]
        assert ids(State.OPEN) == [1, 3, 4]
        assert ids(State.DECIDED) == [2]
        assert ids(State.OPEN, limit=2) == [1, 3]
        assert ids(State.OPEN, after=3) == [4]
        (decided,) = queue(connection, state=State.DECIDED, after=0, limit=1)
    assert (decided.version, decided.verdict) == (1, Verdict.ILLICIT)


def test_correcting_a_decision_adds_another_one(store: Store) -> None:
    with store.writing() as connection:
        case = opened(connection, "t-1", ALERT)
        first, new = decide(connection, case.analysis_id, "ana", "one", decision(0), NOW)
        assert new
        second, new = decide(connection, case.analysis_id, "luis", "two", decision(1, "licit"), NOW + 5)
        assert new
        assert decisions(connection, case.analysis_id) == [first, second]
        now = find_case(connection, case.analysis_id)
    assert now is not None
    assert (now.version, now.verdict) == (2, Verdict.LICIT)
    assert (first.version, first.reviewer, first.verdict, first.created_at) == (1, "ana", "illicit", NOW)
    assert (second.version, second.reviewer, second.reason) == (2, "luis", "It splits the amount")


def test_who_decides_without_seeing_the_last_decision_is_told(store: Store) -> None:
    with store.writing() as connection:
        case = opened(connection, "t-1", ALERT)
        decide(connection, case.analysis_id, "ana", "one", decision(0), NOW)
        for version in (0, 2):
            with pytest.raises(StaleVersionError) as raised:
                decide(connection, case.analysis_id, "luis", "two", decision(version), NOW)
            assert raised.value.current == 1
        assert len(decisions(connection, case.analysis_id)) == 1
        with pytest.raises(UnknownCaseError):
            decide(connection, 99, "ana", "three", decision(0), NOW)


def test_the_same_request_twice_is_one_decision(store: Store) -> None:
    with store.writing() as connection:
        case = opened(connection, "t-1", ALERT)
        other = opened(connection, "t-2", ALERT)
        first, _ = decide(connection, case.analysis_id, "ana", "one", decision(0), NOW)
        decide(connection, case.analysis_id, "luis", "one", decision(1), NOW + 1)  # his key, not hers
        assert decide(connection, case.analysis_id, "ana", "one", decision(0), NOW + 9) == (first, False)
        for wrong in (decision(1), decision(0, "licit"), decision(0, reason="Something else")):
            with pytest.raises(ReusedKeyError):
                decide(connection, case.analysis_id, "ana", "one", wrong, NOW)
        with pytest.raises(ReusedKeyError):
            decide(connection, other.analysis_id, "ana", "one", decision(0), NOW)
        assert len(decisions(connection, case.analysis_id)) == 2


@pytest.mark.parametrize(("draw", "seen"), [(ALERT, True), (BLIND_ALERT, False), (AUDIT, False)])
def test_it_is_written_whether_the_score_was_visible(store: Store, draw: Draw, seen: bool) -> None:
    with store.writing() as connection:
        case = opened(connection, "t-1", draw)
        assert case.hidden is not seen
        first, _ = decide(connection, case.analysis_id, "ana", "one", decision(0), NOW)
        second, _ = decide(connection, case.analysis_id, "ana", "two", decision(1), NOW)
    assert (first.score_visible, second.score_visible) == (seen, True)


@pytest.mark.parametrize("reason", ["", "   ", "\n", "a\0b", "\ud800", "a" * 2001])
def test_a_reason_says_something_that_can_be_read(reason: str) -> None:
    with pytest.raises(ValidationError):
        decision(reason=reason)


def test_a_reason_may_have_several_lines() -> None:
    assert decision(reason="  First\r\n\tSecond: ñ, 金\n").reason == "First\r\n\tSecond: ñ, 金"


def test_each_decision_seals_the_one_before(judged: Store) -> None:
    """The content is written here by hand, so that somebody else can check a chain without this program."""
    with judged.reading() as connection:
        found, rows = seals(connection), connection.execute("SELECT * FROM review_event").fetchall()
    assert len(found) == 4
    content = (
        '{"analysis_id":1,"created_at":%d,"event_id":1,"idempotency_key":"key-0",'
        '"reason":"It splits the amount","reviewer":"ana","score_visible":1,"verdict":"illicit","version":1}'
    )
    first = sha256(bytes(32) + (content % NOW).encode()).hexdigest()
    assert found[0] == first == rows[0]["hash"].hex()
    assert [row["prev_hash"].hex() for row in rows[1:]] == found[:-1]


def tampered(path: Path, *orders: str) -> None:
    """Do what whoever can write in the file could do, without this program."""
    with closing(sqlite3.connect(path)) as connection:
        for name in ("review_event_no_update", "review_event_no_delete"):
            connection.execute(f"DROP TRIGGER {name}")
        for order in orders:
            assert connection.execute(order).rowcount == 1
        connection.commit()


@pytest.mark.parametrize(
    "order",
    [
        "UPDATE review_event SET reason = 'Nothing strange' WHERE event_id = 2",
        "UPDATE review_event SET verdict = 'licit' WHERE event_id = 2",
        "UPDATE review_event SET reviewer = 'eva' WHERE event_id = 2",
        "UPDATE review_event SET score_visible = 0 WHERE event_id = 2",
        "UPDATE review_event SET created_at = 5 WHERE event_id = 2",
        "UPDATE review_event SET idempotency_key = 'other' WHERE event_id = 2",
        "UPDATE review_event SET version = 7 WHERE event_id = 2",
        "UPDATE review_event SET analysis_id = 3, version = 9 WHERE event_id = 2",
        "UPDATE review_event SET prev_hash = zeroblob(32) WHERE event_id = 2",
        "UPDATE review_event SET hash = randomblob(32) WHERE event_id = 2",
    ],
)
def test_an_edited_decision_is_found(judged: Store, order: str) -> None:
    tampered(judged.path, order)
    with judged.reading() as connection, pytest.raises(StoreError, match="decision 2"):
        seals(connection)


def test_a_removed_decision_is_found_unless_it_is_the_last_one(judged: Store) -> None:
    """The last ones leave no trace in the file: that is why a seal has to be kept somewhere else."""
    with judged.reading() as connection:
        before = seals(connection)
    tampered(judged.path, "DELETE FROM review_event WHERE event_id = 4")
    with judged.reading() as connection:
        assert seals(connection) == before[:3]
    with closing(sqlite3.connect(judged.path)) as connection:
        connection.execute("DELETE FROM review_event WHERE event_id = 1")
        connection.commit()
    with judged.reading() as connection, pytest.raises(StoreError, match="decision 2"):
        seals(connection)
