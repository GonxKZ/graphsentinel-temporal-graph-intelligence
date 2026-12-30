"""An operation is kept as it was told, and what was said about it can be read again."""

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from graphsentinel.contracts.events import UNKNOWN, Operation
from graphsentinel.contracts.explanations import EventEffect, Explanation
from graphsentinel.contracts.releases import ReleaseManifest
from graphsentinel.store.operations import (
    AMOUNT_LIMIT,
    Account,
    Partner,
    RawOperation,
    analyses,
    arrived_late,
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
    unseen,
)
from graphsentinel.store.reviews import Decision, Draw, Source, Verdict, decide, open_case
from graphsentinel.store.schema import Store, StoreError
from tests.unit.store.samples import (
    MINUTE,
    NOW,
    VOCABULARY,
    account,
    analysed,
    detail,
    manifest,
    policy,
    raw,
    stored,
    told,
)


def test_an_operation_is_read_as_it_was_told(store: Store) -> None:
    one = raw(
        event_time="2023-11-14T23:13:20.123456+01:00", currency_received="Shell", payment_format="Barter"
    )
    with store.writing() as connection:
        kept = insert(connection, one, 1100, NOW)
    with store.reading() as connection:
        assert find(connection, "t-1") == kept
        assert find(connection, "t-2") is None
        assert last_seq(connection) == kept.seq == 1
    assert kept.raw == one
    assert (kept.usd_cents, kept.received_at) == (1100, NOW)
    assert kept.minute == int(datetime(2023, 11, 14, 22, 13, tzinfo=UTC).timestamp()) // 60


def test_the_model_reads_its_own_codes(store: Store) -> None:
    with store.writing() as connection:
        kept = insert(connection, raw(currency_received="Shell", payment_format="Cash"), 1100, NOW)
    assert kept.coded(VOCABULARY) == Operation(kept.minute, 1, 2, 1100, 1, UNKNOWN, 2)


def test_an_account_is_registered_once(store: Store) -> None:
    with store.writing() as connection:
        first = insert(connection, raw("t-1"), 1100, NOW)
        second = insert(connection, raw("t-2", payer=account(2), payee=account(1)), 1100, NOW)
        other_bank = insert(connection, raw("t-3", payer={"bank": 99, "number": "A-1"}), 1100, NOW)
        assert find_account(connection, 11, "A-1") == first.payer_id
        assert find_account(connection, 12, "A-1") is None
    assert (second.payer_id, second.payee_id) == (first.payee_id, first.payer_id)
    assert other_bank.payer_id not in {first.payer_id, first.payee_id}


def test_several_are_read_at_once_by_their_order_of_arrival(store: Store) -> None:
    with store.writing() as connection:
        kept = [insert(connection, raw(f"t-{one}"), 1100, NOW) for one in range(4)]
        assert by_seq(connection, [4, 2]) == {2: kept[1], 4: kept[3]}
        assert by_seq(connection, []) == {}


@pytest.mark.parametrize(
    "change",
    [
        {"amount_paid": -1},
        {"amount_paid": 10.0},
        {"amount_paid": "10"},
        {"amount_paid": True},
        {"amount_paid": float("nan")},
        {"amount_received": AMOUNT_LIMIT + 1},
        {"event_time": "2023-11-14T22:13:20"},  # without a zone
        {"event_time": 1_700_000_000},  # seconds, or milliseconds?
        {"event_time": "1700000000"},
        {"event_time": "2023-11-14"},
        {"event_time": "1969-12-31T23:59:59Z"},
        {"event_time": "0001-01-01T00:00:00+01:00"},  # in UTC there is no such year
        {"event_time": "9999-12-31T23:59:59-01:00"},
        {"tx_id": ""},
        {"tx_id": "a/b"},
        {"tx_id": "."},
        {"tx_id": "a" * 101},
        {"tx_id": "a\n"},
        {"tx_id": "\ud800"},
        {"currency_paid": ""},
        {"currency_paid": "Euro\0"},
        {"payment_format": "\ud800"},
        {"payer": {"bank": -1, "number": "A-1"}},
        {"payer": {"bank": 2**53, "number": "A-1"}},
        {"payer": {"bank": 1, "number": "A 1"}},
        {"payer": {"bank": 1, "number": "A-1", "owner": "Ana"}},
        {"amount": 10},
    ],
)
def test_what_nobody_could_read_later_is_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RawOperation.model_validate({**told(), **change})


def test_an_instant_goes_to_microseconds_and_back() -> None:
    for moment in (datetime(1970, 1, 1, tzinfo=UTC), datetime(9998, 12, 31, 23, 59, 59, 999_999, tzinfo=UTC)):
        assert instant(microseconds(moment)) == moment
    madrid = datetime(2026, 12, 28, 1, 0, tzinfo=timezone(timedelta(hours=1)))
    assert microseconds(madrid) == microseconds(datetime(2026, 12, 28, tzinfo=UTC))


def test_analyses_are_read_in_order_with_everything_that_was_said(store: Store) -> None:
    with store.writing() as connection:
        one = stored(connection, "t-1", 0, 1, 2)
        first = analysed(connection, one, 0.25)
        second = analysed(connection, one, 0.75, cut=one.minute + 60, graph_seq=9)
        assert analyses(connection, one.seq) == [first, second]
        assert analyses(connection, 5) == []
    assert (first.score, first.cut, first.graph_seq) == (0.25, one.minute, 1)
    assert (first.model_version, first.created_at, first.detail) == ("m-1", NOW, detail())


def test_a_missing_input_is_kept_as_missing(store: Store) -> None:
    unknown = detail(inputs={"usd": float("nan"), "events": 3.0})
    with store.writing() as connection:
        one = stored(connection, "t-1", 0, 1, 2)
        kept = save_analysis(connection, one.seq, "m-1", 0.5, unknown, NOW, cut=one.minute, graph_seq=1)
        assert kept.detail.inputs == {"usd": None, "events": 3.0}


def test_the_scored_operations_of_an_account_come_in_canonical_order(store: Store) -> None:
    with store.writing() as connection:
        kept = {
            name: stored(connection, name, minute, payer, payee)
            for name, minute, payer, payee in (
                ("late", 9, 1, 2),
                ("early", 1, 2, 1),
                ("loop", 5, 1, 1),  # it leaves the account and comes back: it is one operation
                ("elsewhere", 5, 2, 3),
                ("never-scored", 6, 1, 2),
                ("too-late", 20, 1, 2),
                ("not-arrived", 5, 1, 2),
            )
        }
        for name, score in (("late", 0.9), ("early", 0.1), ("loop", 0.5), ("elsewhere", 1), ("too-late", 1)):
            analysed(connection, kept[name], score)
        analysed(connection, kept["not-arrived"], 1)
        analysed(connection, kept["early"], 0.8, graph_seq=7)  # the score that counts is the first one
        seen = {"cut": kept["too-late"].minute, "graph_seq": kept["too-late"].seq}
        payer = kept["late"].payer_id
        found = scored(connection, payer, **seen, limit=10)
        assert found.withheld == 0
        assert found.events.event.tolist() == [kept[name].seq for name in ("early", "loop", "late")]
        assert found.events.probability.tolist() == [0.1, 0.5, 0.9]
        assert found.events.payer.tolist() == [kept["early"].payer_id, payer, payer]
        assert found.events.payee.tolist() == [payer, payer, kept["late"].payee_id]
        assert found.events.usd_cents.tolist() == [1100] * 3
        assert found.events.minute.tolist() == [kept[name].minute for name in ("early", "loop", "late")]
        latest = scored(connection, payer, **seen, limit=2).events.event.tolist()
        assert latest == [kept["loop"].seq, kept["late"].seq]
        risky = scored(connection, payer, **seen, limit=10, since=kept["loop"].minute, at_least=0.6)
        assert risky.events.event.tolist() == [kept["late"].seq]
        others = scored(connection, payer, **seen, limit=10, without=kept["loop"].seq).events.event.tolist()
        assert others == [kept["early"].seq, kept["late"].seq]


def test_a_blind_case_takes_its_score_out_of_the_accounts_until_somebody_decides(store: Store) -> None:
    with store.writing() as connection:
        kept = [stored(connection, f"t-{minute}", minute, 1, 2) for minute in range(3)]
        found = [analysed(connection, one, 0.5) for one in kept]
        for place, blind in ((0, False), (1, True)):
            draw = Draw(Source.SCORE, blind=blind, inclusion_probability=1)
            open_case(connection, found[place], draw, "p-1", NOW)
        asked = {"cut": kept[2].minute + 1, "graph_seq": 3, "limit": 10}
        before = scored(connection, kept[0].payer_id, **asked)
        assert (before.events.event.tolist(), before.withheld) == ([1, 3], 1)
        risky = scored(connection, kept[0].payer_id, **{**asked, "limit": 2}, at_least=0.1)
        assert (risky.events.event.tolist(), risky.withheld) == ([1, 3], 0)
        decision = Decision(expected_version=0, verdict=Verdict.LICIT, reason="A salary")
        decide(connection, found[1].analysis_id, "ana", "key", decision, NOW)
        after = scored(connection, kept[0].payer_id, **asked)
        assert (after.events.event.tolist(), after.withheld) == ([1, 2, 3], 0)


def test_what_an_analysis_could_not_see_of_an_account(store: Store) -> None:
    with store.writing() as connection:
        own, *rest = [
            stored(connection, name, minute, payer, payee)
            for name, minute, payer, payee in (
                ("own", 10, 1, 2),
                ("after", 12, 2, 1),
                ("same-minute", 10, 1, 3),
                ("late", 4, 3, 1),
                ("loop", 11, 1, 1),
                ("elsewhere", 12, 2, 3),
            )
        ]
        seen = {"cut": own.minute, "graph_seq": own.seq, "without": own.seq}
        found = unseen(connection, own.payer_id, **seen, limit=10)
        assert [one.raw.tx_id for one in found] == ["after", "loop", "same-minute", "late"]
        assert found == [rest[place] for place in (0, 3, 1, 2)]
        assert [one.raw.tx_id for one in unseen(connection, own.payer_id, **seen, limit=1)] == ["after"]
        accounts = {own.payer_id, own.payee_id}
        assert arrived_late(connection, accounts, cut=own.minute, graph_seq=own.seq)
        assert not arrived_late(connection, accounts, cut=own.minute, graph_seq=rest[2].seq)
        assert not arrived_late(connection, {own.payee_id}, cut=own.minute, graph_seq=own.seq)


def test_the_accounts_that_an_account_deals_with_most(store: Store) -> None:
    with store.writing() as connection:
        ends = ((1, 9), (1, 2), (2, 1), (1, 3), (1, 1), (1, 3), (3, 1), (4, 1), (1, 5))
        one = [stored(connection, f"t-{minute}", minute, *both) for minute, both in enumerate(ends)][-1]
        account = find_account(connection, 11, "A-1")
        assert account
        asked = {"since": one.minute - 7, "cut": one.minute, "graph_seq": one.seq}
        found = partners(connection, account, **asked, limit=2)
        assert found == [
            Partner(Account(bank=13, number="A-3"), sent=2, received=1, last_minute=one.minute - 2),
            Partner(Account(bank=12, number="A-2"), sent=1, received=1, last_minute=one.minute - 6),
        ]
        every = partners(connection, account, **asked, limit=9)
        assert [one.account.number for one in every] == ["A-3", "A-2", "A-4"]


def test_without_scores_there_is_nothing_to_derive(store: Store) -> None:
    with store.writing() as connection:
        one = stored(connection, "t-1", 0, 1, 2)
        found = scored(connection, one.payer_id, cut=one.minute + 1, graph_seq=1, limit=10)
    assert (len(found.events.event), found.withheld) == (0, 0)


def test_an_explanation_is_kept_once(store: Store) -> None:
    told_once = Explanation(
        method="exact occlusion, 1",
        model_version="m-1",
        probability=0.7,
        without_history=0.1,
        candidates=1,
        events=(EventEffect(3, 0.6),),
        columns=(),
        counterfactual=(3,),
        fidelity=None,
        stability=None,
    )
    with store.writing() as connection:
        one = analysed(connection, stored(connection, "t-1", 0, 1, 2), 0.7)
        assert explanation(connection, one.analysis_id) is None
        save_explanation(connection, one.analysis_id, told_once, NOW)
        save_explanation(connection, one.analysis_id, told_once, NOW + MINUTE)  # two readers asked at once
        assert explanation(connection, one.analysis_id) == told_once


def test_a_version_is_registered_once_and_means_one_thing(store: Store) -> None:
    with store.writing() as connection:
        register(connection, manifest(), NOW + 1)
    with pytest.raises(StoreError, match="m-1"), store.writing() as connection:
        register(connection, manifest(policy=policy(threshold=0.2)), NOW)


def test_what_is_kept_of_a_model_is_what_its_file_says(store: Store) -> None:
    """If a later program gives it one more field, going back to the one before still has to work."""
    file = manifest(model_version="m-2").model_dump(mode="json")
    del file["signals"]["last_events"]
    model = ReleaseManifest.model_validate_json(json.dumps(file))
    assert model.signals.last_events > 0
    with store.writing() as connection:
        register(connection, model, NOW)
        kept = connection.execute("SELECT manifest FROM model_release WHERE model_version = 'm-2'")
        assert json.loads(kept.fetchone()[0]) == file


def test_the_order_of_its_fields_does_not_make_it_another_model(store: Store) -> None:
    file = manifest(model_version="m-2").model_dump(mode="json")
    backwards = json.dumps(dict(reversed(file.items())))
    with store.writing() as connection:
        connection.execute("INSERT INTO model_release VALUES ('m-2', ?, ?)", (backwards, NOW))
        register(connection, ReleaseManifest.model_validate_json(json.dumps(file)), NOW)


def test_the_body_of_a_sender_is_what_the_tests_store() -> None:
    assert raw().model_dump(mode="json") == told()
