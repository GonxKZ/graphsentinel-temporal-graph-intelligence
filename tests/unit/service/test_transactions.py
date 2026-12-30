"""The routes of the operations, asked over HTTP."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import pytest

from graphsentinel.contracts.explanations import Explanation
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.service import analysis
from graphsentinel.service.analysis import Analyst
from graphsentinel.store.operations import MINUTE, explanation, instant
from graphsentinel.store.schema import Store
from tests.unit.service.serving import Service, body, serving, toy, wait_until
from tests.unit.store.samples import NOW

CROWD = 50  # more than the threads that every route shares


def at(minute: int) -> str:
    """Write an instant as the service does."""
    return instant(NOW + minute * MINUTE).isoformat().replace("+00:00", "Z")


def test_an_operation_that_arrives_is_answered_with_its_analysis(service: Service) -> None:
    service.send(body(0.2, minute=-9))
    answer = service.send(body(0.3, "t-2", payer=2, payee=3))
    result = answer.pop("result")
    assert answer == {
        "analysis_id": 2,
        "tx_id": "t-2",
        "model_version": "toy-1",
        "cut": at(0),
        "graph_seq": 2,
        "analysed_at": at(60),
        "context": {"events": 1, "truncated": False},
    }
    assert result["probability"] == pytest.approx(0.31)
    assert (result["alert"], result["warnings"], result["explanation"]) == (False, [], None)
    assert result["inputs"]["payer_sent_last_usd"] is None  # there was none, and JSON has no NaN
    assert result["signals"]["payer"]["events"] == 1
    assert result["signals"]["group"]["latest"] == ["t-2"]


def test_the_same_operation_is_answered_the_same(service: Service) -> None:
    first = service.send(body(0.3))
    assert service.send(body(0.3), status=200) == first
    other_zone = {**body(0.3), "event_time": "2023-11-14T23:13:00+01:00"}  # the same instant
    assert service.send(other_zone, status=200) == first


@pytest.mark.parametrize(
    ("change", "status", "member"),
    [
        ({"amount_paid": 31}, 409, "detail"),
        ({"tx_id": "t-2", "event_time": at(66)}, 422, "detail"),
        ({"tx_id": "t-2", "amount_paid": 0.5}, 422, "errors"),
    ],
)
def test_an_operation_that_cannot_enter_is_explained(
    change: dict[str, object], status: int, member: str, service: Service
) -> None:
    service.send(body(0.3))
    answer = service.ask("sender", "POST", "/v1/transactions", json={**body(0.3), **change})
    assert (answer.status_code, answer.json()["status"]) == (status, status)
    assert answer.headers["Content-Type"] == "application/problem+json"
    assert answer.json()[member]
    assert service.ask("reader", "GET", "/v1/transactions/t-2").status_code == 404


def test_when_the_model_fails_it_asks_to_send_it_again(store: Store) -> None:
    model = toy()
    with serving(store, model) as service:
        model.fails = True
        answer = service.ask("sender", "POST", "/v1/transactions", json=body(0.3))
        assert (answer.status_code, answer.headers["Retry-After"]) == (503, "5")
        assert service.read("reader", "/v1/transactions/t-1")["analyses"] == []
        model.fails = False
        service.send(body(0.3), status=201)
        service.send(body(0.3), status=200)


def test_an_operation_is_told_with_its_analyses_and_the_last_one_explained(store: Store) -> None:
    close = toy(model_version="toy-close", timing=Timing(moment=Moment.CLOSE, delay=10))
    with serving(store, toy(), close) as service:
        service.send({**body(0.3), "currency_paid": "Token"})
        service.send(body(0.3, "t-2", minute=5))
        analyses = "/v1/transactions/t-1/analyses"
        assert service.ask("sender", "POST", analyses, json={"moment": "close"}).status_code == 201
        assert service.ask("sender", "POST", analyses, json={"moment": "close"}).status_code == 200
        found = service.read("reader", "/v1/transactions/t-1")
    asked = {**body(0.3), "currency_paid": "Token", "event_time": at(0)}
    assert found["operation"] == {**asked, "seq": 1, "received_at": at(60), "usd_cents": None}
    first, last = found["analyses"]
    assert (first["model_version"], first["result"]["explanation"]) == ("toy-1", None)
    assert (last["model_version"], last["cut"], last["graph_seq"]) == ("toy-close", at(10), 2)
    explained = last["result"]["explanation"]
    assert explained["model_version"] == "toy-close"
    assert explained["events"] == [{"tx_id": "t-2", "delta": pytest.approx(0.01)}]


def test_an_analysis_can_be_repeated_when_something_arrives_late(service: Service) -> None:
    first = service.send(body(0.3))
    analyses = "/v1/transactions/t-1/analyses"
    same = service.ask("sender", "POST", analyses, json={"moment": "arrival"})
    assert (same.status_code, same.json()) == (200, first)
    service.send(body(0.3, "late", minute=-5))
    other = service.ask("sender", "POST", analyses, json={"moment": "arrival"})
    assert (other.status_code, other.json()["graph_seq"]) == (201, 2)
    assert service.ask("sender", "POST", analyses, json={"moment": "close"}).status_code == 409
    missing = service.ask("sender", "POST", "/v1/transactions/t-9/analyses", json={"moment": "arrival"})
    assert missing.status_code == 404


def test_what_was_seen_can_be_read_again(service: Service) -> None:
    def seen(query: str = "") -> tuple[object, ...]:
        found = service.read("reader", f"/v1/transactions/t-3/context{query}")
        ends = ([one["tx_id"] for one in found[end]] for end in ("payer", "payee"))
        return found["cut"], found["graph_seq"], *ends, found["truncated"]

    service.send(body(0.1, "t-1", payer=1, payee=2, minute=1))
    service.send(body(0.1, "t-2", payer=3, payee=1, minute=2))
    service.send(body(0.1, "t-3", payer=1, payee=3, minute=9))
    service.send(body(0.1, "late", payer=3, payee=4, minute=3))
    on_arrival = (at(9), 3, ["t-2", "t-1"], ["t-2"], False)
    assert seen() == on_arrival
    assert seen("?graph_seq=4") == (at(9), 4, ["t-2", "t-1"], ["late", "t-2"], False)
    assert seen(f"?cut={at(2)}") == (at(2), 3, ["t-1"], [], False)
    assert seen(f"?cut={at(9)}&graph_seq=3") == on_arrival


@pytest.mark.parametrize(
    "query",
    [
        "graph_seq=0",
        "graph_seq=1",
        "graph_seq=4",
        "graph_seq=x",
        f"cut={at(1)[:-1]}",
        "cut=9",
        "cut=2023-11-14T22:13:30Z",
    ],
)
def test_a_context_that_makes_no_sense_is_refused(query: str, service: Service) -> None:
    for number in (1, 2, 3):
        service.send(body(0.1, f"t-{number}"))
    answer = service.ask("reader", "GET", f"/v1/transactions/t-2/context?{query}")
    assert answer.status_code == 422


def test_only_the_last_operations_are_told(service: Service) -> None:
    for number in range(22):
        service.send(body(0, f"t-{number}", minute=number))
    found = service.read("reader", "/v1/transactions/t-21/context")
    assert [one["tx_id"] for one in found["payer"]] == [f"t-{number}" for number in range(20, 0, -1)]
    assert found["truncated"]
    assert service.read("reader", "/v1/transactions/t-21")["analyses"][0]["context"] == {
        "events": 20,
        "truncated": True,
    }


def test_the_explanation_of_an_alert_is_ready_before_anybody_asks(store: Store) -> None:
    model = toy()
    with serving(store, model) as service:
        quiet = service.send(body(0.49, minute=9))["analysis_id"]
        first = service.send(body(0.6, "t-2", payer=3, payee=4))["analysis_id"]
        for number in (1, 2):
            service.send(body(0, f"late-{number}"))
        again = service.ask("sender", "POST", "/v1/transactions/t-1/analyses", json={"moment": "arrival"})
        second = again.json()["analysis_id"]  # with two more in its past, it is an alert too
        wait_until(
            lambda: _explained(store, first) and _explained(store, second), "nobody has explained the alerts"
        )
        assert not _explained(store, quiet)
        asked = model.asked
        for number in (1, 2):
            service.read("reader", f"/v1/transactions/t-{number}")
        assert model.asked == asked


def test_a_case_that_is_opened_when_somebody_asks_again_is_explained_too(store: Store) -> None:
    """The first analysis opens it, and the request has asked for the second one."""
    model, close = toy(), toy(model_version="toy-close", timing=Timing(moment=Moment.CLOSE, delay=10))
    with serving(store, model, close) as service:
        model.fails = True
        assert service.ask("sender", "POST", "/v1/transactions", json=body(0.6)).status_code == 503
        model.fails = False
        service.send(body(0.1, "t-2", minute=5))
        again = service.ask("sender", "POST", "/v1/transactions/t-1/analyses", json={"moment": "close"})
        assert (again.status_code, again.json()["model_version"]) == (201, "toy-close")
        (case,) = service.read("reviewer", "/v1/cases")["cases"]
        assert case["analysis_id"] < again.json()["analysis_id"]
        wait_until(lambda: _explained(store, case["analysis_id"]), "nobody has explained the case")


@pytest.mark.parametrize(("who", "path"), [("reader", "/v1/transactions/t-{}"), ("reviewer", "/v1/cases/{}")])
def test_whoever_waits_for_an_explanation_does_not_stop_the_others(
    who: str, path: str, store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    explain, ask, may_go_on = analysis.explain, Analyst.explain, Event()
    made, waiting = list[object](), list[object]()

    def slow(*asked: Any) -> Explanation:
        assert may_go_on.wait(60)
        made.append(asked)
        return explain(*asked)

    def counted(*asked: Any, **how: Any) -> Any:
        waiting.append(asked)
        return ask(*asked, **how)

    monkeypatch.setattr(analysis, "explain", slow)
    everybody = range(1, CROWD + 1)
    with serving(store, toy()) as service, ThreadPoolExecutor(CROWD) as people:
        try:
            for number in everybody:  # each one opens a case, whose explanation has to wait
                service.send(body(0.6, f"t-{number}", payer=2 * number, payee=2 * number + 1))
            monkeypatch.setattr(Analyst, "explain", counted)
            reads = [people.submit(service.read, who, path.format(number)) for number in everybody]
            wait_until(lambda: len(waiting) == CROWD, "some of them have not even been attended")
            assert service.ask(None, "GET", "/healthz").status_code == 200
            service.send(body(0.1, "another"))
            assert not any(one.done() for one in reads)
        finally:
            may_go_on.set()
        for one in reads:
            found = one.result()
            last = found["analysis"] if "analysis" in found else found["analyses"][-1]
            assert last["result"]["explanation"]["model_version"] == "toy-1"
    assert len(made) == CROWD


def _explained(store: Store, analysis_id: int) -> bool:
    with store.reading() as connection:
        return explanation(connection, analysis_id) is not None
