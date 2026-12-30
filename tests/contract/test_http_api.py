"""The API as its own OpenAPI document tells it. A new route is found there, so these tests watch it too.

A page that stays out of the document is not seen from here. It needs its own tests.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import schemathesis.checks
from hypothesis import settings

from graphsentinel.contracts.signals import RiskSettings
from graphsentinel.store.schema import Store
from tests.unit.service.serving import Service, body, serving, toy
from tests.unit.store.samples import VOCABULARY, policy

HEALTH = {"/healthz", "/readyz"}  # nobody needs a token to ask
KNOWN = {"tx_id": "t-1", "analysis_id": 1, "bank": 11, "number": "A-1"}  # one of each thing that a path names


@pytest.fixture
def service(tmp_path: Path) -> Iterator[Service]:
    """Return a service where the first operation has a case that nobody has decided."""
    with serving(Store.open(tmp_path / "store.sqlite3", VOCABULARY.currencies), toy()) as service:
        service.send(body(0.6))
        yield service


def routes(service: Service, **known: object) -> list[tuple[str, str]]:
    """Return the method and the path of every route, about something that exists."""
    paths = service.client.get("/openapi.json").json()["paths"]
    return [(method.upper(), path.format(**KNOWN | known)) for path, some in paths.items() for method in some]


@pytest.fixture
def document(service: Service) -> Any:
    return schemathesis.openapi.from_url(f"{service.client.base_url}/openapi.json")


# Schemathesis finds its checks by name and does not tell all its types.
api: Any = schemathesis.pytest.from_fixture("document")
checks: Any = schemathesis.checks


@api.parametrize()
@settings(max_examples=25, deadline=None)
def test_nothing_that_the_document_allows_or_forbids_breaks_it(case: Any) -> None:
    demanded = [
        checks.not_a_server_error,
        checks.status_code_conformance,
        checks.content_type_conformance,
        checks.response_schema_conformance,
    ]
    made_up = case.path_parameters
    real = {name: KNOWN[name] for name in list[str](made_up or ())}
    for path in (made_up, real):
        case.path_parameters = path
        for who in ("sender", "another"):  # between the two, they have every permission
            case.call_and_validate(headers={"Authorization": f"Bearer token-of-{who}"}, checks=demanded)


def test_every_route_asks_for_one_permission(service: Service) -> None:
    for method, path in routes(service):
        without = service.ask(None, method, path).status_code
        entered = [
            who
            for who in ("sender", "reader", "reviewer")
            if service.ask(who, method, path).status_code != 403
        ]
        assert (without, len(entered)) == ((200, 3) if path in HEALTH else (401, 1)), path


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        *(
            ("amount_paid", one)
            for one in ("NaN", "Infinity", "-Infinity", "1e999", "-1", "1.5", "true", '"1"')
        ),
        *(("amount_received", one) for one in ("1000000000000001", "null", "[]")),
        ("event_time", '"2023-11-14T22:13:20"'),  # without a zone
        ("event_time", '"2023-11-14T23:18:01Z"'),  # in the future of the service
        ("event_time", '"9999-12-31T23:59:59-14:00"'),
        ("event_time", '"0001-01-01T00:00:00+14:00"'),
        ("event_time", "1700000000"),
        ("event_time", '"1700000000"'),
        ("payer", '{"bank": 1, "number": "A-1", "name": "Somebody"}'),
        ("payer", '{"bank": NaN, "number": "A-1"}'),
        ("payer", '{"bank": 1, "number": "../../etc"}'),
        ("tx_id", '"\\ud800"'),
        ("payment_format", '"\\u0000"'),
        ("unknown", "1"),
        ("score", "0"),
    ],
)
def test_what_is_not_an_operation_is_refused(field: str, wrong: str, service: Service) -> None:
    whole = {name: json.dumps(value) for name, value in body(0.2, "t-2").items()} | {field: wrong}
    text = "{" + ", ".join(f'"{name}": {value}' for name, value in whole.items()) + "}"
    headers = {"Content-Type": "application/json"}
    answer = service.ask("sender", "POST", "/v1/transactions", content=text, headers=headers)
    assert (answer.status_code, answer.json()["status"]) == (422, 422)
    assert service.ask("reader", "GET", "/v1/transactions/t-2").status_code == 404


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        *(("expected_version", one) for one in ("NaN", "Infinity", "-1", "0.5", "true", '"0"', "null")),
        *(("reason", one) for one in ('""', '"  "', '"\\u0000"', '"\\ud800"', json.dumps("x" * 2001), "7")),
        ("verdict", '"guilty"'),
        ("reviewer", '"somebody else"'),
    ],
)
def test_what_is_not_a_decision_is_refused(field: str, wrong: str, service: Service) -> None:
    whole = {"expected_version": "0", "verdict": '"licit"', "reason": '"A salary"', field: wrong}
    text = "{" + ", ".join(f'"{name}": {value}' for name, value in whole.items()) + "}"
    headers = {"Content-Type": "application/json", "Idempotency-Key": "key"}
    answer = service.ask("reviewer", "POST", "/v1/cases/1/reviews", content=text, headers=headers)
    assert (answer.status_code, answer.json()["status"]) == (422, 422)
    assert service.read("reviewer", "/v1/cases/1")["case"]["version"] == 0


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", "null", '"text"', "{}", "\x00", "[" * 60_000, '{"tx_id": 1' + "0" * 5000 + "}"],
    ids=lambda text: str(text)[:12],
)
def test_a_body_that_nobody_can_read_is_refused(text: str, service: Service) -> None:
    for who, path in (("sender", "/v1/transactions"), ("reviewer", "/v1/cases/1/reviews")):
        headers = {"Content-Type": "application/json", "Idempotency-Key": "key"}
        answer = service.ask(who, "POST", path, content=text, headers=headers)
        assert answer.status_code in {400, 422}
        assert answer.headers["Content-Type"] == "application/problem+json"


def test_no_route_that_reads_tells_what_a_blind_case_hides(tmp_path: Path) -> None:
    """Two services live the same, but where one model sees an alert the other sees nothing strange.

    As long as nobody has decided that case, whatever anybody reads has to be equal in both. It covers
    the score and everything that comes from it: why the case was opened, the explanation and the risks
    of the accounts and of the operations around it.
    """

    def life(score: float) -> tuple[dict[str, str], dict[str, str]]:
        settings = RiskSettings(group_threshold=0.3, last_events=2)  # so few that one can push out another
        model = toy(policy=policy(audit=1, blind=1), signals=settings)
        model.capricious = {50: score}
        store = Store.open(tmp_path / f"{score}.sqlite3", VOCABULARY.currencies)
        with serving(store, model) as service:
            service.send(body(0.4, "first", payer=3, payee=1, minute=0))
            service.send(body(0.5, "hidden", payer=1, payee=2, minute=5))
            service.send(body(0.4, "next", payer=2, payee=1, minute=6))
            service.send(body(0.4, "last", payer=1, payee=4, minute=7))
            for case in (1, 3, 4):
                decide(service, case)
            before = read_everything(service)
            decide(service, 2)
            return before, read_everything(service)

    def decide(service: Service, case: int) -> None:
        decision = {"expected_version": 0, "verdict": "licit", "reason": "A salary"}
        headers = {"Idempotency-Key": f"key-{case}"}
        path = f"/v1/cases/{case}/reviews"
        assert service.ask("reviewer", "POST", path, json=decision, headers=headers).status_code == 201

    def read_everything(service: Service) -> dict[str, str]:
        found = dict[str, str]()
        for case, name in enumerate(("first", "hidden", "next", "last"), start=1):
            known = {"analysis_id": case, "tx_id": name, "number": f"A-{case}", "bank": 10 + case}
            for method, path in routes(service, **known):
                if method == "GET":
                    answers = (service.ask(who, method, path) for who in ("reader", "reviewer"))
                    (found[path],) = {one.text for one in answers if one.status_code != 403}
        return found

    (low, low_later), (high, high_later) = life(0.1), life(0.9)
    assert low == high
    different = {path for path in low_later if low_later[path] != high_later[path]}
    # For its payer it is not among the last two operations any more, and for its payee it is.
    assert different >= {"/v1/transactions/hidden", "/v1/cases", "/v1/cases/2", "/v1/accounts/12/A-2"}
