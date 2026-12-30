"""Twelve people, or twelve programs, ask for the same thing at the same instant, over HTTP."""

from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import httpx
import pytest

from graphsentinel.store.schema import Store
from tests.unit.service.serving import Service, body, serving, toy
from tests.unit.store.samples import VOCABULARY

TIMES = 12


@pytest.fixture
def service(tmp_path: Path) -> Iterator[Service]:
    with serving(Store.open(tmp_path / "store.sqlite3", VOCABULARY.currencies), toy()) as service:
        yield service


def at_once(ask: Callable[[int], httpx.Response]) -> list[httpx.Response]:
    """Ask from as many threads, which wait for each other before they start."""
    ready = Barrier(TIMES)

    def one(number: int) -> httpx.Response:
        ready.wait()
        return ask(number)

    with ThreadPoolExecutor(TIMES) as pool:
        return list(pool.map(one, range(TIMES)))


def rows(service: Service) -> dict[str, int]:
    """Count what is stored."""
    query = """SELECT (SELECT count(*) FROM account) AS account, (SELECT count(*) FROM tx) AS tx,
      (SELECT count(*) FROM analysis) AS analysis, (SELECT count(*) FROM review_case) AS review_case,
      (SELECT count(*) FROM review_event) AS review_event"""
    with service.analyst.store.reading() as connection:
        return dict(connection.execute(query).fetchone())


def test_the_same_operation_leaves_one_row(service: Service) -> None:
    answers = at_once(lambda _: service.ask("sender", "POST", "/v1/transactions", json=body(0.6)))
    assert Counter(one.status_code for one in answers) == {201: 1, 200: TIMES - 1}
    assert len({one.text for one in answers}) == 1
    assert rows(service) == {"account": 2, "tx": 1, "analysis": 1, "review_case": 1, "review_event": 0}


def test_an_identifier_for_different_operations_belongs_to_the_first(service: Service) -> None:
    answers = at_once(
        lambda number: service.ask("sender", "POST", "/v1/transactions", json=body(0.1, payee=2 + number))
    )
    assert Counter(one.status_code for one in answers) == {201: 1, 409: TIMES - 1}
    assert rows(service) == {"account": 2, "tx": 1, "analysis": 1, "review_case": 0, "review_event": 0}


def test_one_decision_stays_and_the_others_are_told(service: Service) -> None:
    case = service.send(body(0.6))["analysis_id"]

    def decide(number: int, key: str) -> httpx.Response:
        decision = {"expected_version": 0, "verdict": "licit", "reason": f"The one of number {number}"}
        return service.ask(
            "reviewer",
            "POST",
            f"/v1/cases/{case}/reviews",
            json=decision,
            headers={"Idempotency-Key": key},
        )

    answers = at_once(lambda number: decide(number, f"key-{number}"))
    assert Counter(one.status_code for one in answers) == {201: 1, 409: TIMES - 1}
    assert {one.json()["current_version"] for one in answers if one.status_code == 409} == {1}
    (kept,) = service.read("reviewer", f"/v1/cases/{case}")["decisions"]
    (winner,) = (number for number, one in enumerate(answers) if one.status_code == 201)
    assert kept["reason"] == f"The one of number {winner}"

    again = at_once(lambda _: decide(winner, f"key-{winner}"))  # it did not get the answer, and insists
    assert {one.status_code for one in again} == {200}
    assert rows(service)["review_event"] == 1
