"""The queue of cases, what a person sees of each one and what happens when they decide, over HTTP."""

from collections.abc import Iterator
from typing import Any

import pytest

from graphsentinel.contracts.explanations import Explanation
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.service.cases import ShownExplanation
from graphsentinel.store.schema import Store
from tests.unit.service.serving import Service, body, serving, toy
from tests.unit.service.test_transactions import at
from tests.unit.store.samples import policy, stored

VERDICT = {"expected_version": 0, "verdict": "licit", "reason": "It is a salary"}


@pytest.fixture
def blind(store: Store) -> Iterator[Service]:
    """A service where everything has to be judged without its score."""
    close = toy(
        model_version="toy-close",
        timing=Timing(moment=Moment.CLOSE, delay=10),
        policy=policy(audit=1, blind=1),
    )
    with serving(store, toy(policy=policy(audit=1, blind=1)), close) as service:
        yield service


def decide(
    service: Service, case: int, key: str | None = "key-1", who: str = "reviewer", **changes: object
) -> Any:
    headers = {} if key is None else {"Idempotency-Key": key}
    return service.ask(who, "POST", f"/v1/cases/{case}/reviews", json=VERDICT | changes, headers=headers)


def test_the_queue_goes_from_the_oldest_and_by_pages(service: Service) -> None:
    for number in range(1, 6):
        service.send(body(0.6 if number % 2 else 0.1, f"t-{number}", payer=number, payee=number + 10))
    first = service.read("reviewer", "/v1/cases?limit=2")
    assert [one["tx_id"] for one in first["cases"]] == ["t-1", "t-3"]
    assert first["cases"][0] == {
        "analysis_id": 1,
        "tx_id": "t-1",
        "state": "open",
        "version": 0,
        "verdict": None,
        "queued_at": at(60),
        "policy_version": "toy-policy",
        "blind": False,
        "source": "score",
        "inclusion_probability": 1,
    }
    second = service.read("reviewer", f"/v1/cases?limit=2&after={first['next']}")
    assert ([one["tx_id"] for one in second["cases"]], second["next"]) == (["t-5"], None)
    assert decide(service, 3).status_code == 201
    found = {
        state: [one["tx_id"] for one in service.read("reviewer", f"/v1/cases?state={state}")["cases"]]
        for state in ("open", "decided")
    }
    assert found == {"open": ["t-1", "t-5"], "decided": ["t-3"]}


@pytest.mark.parametrize("query", ["state=closed", "after=-1", "limit=0", "limit=101", "after=x"])
def test_a_page_that_makes_no_sense_is_refused(query: str, service: Service) -> None:
    assert service.ask("reviewer", "GET", f"/v1/cases?{query}").status_code == 422


def test_a_case_keeps_apart_what_was_known_and_what_came_later(service: Service) -> None:
    service.send(body(0.1, "before", payer=1, payee=3, minute=1))
    case = service.send(body(0.6, minute=5))["analysis_id"]
    service.send(body(0.1, "after", payer=2, payee=4, minute=7))
    found = service.read("reviewer", f"/v1/cases/{case}")
    assert found["operation"]["tx_id"] == found["case"]["tx_id"] == "t-1"
    assert found["analysis"]["result"]["probability"] == pytest.approx(0.61)
    assert found["analysis"]["result"]["explanation"]["events"][0]["tx_id"] == "before"
    seen, later = found["seen"], found["later"]
    assert (seen["cut"], seen["graph_seq"]) == (at(5), 2)
    assert ([one["tx_id"] for one in seen["payer"]], seen["payee"]) == (["before"], [])
    assert ([one["tx_id"] for one in later["payee"]], later["payer"]) == (["after"], [])
    assert (later["past_has_changed"], later["analyses"], found["decisions"]) == (False, [], [])

    service.send(body(0.1, "late", payer=2, payee=4, minute=2))
    asked = {"moment": "arrival"}
    assert service.ask("sender", "POST", "/v1/transactions/t-1/analyses", json=asked).status_code == 201
    later = service.read("reviewer", f"/v1/cases/{case}")["later"]
    assert later["past_has_changed"]
    assert [one["tx_id"] for one in later["payee"]] == ["after", "late"]
    assert [one["graph_seq"] for one in later["analyses"]] == [4]


def test_a_blind_case_says_nothing_of_its_score_until_somebody_decides(blind: Service) -> None:
    case = blind.send(body(0.6))["analysis_id"]
    analyses = "/v1/transactions/t-1/analyses"
    blind.send(body(0.1, "t-2", minute=3))
    assert blind.ask("sender", "POST", analyses, json={"moment": "close"}).status_code == 201
    listed = blind.read("reviewer", "/v1/cases")["cases"][0]
    assert (listed["blind"], listed["source"], listed["inclusion_probability"]) == (True, None, None)
    sheet = blind.read("reviewer", f"/v1/cases/{case}")
    assert sheet["case"] == listed
    assert (sheet["analysis"]["result"], sheet["analysis"]["context"]["events"]) == (None, 0)
    assert [one["result"] for one in sheet["later"]["analyses"]] == [None]
    told = blind.read("reader", "/v1/transactions/t-1")
    assert [one["result"] for one in told["analyses"]] == [None, None]
    assert blind.read("reader", "/v1/accounts/11/A-1")["risk"]["withheld"] == 2

    assert decide(blind, case).status_code == 201
    sheet = blind.read("reviewer", f"/v1/cases/{case}")
    assert (sheet["case"]["source"], sheet["case"]["inclusion_probability"]) == ("score", 1)
    assert sheet["analysis"]["result"]["probability"] == 0.6
    assert sheet["later"]["analyses"][0]["result"]["probability"] == pytest.approx(0.61)
    assert [one["score_visible"] for one in sheet["decisions"]] == [False]
    assert blind.read("reader", "/v1/transactions/t-1")["analyses"][1]["result"]["explanation"]
    assert blind.read("reader", "/v1/accounts/11/A-1")["risk"]["withheld"] == 1


def test_a_decision_carries_the_name_of_the_token_and_can_be_corrected(service: Service) -> None:
    case = service.send(body(0.6))["analysis_id"]
    first = decide(service, case)
    expected = {
        "version": 1,
        "reviewer": "reviewer",
        "verdict": "licit",
        "reason": "It is a salary",
        "score_visible": True,
        "decided_at": at(60),
    }
    assert (first.status_code, first.json()) == (201, expected)
    again = decide(service, case)
    assert (again.status_code, again.json()) == (200, expected)
    second = decide(service, case, who="another", expected_version=1, verdict="illicit")
    assert (second.status_code, second.json()["version"], second.json()["reviewer"]) == (201, 2, "another")
    found = service.read("reviewer", f"/v1/cases/{case}")
    assert [one["verdict"] for one in found["decisions"]] == ["licit", "illicit"]
    assert (found["case"]["version"], found["case"]["verdict"], found["case"]["state"]) == (
        2,
        "illicit",
        "decided",
    )


def test_a_decision_that_cannot_enter_is_explained(service: Service) -> None:
    case = service.send(body(0.6))["analysis_id"]
    assert decide(service, case, key=None).status_code == 400
    assert decide(service, case, key="").status_code == 422
    assert decide(service, case, key="k" * 201).status_code == 422
    assert decide(service, case, reviewer="somebody else").status_code == 422
    assert decide(service, 99).status_code == 404
    assert decide(service, case).status_code == 201
    late = decide(service, case, key="key-2")
    assert (late.status_code, late.json()["current_version"]) == (409, 1)
    reused = decide(service, case, expected_version=1, verdict="illicit")
    assert reused.status_code == 422
    assert "Idempotency-Key" in reused.json()["detail"]
    assert service.read("reviewer", f"/v1/cases/{case}")["case"]["version"] == 1
    assert service.ask("reviewer", "GET", "/v1/cases/99").status_code == 404


def test_an_operation_is_named_although_its_effect_is_not_listed(store: Store) -> None:
    """Another way of explaining may list the largest effects only."""
    with store.writing() as connection:
        earlier = stored(connection, "t-1", 0, 1, 2)
        found = Explanation(
            method="the largest",
            model_version="toy-1",
            probability=0.6,
            without_history=0.1,
            candidates=1,
            events=(),
            columns=(),
            counterfactual=(earlier.seq,),
            fidelity=None,
            stability=None,
        )
        assert ShownExplanation.of(connection, found).counterfactual == ("t-1",)
