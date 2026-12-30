"""The route of the accounts, asked over HTTP."""

import pytest

from tests.unit.service.serving import Service, body
from tests.unit.service.test_transactions import at


def test_an_account_is_told_as_it_was(service: Service) -> None:
    service.send(body(0.2, "t-1", minute=0))
    service.send(body(0.4, "t-2", payer=3, payee=1, minute=20))
    now = service.read("reader", "/v1/accounts/11/A-1")
    assert (now["account"], now["until"]) == ({"bank": 11, "number": "A-1"}, at(61))
    assert now["activity"][0] == {
        "direction": "sent",
        "minutes": 1440,
        "events": 1,
        "usd_cents": 20,
        "counterparties": 1,
    }
    assert [(one["direction"], one["minutes"]) for one in now["activity"]] == [
        ("sent", 1440),
        ("sent", 10080),
        ("received", 1440),
        ("received", 10080),
    ]
    assert (now["risk"]["events"], now["risk"]["withheld"]) == (2, 0)
    assert now["risk"]["interval"][0] <= now["risk"]["risk"] <= now["risk"]["interval"][1]
    assert now["partners"][0] == {
        "account": {"bank": 13, "number": "A-3"},
        "sent": 0,
        "received": 1,
        "last_time": at(20),
    }
    before = service.read("reader", f"/v1/accounts/11/A-1?as_of={at(19)}")
    assert (before["until"], before["risk"]["events"], len(before["partners"])) == (at(20), 1, 1)


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/v1/accounts/11/A-9", 404),
        ("/v1/accounts/12/A-1", 404),
        ("/v1/accounts/11/A%2F1", 404),
        ("/v1/accounts/11/A 1", 422),
        ("/v1/accounts/-1/A-1", 422),
        ("/v1/accounts/99999999999999999999/A-1", 422),
        ("/v1/accounts/11/A-1?as_of=2023-11-14", 422),
        ("/v1/accounts/11/A-1?as_of=2023-11-14T22:13:20", 422),
    ],
)
def test_an_account_that_nobody_knows_is_not_invented(path: str, status: int, service: Service) -> None:
    service.send(body(0.2))
    assert service.ask("reader", "GET", path).status_code == status
