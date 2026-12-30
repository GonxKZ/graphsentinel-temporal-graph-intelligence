"""A model whose answers can be worked out by hand, and a service that listens with it on a free port."""

import threading
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Final

import httpx
import uvicorn
from fastapi import FastAPI

from graphsentinel.contracts.events import Operation
from graphsentinel.contracts.history import HistoryView
from graphsentinel.contracts.releases import Assessment, ReleaseManifest
from graphsentinel.graph.columns import HistoryColumns
from graphsentinel.service.analysis import Analyst
from graphsentinel.service.app import build
from graphsentinel.service.security import Permission, Token, Tokens, digest
from graphsentinel.store.operations import MINUTE, RawOperation, instant
from graphsentinel.store.schema import Store
from tests.unit.store.samples import NOW, account, manifest, told

KEY: Final = b"k" * 32
PERMISSIONS: Final = {
    "sender": {Permission.INGEST},
    "reader": {Permission.READ},
    "reviewer": {Permission.REVIEW},
    "another": {Permission.REVIEW, Permission.READ},
}
TOKENS: Final = Tokens(
    tokens=tuple(
        Token(name=name, sha256=digest(f"token-of-{name}"), permissions=frozenset(permissions))
        for name, permissions in PERMISSIONS.items()
    )
)


@dataclass
class Clock:
    """The one of the service. An hour later than the first operation of a test."""

    now: int = NOW + 60 * MINUTE

    def __call__(self) -> int:
        return self.now


@dataclass
class Toy:
    """It answers the dollars of the operation, plus a hundredth for each earlier one of its accounts."""

    manifest: ReleaseManifest
    fails: bool = False
    asked: int = 0  # how many times
    # What it says without a reason, by the cents of the operation.
    capricious: dict[int, float] = field(default_factory=dict[int, float])

    def assess(self, operation: Operation, view: HistoryView) -> Assessment:
        self.asked += 1
        if self.fails:
            raise MemoryError(f"no room for account {operation.payer}")
        ends = operation.payer, operation.payee
        seen = {one.event for end in ends for one in view.recent(end, 100)}
        probability = min(max(operation.usd_cents, 0) / 100 + len(seen) / 100, 1)
        probability = self.capricious.get(operation.usd_cents, probability)
        columns = HistoryColumns()
        return Assessment(
            probability=probability,
            interval=(probability, probability),
            logits=(probability,),
            inputs=dict(zip(columns.names, columns.row(operation, view), strict=True)),
            warnings=() if seen else ("no_history",),
        )

    def contributions(self, operation: Operation, view: HistoryView) -> Mapping[str, float]:
        return {"usd": operation.usd_cents / 100, "history": self.assess(operation, view).probability}


def toy(**changes: object) -> Toy:
    """Release one. The changes are fields of its manifest."""
    return Toy(manifest(**{"model_version": "toy-1", **changes}))


def body(
    probability: float, tx_id: str = "t-1", payer: int = 1, payee: int = 2, minute: int = 0
) -> dict[str, object]:
    """Return an operation that the toy scores like that if its accounts have no history."""
    return told(
        tx_id,
        event_time=instant(NOW + minute * MINUTE).isoformat(),
        payer=account(payer),
        payee=account(payee),
        amount_paid=round(probability * 100),
        currency_paid="Dollar",
    )


def sent(
    probability: float, tx_id: str = "t-1", payer: int = 1, payee: int = 2, minute: int = 0
) -> RawOperation:
    return RawOperation.model_validate(body(probability, tx_id, payer, payee, minute))


def wait_until(done: Callable[[], bool], otherwise: str) -> None:
    """Wait for what another thread has to do."""
    limit = time.monotonic() + 60
    while not done():
        assert time.monotonic() < limit, otherwise
        time.sleep(0.01)


@dataclass
class Service:
    """One that is listening, with what is behind it."""

    client: httpx.Client
    analyst: Analyst
    clock: Clock

    def ask(self, who: str | None, method: str, path: str, **options: Any) -> httpx.Response:
        """Make a request with the token of somebody, or without any."""
        headers = {} if who is None else {"Authorization": f"Bearer token-of-{who}"}
        return self.client.request(method, path, headers=headers | options.pop("headers", {}), **options)

    def send(self, operation: dict[str, object], status: int = 201) -> dict[str, Any]:
        """Send an operation, make sure of what it answers and return the analysis."""
        answer = self.ask("sender", "POST", "/v1/transactions", json=operation)
        assert answer.status_code == status, answer.text
        return answer.json()

    def read(self, who: str, path: str) -> Any:
        answer = self.ask(who, "GET", path)
        assert answer.status_code == 200, answer.text
        return answer.json()


@contextmanager
def serving(store: Store, model: Toy, close: Toy | None = None) -> Generator[Service]:
    clock = Clock()
    analyst = Analyst(store, model, close, KEY, clock)
    with (
        listening(build(analyst, TOKENS, KEY)) as address,
        httpx.Client(base_url=address, timeout=60) as client,
    ):
        yield Service(client, analyst, clock)


@contextmanager
def listening(app: FastAPI) -> Generator[str]:
    """Run Uvicorn in another thread, and return the address."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_config=None, access_log=False))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), "the service has not started"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join()
