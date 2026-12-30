"""The process is killed while it writes: what it had confirmed is there, and nothing is left by halves."""

import re
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Thread
from typing import Any

import httpx
import numpy as np
import pytest

from graphsentinel.contracts.releases import ReviewPolicy
from graphsentinel.data.synthetic import synthetic_events
from graphsentinel.releases import write_release
from graphsentinel.service.security import digest
from graphsentinel.store.reviews import seals
from graphsentinel.store.schema import Store
from tests.support.releases import description, trained_members
from tests.unit.service.serving import body

pytestmark = pytest.mark.slow

KILLS = 25
CONFIG = """
store = "service.sqlite3"
arrival = "release"
audit_key_id = "test"
port = 0

[secrets]
tokens = "tokens.toml"
audit_key = "a.key"
session_key = "a.key"
"""
LISTED = """
[[tokens]]
name = "{who}"
sha256 = "{hash}"
permissions = ["{permission}"]
"""


class Sender:
    """Sends one operation after another. If one gets no answer, it is sent again to the next process."""

    who = "sender"

    def __init__(self, number: int) -> None:
        self.number, self.rng = number, np.random.default_rng(number)
        self.confirmed = dict[str, dict[str, Any]]()
        self.waiting: dict[str, object] | None = None

    def work(self, client: httpx.Client) -> None:
        while True:
            self.waiting = self.waiting or self._another()
            answer = client.post("/v1/transactions", json=self.waiting)
            assert answer.status_code in {200, 201}, answer.text
            self.confirmed[str(self.waiting["tx_id"])] = answer.json()
            self.waiting = None

    def _another(self) -> dict[str, object]:
        payer, payee, minute = self.rng.integers(0, (40, 40, 60)).tolist()
        codes = {"currency_paid": "A", "currency_received": "B", "payment_format": "X"}
        return body(0.5, f"t-{self.number}-{len(self.confirmed)}", payer, payee, minute) | codes


class Reviewer:
    """Decides every case, and insists in the same way."""

    who = "reviewer"

    def __init__(self) -> None:
        self.confirmed = dict[int, dict[str, Any]]()
        self.waiting: int | None = None

    def work(self, client: httpx.Client) -> None:
        while True:
            queue = client.get("/v1/cases?state=open&limit=5").json()["cases"]
            for case in [self.waiting] if self.waiting else [one["analysis_id"] for one in queue]:
                self.waiting = case
                decision = {"expected_version": 0, "verdict": "licit", "reason": f"Case {case} is a salary"}
                headers = {"Idempotency-Key": f"case-{case}"}
                answer = client.post(f"/v1/cases/{case}/reviews", json=decision, headers=headers)
                assert answer.status_code in {200, 201}, answer.text
                self.confirmed[case] = answer.json()
                self.waiting = None


def until_it_dies(one: Sender | Reviewer, address: str) -> None:
    headers = {"Authorization": f"Bearer token-of-{one.who}"}
    with (
        httpx.Client(base_url=address, headers=headers, timeout=60) as client,
        suppress(httpx.TransportError),
    ):
        one.work(client)


@contextmanager
def running(folder: Path) -> Generator[tuple[subprocess.Popen[bytes], str]]:
    """Start the service as anybody would, and tell where it listens."""
    program = [Path(sys.executable).with_name("graphsentinel"), "serve", "--config", "service.toml"]
    log, limit = folder / "log.jsonl", time.monotonic() + 120
    with log.open("wb") as output:
        process = subprocess.Popen(program, cwd=folder, stdout=output, stderr=subprocess.STDOUT)
    try:
        while not (found := re.search(r"running on (http://[\d.]+:\d+)", log.read_text())):
            assert process.poll() is None, log.read_text()
            assert time.monotonic() < limit, "it does not start"
            time.sleep(0.05)
        yield process, found[1]
    finally:
        process.kill()
        process.wait()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    log = synthetic_events(0, events=3000).log
    policy = ReviewPolicy(  # it audits half of the operations, so that there is always something to decide
        version="1", threshold=0.1, audit_probability=0.5, blind_probability=0.5, audit_key_id="test"
    )
    told = description(log, seeds=(0,), policy=policy)
    write_release(tmp_path / "release", trained_members(log, seeds=1), told)
    (tmp_path / "service.toml").write_text(CONFIG)
    (tmp_path / "a.key").write_text("ab" * 32)
    tokens = (
        LISTED.format(who=who, hash=digest(f"token-of-{who}"), permission=permission)
        for who, permission in (("sender", "ingest"), ("reviewer", "review"))
    )
    (tmp_path / "tokens.toml").write_text("".join(tokens))
    return tmp_path


def test_nothing_that_was_confirmed_is_lost(folder: Path) -> None:
    rng, senders, reviewer = np.random.default_rng(0), [Sender(number) for number in range(3)], Reviewer()
    clients, unanswered = [*senders, reviewer], {"kept": 0, "not kept": 0}

    def confirmed() -> int:
        return sum(len(one.confirmed) for one in clients)

    for _ in range(KILLS):
        with running(folder) as (process, address):
            goal = confirmed() + int(rng.integers(5, 40))
            threads = [Thread(target=until_it_dies, args=(one, address)) for one in clients]
            for thread in threads:
                thread.start()
            while confirmed() < goal:
                assert all(thread.is_alive() for thread in threads)
                time.sleep(0.001)
            time.sleep(float(rng.random()) / 50)  # anywhere in what comes next
            process.kill()
            for thread in threads:
                thread.join()
        assert any(one.waiting for one in senders), "it was killed while it had nothing to do"
        kept = _look(folder, senders, reviewer)
        for one in senders:
            if one.waiting:
                unanswered["kept" if one.waiting["tx_id"] in kept else "not kept"] += 1
    print(
        f"\n{sum(len(one.confirmed) for one in senders)} operations and {len(reviewer.confirmed)} decisions"
    )
    print(f"were confirmed in {KILLS} processes. Operations without an answer: {unanswered}")


def _look(folder: Path, senders: list[Sender], reviewer: Reviewer) -> set[str]:
    """Check the file as the process has left it, and return the operations that it has."""
    store = Store.open(folder / "service.sqlite3")
    try:
        store.check()
        with store.reading() as connection:
            query = "SELECT tx_id, analysis_id, seq, score FROM tx LEFT JOIN analysis ON tx_seq = seq"
            kept = {row["tx_id"]: tuple(row)[1:] for row in connection.execute(query)}
            query = "SELECT analysis_id, version, reason FROM review_event"
            decided = {row["analysis_id"]: tuple(row)[1:] for row in connection.execute(query)}
            assert len(seals(connection)) == len(decided)
    finally:
        store.close()
    assert not [name for name, (analysis_id, *_) in kept.items() if analysis_id is None]
    for sender in senders:
        for name, told in sender.confirmed.items():
            assert kept[name] == (told["analysis_id"], told["graph_seq"], told["result"]["probability"])
    for case, told in reviewer.confirmed.items():
        assert decided[case] == (told["version"], told["reason"])
    return set(kept)
