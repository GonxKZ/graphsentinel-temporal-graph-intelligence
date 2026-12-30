"""The service in its container, started as its manual says: somebody kills it, and nothing is missing."""

import json
import os
import subprocess
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from secrets import token_hex
from threading import Barrier, Thread
from typing import Any

import httpx
import pytest

from graphsentinel.data.sources.synthetic_events import SEED
from graphsentinel.data.synthetic import DAY, START, raw_operations, synthetic_events
from graphsentinel.store.importing import as_sent
from tests.integration.test_image import PROBE
from tests.support.repository import ROOT

pytestmark = pytest.mark.docker

STORE = "/data/store/service.sqlite3"
RELEASE = "/data/releases/synthetic"
CROWD = 40  # the threads that the requests have. With four cores, fewer could fit under the limit


class Composed:
    """A project of its own, with its own secrets. Each method gives one order of the manual."""

    def __init__(self, secrets: Path) -> None:
        self.secrets, self.tokens = secrets, dict[str, str]()
        self.settings = ROOT / "config" / "service.toml"

    def order(self, *arguments: str) -> str:
        program = ["docker", "compose", "--project-name", "graphsentinel-tests-service", *arguments]
        places = {"GRAPHSENTINEL_SECRETS": self.secrets, "GRAPHSENTINEL_CONFIG": self.settings}
        environment = {**os.environ, **places, "GRAPHSENTINEL_PORT": "0"}
        done = subprocess.run(program, cwd=ROOT, env=environment, capture_output=True, text=True, check=False)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()

    def create_token(self, permission: str) -> None:
        mine = ("--user", f"{os.getuid()}:{os.getgid()}", "--volume", f"{self.secrets}:/secrets")
        create = (
            "tokens",
            "create",
            "/secrets/tokens.toml",
            "--name",
            permission,
            "--permission",
            permission,
        )
        self.tokens[permission] = self.order("run", "--rm", *mine, "demo", *create)

    def start(self, *options: str) -> None:
        self.order("up", "--detach", "--wait", *options, "service")

    def client(self, permission: str) -> httpx.Client:
        address = self.order("port", "service", "8000")  # it changes each time that the service starts
        headers = {"Authorization": f"Bearer {self.tokens[permission]}"}
        return httpx.Client(base_url=f"http://{address}", headers=headers, timeout=60)


@pytest.fixture(scope="module")
def composed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Composed]:
    composed = Composed(tmp_path_factory.mktemp("secrets"))
    for name in ("audit.key", "session.key"):
        (composed.secrets / name).write_text(token_hex(32))
    composed.order("build", "demo")
    try:
        for permission in ("ingest", "review"):
            composed.create_token(permission)
        composed.order("run", "--rm", "service", "demo", "--release", RELEASE)
        history = ("--release", RELEASE, "--data", "synthetic_events", "--until", "2023-11-21")
        composed.order("run", "--rm", "service", "store", "import", STORE, *history)
        composed.start()
        yield composed
    finally:
        composed.order("--profile", "service", "down", "--volumes")


def operations() -> Iterator[dict[str, Any]]:
    """Give the synthetic operations that the released model has not seen, as somebody would send them."""
    data = synthetic_events(SEED)
    batch = raw_operations(data, data.log.between(START + 7 * DAY, START + 10 * DAY))
    return (one.model_dump(mode="json") for one in as_sent(batch))


def test_nothing_is_missing_after_somebody_kills_it(composed: Composed) -> None:
    new, confirmed, unanswered = operations(), list[tuple[dict[str, Any], dict[str, Any]]](), list[Any]()

    def send(client: httpx.Client) -> None:
        operation = next(new)
        unanswered.append(operation)
        answer = client.post("/v1/transactions", json=operation)
        assert answer.status_code == 201, answer.text
        confirmed.append((operation, answer.json()))
        unanswered.pop()

    def send_until_it_dies() -> None:
        with composed.client("ingest") as client, suppress(httpx.TransportError):
            while True:
                send(client)

    with composed.client("ingest") as sender, composed.client("review") as reviewer:
        while not (cases := reviewer.get("/v1/cases").json()["cases"]):
            send(sender)
        reviews = f"/v1/cases/{cases[0]['analysis_id']}/reviews"
        decision = {"expected_version": 0, "verdict": "illicit", "reason": "Its money was already moving"}
        assert reviewer.post(reviews, json=decision, headers={"Idempotency-Key": "k"}).status_code == 201

    before, thread = len(confirmed), Thread(target=send_until_it_dies)
    thread.start()
    while len(confirmed) < before + 30:
        assert thread.is_alive()
        time.sleep(0.01)
    composed.order("kill", "service")
    thread.join()
    composed.start()

    with composed.client("ingest") as sender, composed.client("review") as reviewer:
        for operation, analysis in confirmed:
            again = sender.post("/v1/transactions", json=operation)
            assert (again.status_code, again.json()) == (200, analysis)
        for operation in unanswered:
            assert sender.post("/v1/transactions", json=operation).status_code in {200, 201}
        repeated = reviewer.post(reviews, json=decision, headers={"Idempotency-Key": "k"})
        assert (repeated.status_code, repeated.json()["version"]) == (200, 1)
    told = composed.order("exec", "-T", "service", "graphsentinel", "store", "verify", STORE)
    assert "Decisions, as they were sealed: 1." in told


def test_it_attends_as_many_at_once_as_it_can(composed: Composed) -> None:
    """XGBoost would keep a team of threads for each one, and a container can only have so many."""
    one, ready = next(operations()), Barrier(CROWD)

    def send(number: int) -> int:
        ready.wait()
        return client.post("/v1/transactions", json={**one, "tx_id": f"at-once-{number}"}).status_code

    with composed.client("ingest") as client, ThreadPoolExecutor(CROWD) as senders:
        assert list(senders.map(send, range(CROWD))) == [201] * CROWD
    order = ["docker", "inspect", "--format", "{{.RestartCount}}", composed.order("ps", "--quiet", "service")]
    assert subprocess.run(order, capture_output=True, text=True, check=True).stdout.strip() == "0"


def test_it_can_only_write_where_its_data_are(composed: Composed) -> None:
    found = json.loads(composed.order("exec", "-T", "service", "python", "-c", PROBE))
    assert found | {"network": None} == {
        "root": False,
        "capabilities": 0,
        "can gain privileges": False,
        "write": ["Read-only file system"],
        "network": None,  # it has one, to be asked
        "shell": None,
    }


def test_its_log_tells_each_request_and_no_account(composed: Composed) -> None:
    lines = [json.loads(line) for line in composed.order("logs", "--no-log-prefix", "service").splitlines()]
    assert {"/v1/transactions", "/readyz"} <= {line.get("route") for line in lines}
    assert "S00" not in json.dumps(lines)  # every account of these operations begins like that


def test_a_copy_that_was_kept_outside_can_take_its_place(composed: Composed, tmp_path: Path) -> None:
    *_, kept, lost = operations()  # the first ones have been sent already
    copy, folder = tmp_path / "monday.sqlite3", "/data/copies"

    def send(operation: dict[str, Any]) -> httpx.Response:
        with composed.client("ingest") as client:
            return client.post("/v1/transactions", json=operation)

    before = send(kept)
    composed.order(
        "exec", "-T", "service", "graphsentinel", "store", "backup", STORE, f"{folder}/{copy.name}"
    )
    composed.order("cp", f"service:{folder}/{copy.name}", str(copy))
    assert send(lost).status_code == 201

    composed.order("stop", "service")
    composed.order("cp", "--archive", str(copy), f"service:/data/store/{copy.name}")
    settings = composed.settings.read_text(encoding="utf-8")
    composed.settings = tmp_path / "service.toml"
    composed.settings.write_text(settings.replace(STORE, f"/data/store/{copy.name}"), encoding="utf-8")
    composed.start("--force-recreate")
    after = send(kept)
    assert (after.status_code, after.json()) == (200, before.json())
    assert send(lost).status_code == 201  # it arrived after the copy was made


def test_a_token_opens_nothing_once_it_is_out_of_the_list(composed: Composed, tmp_path: Path) -> None:
    file, new = composed.secrets / "tokens.toml", tmp_path / "tokens.toml"
    first, *others = file.read_text(encoding="utf-8").split("\n[[tokens]]\n")
    kept = [one for one in others if 'name = "ingest"' not in one]
    new.write_text("\n[[tokens]]\n".join([first, *kept]), encoding="utf-8")
    new.replace(file)  # as an editor does: it is another file with the same name
    composed.order("restart", "service")
    composed.start()
    with composed.client("ingest") as sender, composed.client("review") as reviewer:
        assert sender.post("/v1/transactions", json=next(operations())).status_code == 401
        assert reviewer.get("/v1/cases").status_code == 200
