"""What surrounds every request, what the service checks before it listens and what it leaves in its log."""

import itertools
import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry import trace

from graphsentinel.contracts.releases import ReviewPolicy
from graphsentinel.contracts.timing import Moment, Timing
from graphsentinel.data.synthetic import synthetic_events
from graphsentinel.errors import UserError
from graphsentinel.releases import MANIFEST, write_release
from graphsentinel.service.analysis import Analyst
from graphsentinel.service.app import BODY_LIMIT, ServiceSettings, open_service
from graphsentinel.service.logs import JsonLines
from graphsentinel.settings import SettingsError, read
from graphsentinel.store.schema import Store
from tests.support.releases import description, trained_members
from tests.unit.service.serving import Service, body, listening, serving, toy

CONFIG = """
store = "{folder}/store/service.sqlite3"
arrival = "{folder}/release"
audit_key_id = "test"

[secrets]
tokens = "{folder}/tokens.toml"
audit_key = "{folder}/audit.key"
session_key = "{folder}/session.key"
"""


@pytest.fixture(scope="module")
def release(tmp_path_factory: pytest.TempPathFactory) -> Path:
    log = synthetic_events(0, events=3000).log
    folder = tmp_path_factory.mktemp("app") / "release"
    write_release(folder, trained_members(log, seeds=1), description(log, seeds=(0,)))
    return folder


@pytest.fixture
def folder(tmp_path: Path, release: Path) -> Path:
    """Everything that a service needs to start."""
    (tmp_path / "release").symlink_to(release)
    (tmp_path / "tokens.toml").write_text("")
    for name in ("audit", "session"):
        (tmp_path / f"{name}.key").write_text("ab" * 32)
    (tmp_path / "service.toml").write_text(CONFIG.format(folder=tmp_path))
    return tmp_path


def written(caplog: pytest.LogCaptureFixture, message: str) -> list[dict[str, Any]]:
    """Return the lines of the log with that message, as the process writes them."""
    lines = (json.loads(JsonLines().format(record)) for record in caplog.records)
    return [line for line in lines if line["message"] == message]


def settings(folder: Path, old: str = "", new: str = "") -> ServiceSettings:
    path = folder / "service.toml"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1) if old else text)
    return read(path, ServiceSettings)


def test_it_starts_with_a_real_release(folder: Path) -> None:
    with listening(open_service(settings(folder))) as address:
        assert httpx.get(f"{address}/readyz").json() == {"status": "ready"}
        assert httpx.get(f"{address}/healthz").json() == {"status": "alive"}
    assert (folder / "store" / "service.sqlite3").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ('audit_key_id = "test"', 'audit_key_id = "other"', "draws its audits with the key 'test'"),
        ("/tokens.toml", "/nothing.toml", "nothing.toml"),
        ("/audit.key", "/nothing.key", "nothing.key"),
        ("/session.key", "/nothing.key", "nothing.key"),
        ("/release", "/nothing", "nothing"),
        ("/store/service.sqlite3", "/audit.key/service.sqlite3", "audit.key"),  # it goes through a file
        (
            'audit_key_id = "test"',
            'audit_key_id = "test"\nclose = "{folder}/release"',
            "does not score at close",
        ),
    ],
)
def test_it_does_not_start_if_something_does_not_match(old: str, new: str, reason: str, folder: Path) -> None:
    with pytest.raises(UserError, match=reason):
        open_service(settings(folder, old, new.format(folder=folder)))


def test_it_does_not_start_with_a_model_that_somebody_has_changed(folder: Path, release: Path) -> None:
    changed = folder / "changed"
    for path in sorted(release.rglob("*")):
        if path.is_file():
            copy = changed / path.relative_to(release)
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(path.read_bytes() + (b"" if path.name.startswith(MANIFEST[:8]) else b" "))
    with pytest.raises(UserError, match="does not match its manifest"):
        open_service(settings(folder, "/release", "/changed"))
    assert not (folder / "store").exists()


def test_it_does_not_start_with_a_sqlite_that_can_corrupt_its_file(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 46, 1))
    with pytest.raises(UserError, match="can corrupt a database"):
        open_service(settings(folder))


@pytest.mark.parametrize(("old", "new"), [("audit_key_id", "audit_key"), ("/store/service.sqlite3", "\0")])
def test_wrong_settings_are_named(old: str, new: str, folder: Path) -> None:
    with pytest.raises(SettingsError, match=r"service\.toml"):
        settings(folder, old, new)


def test_the_model_at_close_draws_with_the_same_key(folder: Path) -> None:
    log = synthetic_events(0, events=3000).log
    members, timing = trained_members(log, seeds=1), Timing(moment=Moment.CLOSE, delay=60)
    for key in ("another", "test"):
        policy = ReviewPolicy(
            version="1", threshold=0.1, audit_probability=0, blind_probability=0, audit_key_id=key
        )
        told = description(log, seeds=(0,), model_version=f"close-{key}", timing=timing, policy=policy)
        write_release(folder / key, members, told)
    line = 'audit_key_id = "test"'
    with pytest.raises(UserError, match="close-another draws its audits with the key 'another'"):
        open_service(settings(folder, line, f'{line}\nclose = "{folder}/another"'))
    with listening(open_service(settings(folder, "/another", "/test"))) as address:
        assert httpx.get(f"{address}/readyz").json() == {"status": "ready"}


def test_it_does_not_start_if_somebody_makes_the_audit_key_again(folder: Path) -> None:
    """The draws that have been made could not be repeated, and nothing else would tell."""
    key = folder / "audit.key"
    right = key.read_text()
    for text, reason in ((right, None), ("cd" * 32, "another key"), (right, None)):
        key.write_text(text)
        if reason is None:
            with listening(open_service(settings(folder))) as address:
                assert httpx.get(f"{address}/readyz").json() == {"status": "ready"}
        else:
            with pytest.raises(UserError, match=reason):
                open_service(settings(folder))


def test_what_does_not_exist_is_told_like_any_other_problem(service: Service) -> None:
    for method, path, status in (
        ("GET", "/v2", 404),
        ("GET", "/docs", 404),
        ("GET", "/redoc", 404),
        ("GET", "/v1/cases/", 404),
        ("DELETE", "/v1/transactions", 405),
    ):
        answer = service.ask("reader", method, path)
        assert (answer.status_code, answer.json()["status"]) == (status, status)
        assert answer.headers["Content-Type"] == "application/problem+json"
        assert (answer.headers["Cache-Control"], answer.headers["X-Content-Type-Options"]) == (
            "no-store",
            "nosniff",
        )


def test_a_body_has_a_limit(service: Service) -> None:
    def parts(size: int) -> Iterator[bytes]:  # nobody declares its length
        for _ in range(0, size, 1024):
            yield b" " * 1024

    def send(content: bytes | Iterator[bytes]) -> httpx.Response:
        headers = {"Content-Type": "application/json"}
        return service.ask("sender", "POST", "/v1/transactions", content=content, headers=headers)

    whole = json.dumps(body(0.2)).encode()
    assert send(whole + b" " * (BODY_LIMIT - len(whole))).status_code == 201
    for content in (b" " * (BODY_LIMIT + 1), parts(BODY_LIMIT + 1024)):
        answer = send(content)
        assert (answer.status_code, answer.json()["status"]) == (413, 413)
    assert send(b"[" * BODY_LIMIT).status_code in {400, 422}  # nothing that nests like that is read


def test_what_fails_inside_is_told_without_its_message(
    store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*_: object) -> None:
        raise RuntimeError("the account A-1 is not there")

    monkeypatch.setattr(Analyst, "account", fail)
    with serving(store, toy()) as service:
        answer = service.ask("reader", "GET", "/v1/accounts/11/A-1")
        assert answer.status_code == 500
        assert answer.headers["X-Request-Id"] in answer.json()["detail"]
        assert service.ask("reader", "GET", "/healthz").status_code == 200
    lines = [json.loads(JsonLines().format(record)) for record in caplog.records]
    (failed,) = (line for line in lines if line["message"] == "a request has failed")
    assert (failed["error"], failed["request"]) == ("RuntimeError", answer.headers["X-Request-Id"])
    assert failed["at"][-1].startswith("test_app.py")
    assert "A-1" not in json.dumps(lines) + answer.text


def test_the_log_says_who_asked_for_what_and_nothing_of_what_was_told(
    store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    """Each line is written after its answer, so they are read when the service has stopped."""
    caplog.set_level(logging.INFO)
    operation = {**body(0.6), "amount_paid": 987654321, "event_time": "2023-11-14T22:13:30Z"}
    decision = {"expected_version": 0, "verdict": "licit", "reason": "They sold a house"}
    with serving(store, toy()) as service:
        case = service.send(operation)["analysis_id"]
        service.ask("sender", "POST", "/v1/transactions", json={**operation, "amount_paid": "987654321"})
        service.read("reader", "/v1/accounts/11/A-1?as_of=2023-11-14T22:13:30Z")
        service.read("reviewer", f"/v1/cases/{case}")
        path, key = f"/v1/cases/{case}/reviews", {"Idempotency-Key": "k-987"}
        service.ask("reviewer", "POST", path, json=decision, headers=key)
        service.ask("nobody", "GET", "/v1/accounts/11/A-1")
        service.ask(None, "GET", "/v1/accounts-of/A-1")
    others = {"httpx", "uvicorn.access"}  # who asks here, and what pytest wakes up when it listens to it
    written = [JsonLines().format(one) for one in caplog.records if one.name not in others]
    lines = [line for line in map(json.loads, written) if line["message"] == "request"]
    assert [(one["method"], one["route"], one["status"], one["token"]) for one in lines] == [
        ("POST", "/v1/transactions", 201, "sender"),
        ("POST", "/v1/transactions", 422, "sender"),
        ("GET", "/v1/accounts/{bank}/{number}", 200, "reader"),
        ("GET", "/v1/cases/{analysis_id}", 200, "reviewer"),
        ("POST", "/v1/cases/{analysis_id}/reviews", 201, "reviewer"),
        ("GET", "/v1/accounts/{bank}/{number}", 401, None),
        ("GET", None, 404, None),
    ]
    assert [one["operation"] for one in lines] == [1, *[None] * 6]
    assert len({one["request"] for one in lines}) == len(lines)
    assert all(one["milliseconds"] > 0 and one["level"] == "info" for one in lines)
    for secret in ("A-1", "A-2", "t-1", "98765", "house", "token-of", "k-987", "22:13:30"):
        assert secret not in "\n".join(written)


def test_the_log_has_the_number_of_what_was_kept_and_of_what_was_analysed_again(
    store: Store, caplog: pytest.LogCaptureFixture
) -> None:
    """The store does not say who sent each operation, nor who asked for another analysis of it."""
    caplog.set_level(logging.INFO)
    model = toy()
    with serving(store, model) as service:
        service.send(body(0.2))
        model.fails = True
        service.ask("sender", "POST", "/v1/transactions", json=body(0.2, "t-2"))
        model.fails = False
        for name, moment in (("t-2", "arrival"), ("t-1", "arrival"), ("t-1", "close"), ("t-9", "arrival")):
            service.ask("sender", "POST", f"/v1/transactions/{name}/analyses", json={"moment": moment})
        service.ask("sender", "POST", "/v1/transactions", json=body(0.3))  # it has the identifier of another
    assert [(one["status"], one["operation"]) for one in written(caplog, "request")] == [
        (201, 1),
        (503, 2),
        (201, 2),
        (200, 1),
        (409, 1),
        (404, None),
        (409, None),
    ]


def test_a_locked_file_is_worth_another_try(store: Store, caplog: pytest.LogCaptureFixture) -> None:
    decision = {"expected_version": 0, "verdict": "licit", "reason": "It is a salary"}

    def attempt() -> list[httpx.Response]:
        return [
            service.ask("sender", "POST", "/v1/transactions", json=body(0.2, "t-2")),
            service.ask("sender", "POST", "/v1/transactions/t-1/analyses", json={"moment": "arrival"}),
            service.ask("reviewer", "POST", path, json=decision, headers={"Idempotency-Key": "k"}),
        ]

    with serving(store, toy()) as service, closing(sqlite3.connect(store.path)) as another:
        path = f"/v1/cases/{service.send(body(0.6))['analysis_id']}/reviews"
        service.send(body(0.2, "late", minute=-5))
        service.send(body(0.2, "unread", payer=3, payee=4))
        with store.writing() as connection:
            connection.execute("PRAGMA busy_timeout = 20")  # milliseconds, and not ten seconds each time
        another.execute("BEGIN IMMEDIATE")
        for answer in attempt():
            assert (answer.status_code, answer.headers.get("Retry-After")) == (503, "5"), answer.text
            assert answer.json()["status"] == 503
        (unread,) = service.read("reader", "/v1/transactions/unread")["analyses"]
        assert unread["result"]["explanation"] is None  # it cannot be kept, so nobody could read it again
        another.rollback()
        assert [answer.status_code for answer in attempt()] == [201] * 3
        assert service.read("reader", "/v1/transactions/unread")["analyses"][0]["result"]["explanation"]
    assert [one["error"] for one in written(caplog, "a request has failed")] == ["OperationalError"] * 3


def test_nothing_is_kept_by_halves_when_the_disk_is_full(store: Store) -> None:
    def limit(pages: int) -> int:
        """Set the size that the file may reach. SQLite never leaves it under the one that it has."""
        with store.writing() as connection:
            before = connection.execute("PRAGMA max_page_count").fetchone()[0]
            connection.execute(f"PRAGMA max_page_count = {pages}")
        return int(before)

    def attempt(number: int) -> httpx.Response:
        return service.ask("sender", "POST", "/v1/transactions", json=body(0.2, f"t-{number}"))

    with serving(store, toy()) as service:
        room = limit(1)
        attempts = ((number, attempt(number)) for number in itertools.count(1))
        number, answer = next(one for one in attempts if one[1].status_code != 201)
        assert (answer.status_code, answer.headers.get("Retry-After")) == (503, "5"), answer.text
        assert service.ask("reader", "GET", f"/v1/transactions/t-{number}").status_code == 404
        limit(room)
        assert (attempt(number).status_code, attempt(number + 1).json()["graph_seq"]) == (201, number + 1)


def test_a_mistake_in_a_query_is_not_worth_another_try(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object) -> None:
        with store.reading() as connection:
            connection.execute("SELECT nothing FROM tx")

    monkeypatch.setattr(Analyst, "account", fail)
    with serving(store, toy()) as service:
        answer = service.ask("reader", "GET", "/v1/accounts/11/A-1")
        assert (answer.status_code, "Retry-After" in answer.headers) == (500, False)


def test_a_store_that_does_not_answer_is_not_ready(service: Service) -> None:
    service.analyst.store.close()
    answer = service.ask(None, "GET", "/readyz")
    assert (answer.status_code, answer.json()["status"]) == (503, 503)
    assert service.ask(None, "GET", "/healthz").status_code == 200


def test_the_store_is_closed_when_the_service_stops(store: Store) -> None:
    with serving(store, toy()) as service:
        service.send(body(0.2))
    with pytest.raises(sqlite3.ProgrammingError, match="closed"), store.reading():
        pass
    assert not store.path.with_name(f"{store.path.name}-wal").exists()


def test_it_tells_nothing_to_opentelemetry(
    store: Store, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """FastAPI describes each request to whatever is configured, and the path of an account has its number."""

    class Listener(trace.TracerProvider):
        def get_tracer(self, *_: object, **__: object) -> trace.Tracer:
            told.append("a request")
            return trace.NoOpTracer()

    def exchange(address: str) -> tuple[int, int]:
        httpx.get(f"{address}/healthz")
        return len(told), sum(record.name == "fastapi" for record in caplog.records)

    told = list[str]()
    monkeypatch.setattr(trace, "get_tracer_provider", Listener)
    monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    with serving(store, toy()) as service:
        assert exchange(str(service.client.base_url)) == (0, 0)
    with listening(FastAPI()) as address:  # what it does if nobody turns it off
        assert min(exchange(address)) > 0
