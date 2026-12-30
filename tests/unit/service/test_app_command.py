"""`graphsentinel serve` as a process: what it needs, what it writes and how it ends."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from graphsentinel.cli import main
from graphsentinel.data.synthetic import synthetic_events
from tests.support.releases import released
from tests.unit.service.serving import body

SETTINGS = """
store = "store/service.sqlite3"
arrival = "release"
audit_key_id = "test"
port = 0

[secrets]
tokens = "tokens.toml"
audit_key = "a.key"
session_key = "a.key"
"""
PROGRAM = Path(sys.executable).with_name("graphsentinel")


def test_it_serves_until_it_is_told_to_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    released(synthetic_events(0, events=3000).log, Path("release"))
    Path("service.toml").write_text(SETTINGS)
    Path("a.key").write_text("ab" * 32)
    for permission in ("ingest", "read"):
        assert (
            main(["tokens", "create", "tokens.toml", "--name", permission, "--permission", permission]) == 0
        )
    sender, reader = capsys.readouterr().out.split()

    log, limit = tmp_path / "log.jsonl", time.monotonic() + 120
    with log.open("wb") as output:
        process = subprocess.Popen(
            [PROGRAM, "serve", "--config", "service.toml"], stdout=output, stderr=output
        )
    try:
        while not (found := re.search(r"running on (http://[\d.:]+)", log.read_text())):
            assert process.poll() is None, log.read_text()
            assert time.monotonic() < limit, "it does not start"
            time.sleep(0.05)
        with httpx.Client(base_url=found[1], timeout=60) as client:
            headers = {"Authorization": f"Bearer {sender}"}
            answer = client.post("/v1/transactions", json=body(0.5), headers=headers)
            assert answer.status_code == 201, answer.text
            headers = {"Authorization": f"Bearer {reader}"}
            answer = client.get("/v1/accounts/11/A-1", headers=headers)
            assert answer.status_code == 200, answer.text
            assert "Server" not in answer.headers
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=60) == -signal.SIGTERM
    finally:
        process.kill()
        process.wait()
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    routes = [(one["route"], one["status"], one["token"]) for one in lines if one["message"] == "request"]
    assert routes == [("/v1/transactions", 201, "ingest"), ("/v1/accounts/{bank}/{number}", 200, "read")]
    assert "A-1" not in log.read_text()
    assert sorted(path.name for path in Path("store").iterdir()) == ["service.sqlite3"]  # it was closed


@pytest.mark.parametrize("threads", [None, "3"])
def test_what_is_missing_is_told_in_one_line(
    threads: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", threads or "")
    if threads is None:
        monkeypatch.delenv("OMP_NUM_THREADS")
    (tmp_path / "service.toml").write_text(SETTINGS)
    assert main(["serve", "--config", str(tmp_path / "service.toml")]) == 1
    assert capsys.readouterr().err.startswith("graphsentinel: release/manifest.json cannot be read")
    assert os.environ["OMP_NUM_THREADS"] == (threads or "1")  # those of XGBoost, unless somebody chooses


@pytest.mark.parametrize(
    "order", [["serve", "--config", "x"], ["tokens", "create", "x", "--name", "ana", "--permission", "read"]]
)
def test_without_its_extra_it_says_how_to_add_it(order: list[str], tmp_path: Path) -> None:
    program = """
import sys
sys.modules["fastapi"] = None
from graphsentinel.cli import main
sys.exit(main(sys.argv[1:]))
"""
    done = subprocess.run(
        [sys.executable, "-c", program, *order], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    told = "graphsentinel: The service is missing: `uv sync --inexact --extra service`\n"
    assert (done.returncode, done.stderr) == (1, told)
