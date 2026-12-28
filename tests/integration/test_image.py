"""The image as Compose runs it: what its demonstration answers, who runs it and what it can touch."""

import json
import re
import subprocess
from collections.abc import Iterator

import pytest

from tests.support.repository import ROOT, git

pytestmark = pytest.mark.docker

# 192.0.2.1 belongs to nobody (RFC 5737). With a network it would time out; without one, it is unreachable.
PROBE = r"""
import json, os, pathlib, shutil, socket

def attempt(action):
    try:
        action()
    except OSError as error:
        return error.strerror or str(error)
    return "done"

status = dict(line.split(":\t") for line in pathlib.Path("/proc/self/status").read_text().splitlines())
places = ["/", "/app", "/opt/python", str(pathlib.Path.home())]
print(json.dumps({
    "root": 0 in (os.getuid(), os.getgid()),
    "capabilities": int(status["CapEff"], 16),
    "can gain privileges": status["NoNewPrivs"].strip() != "1",
    "write": sorted({attempt(lambda: open(f"{place}/new", "w")) for place in places}),
    "network": attempt(lambda: socket.create_connection(("192.0.2.1", 443), timeout=3)),
    "shell": shutil.which("sh"),
}))
"""


def compose(*arguments: str) -> subprocess.CompletedProcess[str]:
    program = ["docker", "compose", "--project-name", "graphsentinel-tests", *arguments]
    return subprocess.run(program, cwd=ROOT, capture_output=True, text=True, check=False)


@pytest.fixture(scope="module", autouse=True)
def image() -> Iterator[None]:
    built = compose("build")
    assert built.returncode == 0, built.stderr
    yield
    compose("down", "--volumes")


def test_its_demonstration_ends_well() -> None:
    done = compose("up", "--no-log-prefix", "--exit-code-from", "demo")
    assert done.returncode == 0, done.stderr
    assert "The strongest alert" in done.stdout


def test_it_can_touch_nothing() -> None:
    done = compose("run", "--rm", "--entrypoint", "python", "demo", "-c", PROBE)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "root": False,
        "capabilities": 0,
        "can gain privileges": False,
        "write": ["Read-only file system"],
        "network": "Network is unreachable",
        "shell": None,
    }


def test_it_brings_a_safe_sqlite_and_no_pytorch() -> None:
    done = compose("run", "--rm", "demo", "doctor")
    assert done.returncode == 0, done.stdout
    assert "The networks are missing" in done.stdout
    assert re.search(r"fastapi \d", done.stdout)


def test_it_knows_its_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    commit = git("rev-parse", "HEAD").stdout.strip()
    monkeypatch.setenv("GRAPHSENTINEL_COMMIT", commit)
    assert compose("build").returncode == 0
    assert f"commit {commit}" in compose("run", "--rm", "demo", "doctor").stdout
