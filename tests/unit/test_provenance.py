"""Every number says which code, command and machine made it, and what is not known is never made up."""

import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pytest

from graphsentinel.provenance import Clock, CodeVersion, ProvenanceError, code_version, hardware, packages

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def git(folder: Path, *arguments: str) -> str:
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "core.hooksPath=/dev/null")
    done = subprocess.run(
        ["git", *identity, *arguments], cwd=folder, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """A repository with one commit; the folder returned is the one with the code."""
    folder = tmp_path / "src" / "graphsentinel"
    folder.mkdir(parents=True)
    (folder / "model.py").write_text("LAYERS = 1\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "--message", "first")
    return folder


def test_a_checkout_gives_its_commit(package: Path) -> None:
    assert code_version(package) == CodeVersion(git(package, "rev-parse", "HEAD"), dirty=False)


@pytest.mark.parametrize("name", ["model.py", "new_model.py"])
def test_code_that_is_not_in_the_commit_is_told(package: Path, name: str) -> None:
    (package / name).write_text("LAYERS = 2\n", encoding="utf-8")
    found = code_version(package)
    assert found is not None
    assert found.dirty


def test_the_results_of_a_run_do_not_make_the_next_one_dirty(package: Path) -> None:
    (package.parents[1] / "results.json").write_text("{}", encoding="utf-8")
    assert code_version(package) == CodeVersion(git(package, "rev-parse", "HEAD"), dirty=False)


def test_the_repository_where_it_is_installed_is_not_its_own(
    package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GRAPHSENTINEL_COMMIT", raising=False)
    installed = package.parents[1] / ".venv" / "graphsentinel"
    installed.mkdir(parents=True)
    (installed / "model.py").write_text("LAYERS = 1\n", encoding="utf-8")
    assert code_version(installed) is None


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        (COMMIT, CodeVersion(COMMIT, dirty=False)),
        (f"{COMMIT}-dirty", CodeVersion(COMMIT, dirty=True)),
        ("", None),
    ],
)
def test_outside_git_whoever_built_it_says_the_commit(
    said: str, expected: CodeVersion | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRAPHSENTINEL_COMMIT", said)
    assert code_version(tmp_path) == expected


def test_a_commit_that_is_not_one_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRAPHSENTINEL_COMMIT", "main")
    with pytest.raises(ProvenanceError, match=r"GRAPHSENTINEL_COMMIT .*'main'"):
        code_version(tmp_path)


def test_the_versions_are_the_installed_ones() -> None:
    found = packages()
    assert found["numpy"] == metadata.version("numpy")
    assert found["torch"] == metadata.version("torch")  # it comes from an extra, and it is installed
    assert found["python"] == ".".join(map(str, sys.version_info[:3]))


def test_the_machine_is_described() -> None:
    machine = hardware()
    assert machine.cpu
    assert machine.threads >= 1
    assert machine.memory_gb > 0.5


@pytest.mark.parametrize("hidden", ["", "-1"])
def test_a_hidden_gpu_is_not_reported(hidden: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", hidden)
    assert hardware().gpu is None


def test_a_clock_gives_the_command_and_how_long_it_took(monkeypatch: pytest.MonkeyPatch) -> None:
    private = str(Path.home() / "tables" / "two words.toml")
    monkeypatch.setattr(sys, "argv", ["/opt/venv/bin/graphsentinel", "experiments", "run", private])
    found = Clock.start().stop()
    assert found.command == "graphsentinel experiments run '~/tables/two words.toml'"
    assert found.commit == git(Path(__file__).parent, "rev-parse", "HEAD")
    assert found.seconds >= 0
    assert (datetime.now(UTC) - found.started_at).total_seconds() < 60


def test_a_result_without_a_commit_is_refused_before_working(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("graphsentinel.provenance.code_version", lambda: None)
    with pytest.raises(ProvenanceError, match="GRAPHSENTINEL_COMMIT"):
        Clock.start()
