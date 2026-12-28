"""What is in Git: settings that can be read, links that lead somewhere, and neither data nor models."""

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from tests.support.documents import anchors, broken_links
from tests.support.repository import ROOT, held

GUARD = ROOT / ".github" / "scripts" / "reject_data.py"


@pytest.mark.parametrize("path", sorted(held("*.toml")))
def test_every_toml_can_be_read(path: str) -> None:
    assert tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def test_every_link_of_the_documents_leads_somewhere() -> None:
    documents = {path: (ROOT / path).read_text(encoding="utf-8") for path in held("*.md")}
    assert "README.md" in documents
    assert list(broken_links(documents, held())) == []


@pytest.mark.parametrize(
    "link",
    [
        "[a](missing.md)",
        "[a](../missing.md)",
        "![a](missing.svg)",
        "[a](guide.md#missing)",
        "[a](#missing)",
        "[a](/missing)",
        '<img src="missing.svg" alt="a">',
    ],
)
def test_a_link_that_leads_nowhere_is_found(link: str) -> None:
    documents = {"docs/index.md": f"# Title\n\n{link}\n", "docs/guide.md": "# Guide\n"}
    (found,) = broken_links(documents, {*documents, "docs/drawing.svg"})
    assert found.startswith("docs/index.md: ")


def test_a_link_that_leads_somewhere_is_not_named() -> None:
    text = """# Qué es `esto`

    [a](guide.md) [b](guide.md#cómo-se-usa) [c](../README.md) [d](/docs) [e](#qué-es-esto) ![f](drawing.svg)
    [g](https://example.org/missing) `[h](missing.md)`

```
[i](missing.md)
```
"""
    documents = {"docs/index.md": text, "docs/guide.md": "# Guide\n\n## ¿Cómo se usa?\n", "README.md": ""}
    assert list(broken_links(documents, {*documents, "docs/drawing.svg"})) == []


def test_repeated_headings_are_numbered_as_github_does() -> None:
    assert anchors("# Uso\n## Uso\n## [Otra](x.md) cosa\n") == {"uso", "uso-1", "otra-cosa"}


def guard(folder: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", GUARD], cwd=folder, capture_output=True, text=True, check=False
    )


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Make a repository with one file that nobody would object to."""
    for order in (
        ["init", "--quiet"],
        ["config", "user.name", "Somebody"],
        ["config", "user.email", "somebody@example.org"],
        ["config", "commit.gpgsign", "false"],
        ["config", "core.hooksPath", "/dev/null"],
    ):
        subprocess.run(["git", *order], cwd=tmp_path, check=True)
    commit(tmp_path, "code.py", b"pass\n")
    return tmp_path


def commit(repository: Path, name: str, content: bytes | None) -> None:
    path = repository / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)
    subprocess.run(["git", "add", "--all"], cwd=repository, check=True)
    subprocess.run(["git", "commit", "--quiet", "--message", name], cwd=repository, check=True)


def test_this_repository_holds_neither_data_nor_models() -> None:
    done = guard(ROOT)
    assert done.returncode == 0, done.stdout


def test_code_is_accepted(repository: Path) -> None:
    assert guard(repository).returncode == 0


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("a/weights.safetensors", b"x"),
        ("Elliptic.CSV", b"x"),
        ("trees.ubj", b"pass\n"),  # the same content as the code: Git holds it once
        ("notes.txt", b"x" * (1024 * 1024 + 1)),
    ],
)
def test_data_models_and_large_files_are_rejected_even_if_a_later_commit_removes_them(
    name: str, content: bytes, repository: Path
) -> None:
    commit(repository, name, content)
    commit(repository, name, None)
    done = guard(repository)
    assert done.returncode == 1
    assert name in done.stdout
    assert "code.py" not in done.stdout


def test_without_the_history_it_does_not_say_that_all_is_well(repository: Path, tmp_path: Path) -> None:
    commit(repository, "weights.pt", b"x")
    commit(repository, "weights.pt", None)
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "--quiet", "--depth=1", repository.as_uri(), shallow], check=True)
    assert guard(shallow).returncode == 1
