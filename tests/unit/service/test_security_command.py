"""`graphsentinel tokens create`: the token is shown once and the file keeps its hash."""

from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.commands.tokens import PERMISSIONS
from graphsentinel.service.security import Permission, read_tokens
from tests.unit.store.samples import WRONG_FOLDERS, wrong_folder


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "tokens.toml"


def create(path: Path, name: str, *permissions: str) -> int:
    asked = [word for one in permissions for word in ("--permission", one)]
    return main(["tokens", "create", str(path), "--name", name, *asked])


def test_the_command_offers_every_permission() -> None:
    assert set(PERMISSIONS) == set(Permission)


def test_a_token_is_shown_once_and_only_its_hash_is_kept(
    path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secrets = list[str]()
    for name, permissions in (("bank", ["ingest"]), ("ana", ["read", "review"])):
        assert create(path, name, *permissions) == 0
        secrets += capsys.readouterr().out.split()
    assert len(set(secrets)) == 2
    tokens = read_tokens(path)
    assert [token.name for token in tokens.tokens] == ["bank", "ana"]
    assert [tokens.owner(secret) for secret in secrets] == list(tokens.tokens)
    assert tokens.tokens[1].permissions == {Permission.READ, Permission.REVIEW}
    assert all(len(secret) >= 43 and secret not in path.read_text() for secret in secrets)  # 256 bits


@pytest.mark.parametrize(
    ("name", "permissions", "reason"),
    [
        ("bank", ["read"], "two tokens have the same name"),
        ("both", ["ingest", "review"], "nobody can have both"),
        ("Two words", ["read"], "should match pattern"),
        ('x"\nsha256 = "', ["read"], "should match pattern"),
    ],
)
def test_a_wrong_token_leaves_the_list_as_it_was(
    name: str, permissions: list[str], reason: str, path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    create(path, "bank", "ingest")
    before = path.read_text()
    capsys.readouterr()
    assert create(path, name, *permissions) == 1
    told = capsys.readouterr()
    assert reason in told.err
    assert "Value error" not in told.err
    assert (told.out, path.read_text()) == ("", before)


@pytest.mark.parametrize("folder", ["nothing", *WRONG_FOLDERS])
def test_a_list_that_cannot_be_written_is_told_in_one_line(
    folder: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    place = tmp_path / folder if folder == "nothing" else wrong_folder(tmp_path, folder)
    path = place / "tokens.toml"
    assert create(path, "bank", "ingest") == 1
    told = capsys.readouterr()
    assert told.err.startswith(f"graphsentinel: {path}: ")
    assert (told.out, told.err.count("\n")) == ("", 1)


def test_what_somebody_wrote_in_the_list_stays(path: Path) -> None:
    path.write_text("# Ask Ana before you add anybody")
    assert create(path, "bank", "ingest") == 0
    assert path.read_text().startswith("# Ask Ana before you add anybody\n")
