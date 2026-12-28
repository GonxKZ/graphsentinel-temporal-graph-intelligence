"""Configuration comes from TOML files, and what is wrong with one is said by name."""

from pathlib import Path

import pytest

from graphsentinel.contracts.timing import Moment, Strict, Timing
from graphsentinel.settings import SettingsError, data_root, read


class Outer(Strict):
    timing: Timing
    seeds: tuple[int, ...]


def written(folder: Path, text: str) -> Path:
    path = folder / "settings.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_a_file_becomes_a_validated_value(tmp_path: Path) -> None:
    path = written(tmp_path, 'seeds = [0, 1]\ntiming = { moment = "close", delay = 720 }\n')
    assert read(path, Outer) == Outer(seeds=(0, 1), timing=Timing(moment=Moment.CLOSE, delay=720))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("snapshoot = 60\n", r"settings\.toml: snapshoot: "),
        ("snapshot = 0\n", r"settings\.toml: snapshot: "),
        ("snapshot = \n", r"settings\.toml: .*line 1"),
    ],
)
def test_what_is_wrong_is_named(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(SettingsError, match=message):
        read(written(tmp_path, text), Timing)


def test_a_nested_field_is_named_with_its_path(tmp_path: Path) -> None:
    path = written(tmp_path, "seeds = [0, 'one']\ntiming = { dellay = 5 }\n")
    with pytest.raises(SettingsError) as failure:
        read(path, Outer)
    assert "timing.dellay: " in str(failure.value)
    assert "seeds.1: " in str(failure.value)


def test_a_file_that_is_not_there_is_named(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match=r"nothing\.toml"):
        read(tmp_path / "nothing.toml", Timing)


def test_the_data_folder_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path))
    assert data_root() == tmp_path
    monkeypatch.setenv("GRAPHSENTINEL_DATA", "")  # what Compose passes when the variable is not set
    assert data_root() == Path("data")
    monkeypatch.delenv("GRAPHSENTINEL_DATA")
    assert data_root() == Path("data")


@pytest.mark.parametrize("content", [b"name = '\xff'", b"name = " + b"[" * 100_000])
def test_a_file_made_to_break_the_reader_is_named_too(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "settings.toml"
    path.write_bytes(content)
    with pytest.raises(SettingsError, match=r"settings\.toml: "):
        read(path, Timing)
