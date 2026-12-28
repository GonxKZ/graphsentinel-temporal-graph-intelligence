"""A component is a file: it is found by its name, and only the one that is asked for is imported."""

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from graphsentinel.components import Family, UnknownComponentError

GOOD = "VALUE = 7\n"


@pytest.fixture
def numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Family[int]]:
    """Give a family with one good module and one that cannot even be imported."""
    folder = tmp_path / "planted_numbers"
    folder.mkdir()
    for name, code in {"__init__": "", "good": GOOD, "_shared": "", "broken": "raise RuntimeError\n"}.items():
        (folder / f"{name}.py").write_text(code, encoding="utf-8")
    (folder / "wrong.py").write_text("VALUE = 'seven'\n", encoding="utf-8")
    (folder / "empty.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    yield Family[int]("planted_numbers", "VALUE", int)
    for name in [name for name in sys.modules if name.startswith("planted_numbers")]:
        del sys.modules[name]


def test_names_lists_the_modules_without_importing_them(numbers: Family[int]) -> None:
    assert numbers.names() == ("broken", "empty", "good", "wrong")
    assert "planted_numbers.good" not in sys.modules


def test_load_imports_only_the_module_that_is_asked_for(numbers: Family[int]) -> None:
    assert numbers.load("good") == 7
    assert "planted_numbers.wrong" not in sys.modules


def test_an_unknown_name_answers_with_the_ones_that_exist(numbers: Family[int]) -> None:
    with pytest.raises(UnknownComponentError, match="has no 'godo'; it has broken, empty, good, wrong"):
        numbers.load("godo")


@pytest.mark.parametrize("name", ["wrong", "empty"])
def test_a_module_without_its_value_is_named(numbers: Family[int], name: str) -> None:
    with pytest.raises(TypeError, match=rf"planted_numbers\.{name}\.VALUE is not a int"):
        numbers.load(name)
