"""`graphsentinel data`: what there is, how the tables are made and whether something has changed."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.contracts.events import Currency, Vocabulary
from graphsentinel.data import UNFINISHED, DataError, elliptic, ibm, tables
from graphsentinel.data.synthetic import synthetic_transactions
from tests.unit.data.invented import bank, coins

MONEY = Vocabulary(
    currencies=(
        Currency(name="Euro", minor_units=100, usd_cents=2.0),
        Currency(name="US Dollar", minor_units=100, usd_cents=1.0),
    ),
    payment_formats=("Cash", "Wire"),
)


@pytest.fixture(autouse=True)
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Leave invented files where the program looks for the real ones, and catalogues that describe them."""
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path))
    transactions = coins(synthetic_transactions(1, steps=3, size=20, columns=165))
    described = transactions.publish(tmp_path / "downloads")
    monkeypatch.setattr(elliptic, "catalogue", lambda: described)
    accounts = bank(1, MONEY, operations=300).publish(tmp_path / "downloads", MONEY)
    monkeypatch.setattr(ibm, "catalogue", lambda: accounts)
    return tmp_path


def _line(told: str, start: str) -> str:
    (found,) = [line for line in told.splitlines() if line.startswith(start)]
    return found


def test_the_list_says_what_is_prepared_and_what_may_be_published(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["data", "prepare", "elliptic"])
    capsys.readouterr()
    assert main(["data", "list"]) == 0
    told = capsys.readouterr().out
    assert _line(told, "elliptic").split() == ["elliptic", "prepared", "CC-BY-NC-ND-4.0", "only", "metrics"]
    assert "not prepared" in _line(told, "ibm_hi_small")
    assert "CDLA-Sharing-1.0" in _line(told, "ibm_hi_small")
    assert "made by the program" in _line(told, "synthetic_events")
    assert "rows and models" in _line(told, "synthetic_events")


def test_preparing_leaves_tables_and_says_what_is_in_them(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["data", "prepare", "elliptic", "ibm_hi_small"]) == 0
    told = capsys.readouterr().out
    assert _line(told, "elliptic").startswith("elliptic: transactions 60; ")
    # 300 at random, one for each currency, a repeated one and the six crimes, of twelve, before the end.
    assert _line(told, "ibm_hi_small").startswith("ibm_hi_small: operations 309; ")
    assert "operations set aside 6" in _line(told, "ibm_hi_small")
    assert {folder.name for folder in (data / "tables").iterdir()} == {"elliptic", "ibm_hi_small"}


def test_a_name_that_does_not_exist_is_told_before_doing_anything(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["data", "prepare", "elliptic", "eliptic"]) == 1
    told = capsys.readouterr().err
    assert "'eliptic'" in told
    assert "ibm_li_small" in told  # one of those that exist
    assert not (data / "tables").exists()


def test_what_the_program_makes_needs_no_preparation(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "prepare", "synthetic_events"]) == 1
    assert "nothing to prepare" in capsys.readouterr().err


def test_a_variant_that_nobody_has_tried_is_prepared_with_a_warning(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    known = bank(2, MONEY, operations=300).publish(data / "downloads", MONEY, name="ibm_hi_medium")
    variant = known.variants["ibm_hi_medium"]
    unseen = {
        part: getattr(variant, part).model_copy(update={"sha256": None})
        for part in ("operations", "accounts", "attempts")
    }
    invented = known.model_copy(update={"variants": {"ibm_hi_medium": variant.model_copy(update=unseen)}})
    monkeypatch.setattr(ibm, "catalogue", lambda: invented)
    assert main(["data", "prepare", "ibm_hi_medium"]) == 0
    told = capsys.readouterr()
    assert "Nobody has tried ibm_hi_medium" in told.err
    assert "ibm_hi_medium: operations 309" in told.out


@pytest.mark.parametrize("name", ["coins/classes.csv.zip", "bank/accounts.csv"])
def test_an_altered_original_file_is_deleted_and_nothing_is_converted(
    name: str, data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = data / "downloads" / name
    path.write_bytes(path.read_bytes()[:-1] + b"?")
    prepared = "elliptic" if name.startswith("coins") else "ibm_hi_small"
    assert main(["data", "prepare", prepared]) == 1
    assert f"{name} is not the file of the catalogue" in capsys.readouterr().err
    assert not path.exists()
    assert not (data / "tables" / prepared).exists()


def test_verifying_says_that_nothing_has_changed(capsys: pytest.CaptureFixture[str]) -> None:
    main(["data", "prepare", "elliptic", "ibm_hi_small"])
    capsys.readouterr()
    assert main(["data", "verify"]) == 0
    # Three original files and three tables of each one.
    assert capsys.readouterr().out.splitlines() == [
        "elliptic: 6 files as they were",
        "ibm_hi_small: 6 files as they were",
    ]


def test_original_files_that_are_gone_are_not_missed(data: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["data", "prepare", "elliptic"])
    for path in (data / "downloads" / "coins").iterdir():
        path.unlink()
    capsys.readouterr()
    assert main(["data", "verify", "elliptic"]) == 0
    assert capsys.readouterr().out == "elliptic: 3 files as they were\n"


def test_whatever_has_changed_is_deleted_and_named(
    data: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    main(["data", "prepare", "elliptic", "ibm_hi_small"])
    capsys.readouterr()
    changed = [
        data / "downloads" / "coins" / "edgelist.csv.zip",
        data / "tables" / "elliptic" / "edges.parquet",
        data / "tables" / "ibm_hi_small" / "accounts.parquet",
    ]
    for path in changed:
        path.write_bytes(path.read_bytes() + b"?")
    assert main(["data", "verify"]) == 1
    for path in changed:
        assert not path.exists()
        assert f"Deleting {path}: it has changed" in caplog.messages
    assert "`graphsentinel data prepare elliptic ibm_hi_small`" in capsys.readouterr().err
    with pytest.raises(DataError, match=r"lacks accounts\.parquet"):
        tables.read(data / "tables" / "ibm_hi_small", "operations")


def test_tables_do_not_need_an_original_file_that_has_changed(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["data", "prepare", "elliptic"])
    path = data / "downloads" / "coins" / "edgelist.csv.zip"
    path.write_bytes(path.read_bytes() + b"?")
    capsys.readouterr()
    assert main(["data", "verify"]) == 1
    told = capsys.readouterr()
    assert told.out.startswith("elliptic: its tables are as they were")
    assert "data prepare" not in told.err  # it would answer that they were already prepared
    assert main(["data", "verify"]) == 0
    assert capsys.readouterr().out == "elliptic: 5 files as they were\n"


def test_nothing_is_deleted_when_one_of_the_names_cannot_be_verified(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["data", "prepare", "elliptic"])
    path = data / "tables" / "elliptic" / "edges.parquet"
    path.write_bytes(path.read_bytes() + b"?")
    capsys.readouterr()
    assert main(["data", "verify", "elliptic", "ibm_hi_small"]) == 1
    assert "ibm_hi_small has no tables yet" in capsys.readouterr().err
    assert path.exists()


def test_what_was_deleted_is_told_although_the_next_file_cannot_be_read(
    data: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    main(["data", "prepare", "elliptic"])
    originals = data / "downloads" / "coins"
    changed, unreadable = originals / "features.csv.zip", originals / "classes.csv.zip"
    changed.write_bytes(b"?")
    unreadable.unlink()
    unreadable.mkdir()
    capsys.readouterr()
    assert main(["data", "verify"]) == 1
    assert not changed.exists()
    assert f"Deleting {changed}: it has changed" in caplog.messages
    assert str(unreadable) in capsys.readouterr().err


@pytest.mark.parametrize("order", [["list"], ["prepare", "elliptic"], ["verify", "elliptic"]], ids=" ".join)
def test_a_folder_that_cannot_be_used_ends_with_a_message(
    order: Sequence[str], data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (data / "tables").write_bytes(b"")
    assert main(["data", *order]) == 1
    assert str(data / "tables") in capsys.readouterr().err


def test_the_help_names_the_folder_that_a_killed_order_leaves(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["data", "--help"])
    assert f"`{UNFINISHED}`" in capsys.readouterr().out


def test_there_can_be_nothing_to_verify(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["data", "verify"]) == 0
    assert "Nothing has been prepared" in capsys.readouterr().out
    assert main(["data", "verify", "elliptic"]) == 1
    assert "graphsentinel data prepare elliptic" in capsys.readouterr().err
