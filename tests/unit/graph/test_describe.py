"""The command that measures how a graph changes, used as a person would use it."""

from dataclasses import asdict, fields
from pathlib import Path

import pytest

from graphsentinel.cli import main
from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.contracts.runs import Table
from graphsentinel.data.sources.synthetic_events import SOURCE as EVENTS
from graphsentinel.data.sources.synthetic_transactions import SOURCE as TRANSACTIONS
from graphsentinel.data.synthetic import DAY
from graphsentinel.graph.shape import Shape, shapes


def describe(capsys: pytest.CaptureFixture[str], *arguments: str) -> tuple[int, str, str]:
    code = main(["graph", "describe", *arguments])
    said = capsys.readouterr()
    return code, said.out, said.err


def test_the_test_period_is_only_looked_at_when_asked(capsys: pytest.CaptureFixture[str]) -> None:
    """The ten days go from 2023-11-14 to 2023-11-23, and the last three are the test."""
    code, told, _ = describe(capsys, "synthetic_events")
    assert code == 0
    assert "2023-11-20" in told
    assert "2023-11-21" not in told
    assert "--with-test" in told
    _, told, _ = describe(capsys, "synthetic_events", "--with-test")
    assert "2023-11-23" in told


def test_the_file_holds_every_number_and_where_it_comes_from(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    file = tmp_path / "area" / "shape.json"
    _, told, _ = describe(capsys, "synthetic_events", "--output", str(file))
    table = Table.model_validate_json(file.read_text(encoding="utf-8"))
    assert table.columns == tuple(one.name for one in fields(Shape))
    log = EVENTS.load(LoadOptions(tmp_path)).before(EVENTS.test[0].score_start)
    expected = shapes(log, (*EVENTS.validation, *EVENTS.test), DAY)
    rows = [dict(zip(table.columns, row, strict=True)) for row in table.rows]
    assert rows == [asdict(shape) for shape in expected]
    assert rows[-1]["degree_shift"] is not None
    assert len(table.provenance.commit) == 40
    assert f"{expected[-1].edges:,}" in told


def test_by_hour_and_by_step(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    file = tmp_path / "shape.json"
    _, told, _ = describe(capsys, "synthetic_events", "--by", "hour", "--output", str(file))
    assert "2023-11-14 05:00" in told
    assert "-0.000" not in told  # what rounds to zero has no sign
    assert len(Table.model_validate_json(file.read_text(encoding="utf-8")).rows) == 7 * 24
    describe(capsys, "synthetic_transactions", "--output", str(file))
    steps = [row[0] for row in Table.model_validate_json(file.read_text(encoding="utf-8")).rows]
    assert steps == list(range(1, TRANSACTIONS.test[0].score_start))


@pytest.mark.parametrize(
    ("arguments", "why"),
    [
        (["synthetic_events", "--by", "step"], "by day or by hour"),
        (["synthetic_transactions", "--by", "day"], "by step"),
        (["nothing_like_this"], "synthetic_events"),
    ],
)
def test_what_cannot_be_measured_says_why(
    capsys: pytest.CaptureFixture[str], arguments: list[str], why: str
) -> None:
    code, told, error = describe(capsys, *arguments)
    assert (code, told) == (1, "")
    assert why in error
