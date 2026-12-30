"""`graphsentinel doctor`, where nobody may look at the folder of the data."""

from pathlib import Path

import pytest

from graphsentinel.cli import main
from tests.unit.store.samples import AS_ANYBODY


@AS_ANYBODY
def test_a_folder_that_cannot_be_read_is_told_in_one_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    closed = tmp_path / "closed"
    closed.mkdir(mode=0o000)
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(closed))
    assert main(["doctor"]) == 1
    told = capsys.readouterr().err
    assert told.startswith(f"graphsentinel: {closed}")
    assert told.count("\n") == 1
