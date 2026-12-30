"""Where the experiments of these tests are, and where their trainings stay."""

from pathlib import Path

import pytest


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty repository whose trainings stay in the folder of the test."""
    monkeypatch.setenv("GRAPHSENTINEL_DATA", str(tmp_path / "data"))
    return tmp_path
