"""A store in its own folder for each test, with a released model registered."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from graphsentinel.store.operations import register
from graphsentinel.store.schema import Store
from tests.unit.store.samples import NOW, VOCABULARY, manifest


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    store = Store.open(tmp_path / "store.sqlite3", VOCABULARY.currencies)
    with store.writing() as connection:
        register(connection, manifest(), NOW)
    yield store
    store.close()
