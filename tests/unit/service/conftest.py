"""An empty store for each test, and a service that listens over it."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from graphsentinel.store.schema import Store
from tests.unit.service.serving import Service, serving, toy
from tests.unit.store.samples import VOCABULARY


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    store = Store.open(tmp_path / "store.sqlite3", VOCABULARY.currencies)
    yield store
    store.close()


@pytest.fixture
def service(store: Store) -> Iterator[Service]:
    with serving(store, toy()) as service:
        yield service
