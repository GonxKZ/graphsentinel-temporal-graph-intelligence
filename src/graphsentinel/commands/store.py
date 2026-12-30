"""Looks after the file of the service: fills it, copies it and checks it."""

import argparse
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

HELP = "Fill the file of the service with a history, copy it or check it."


def configure(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(required=True, metavar="action")

    def add(name: str, act: Callable[[argparse.Namespace], int], help: str) -> argparse.ArgumentParser:
        action = actions.add_parser(name, help=help, description=help)
        action.add_argument("file", type=Path, metavar="FILE", help="the store")
        action.set_defaults(act=act)
        return action

    load = add(
        "import", _import, "Make a store with the operations of a data set, which nobody will analyse."
    )
    load.add_argument(
        "--release",
        type=Path,
        required=True,
        metavar="FOLDER",
        help="released model that will use it: it has the rates",
    )
    load.add_argument(
        "--data", required=True, metavar="NAME", help="data set, as `graphsentinel doctor` tells it"
    )
    load.add_argument(
        "--until",
        type=_instant,
        required=True,
        metavar="INSTANT",
        help="take what happened before it, like 2023-11-20 or 2023-11-20T08:30+01:00; UTC without a zone",
    )
    add("backup", _backup, "Copy a store, also while the service is using it.").add_argument(
        "copy", type=Path, metavar="COPY", help="a file that does not exist yet"
    )
    add(
        "verify", _verify, "Check that a store is not damaged and that no decision has changed."
    ).add_argument("--expect", metavar="SEAL", help="seal of a decision that was written down somewhere else")


def run(options: argparse.Namespace) -> int:
    code: int = options.act(options)
    return code


def _instant(text: str) -> datetime:
    told = datetime.fromisoformat(text)
    return told if told.tzinfo else told.replace(tzinfo=UTC)


def _import(options: argparse.Namespace) -> int:
    import time

    from graphsentinel.components import DATASETS
    from graphsentinel.errors import UserError
    from graphsentinel.releases import ReleasedModel
    from graphsentinel.settings import data_root
    from graphsentinel.store.importing import import_history
    from graphsentinel.store.schema import Store, usable

    source = DATASETS.load(options.data)
    if source.raw is None:
        raise UserError(f"{options.data} does not keep the operations as they were sent")
    model = ReleasedModel.open(options.release)
    batches = source.raw(data_root() / "tables", int(options.until.timestamp()) // 60)
    store = Store.open(options.file, model.manifest.vocabulary.currencies)
    try:
        with usable(options.file):
            count = import_history(store, batches, time.time_ns() // 1000)
    finally:
        store.close()
    print(f"{options.file} has a history of {count:,} operations, all before {options.until.isoformat()}")
    return 0


def _backup(options: argparse.Namespace) -> int:
    from graphsentinel.store.schema import Store

    store = Store.open(options.file)
    try:
        store.copy(options.copy)
    finally:
        store.close()
    print(f"{options.copy} is a copy of {options.file}. Check it with `graphsentinel store verify`")
    return 0


def _verify(options: argparse.Namespace) -> int:
    from graphsentinel.store.operations import last_seq
    from graphsentinel.store.reviews import seals
    from graphsentinel.store.schema import Store, StoreError

    store = Store.open(options.file)
    try:
        store.check()
        with store.reading() as connection:
            count, found = last_seq(connection), seals(connection)
    finally:
        store.close()
    if options.expect and options.expect not in found:
        raise StoreError(f"no decision of {options.file} has that seal: some were removed or sealed again")
    print(f"{options.file} is whole. Operations: {count:,}. Decisions, as they were sealed: {len(found):,}.")
    if found:
        print(f"Last seal: {found[-1]}")
    return 0
