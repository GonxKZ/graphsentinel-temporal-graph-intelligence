"""Lists the data sets, turns their original files into tables and checks that nothing has changed."""

from __future__ import annotations

import argparse
import logging
import sys
from functools import partial
from typing import TYPE_CHECKING, Final

from graphsentinel.data import UNFINISHED
from graphsentinel.errors import UserError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from graphsentinel.contracts.datasets import AnyDatasetSpec

HELP = "List the data sets, turn their original files into tables and check that nothing has changed."
# How much memory a conversion takes, in times the size of the file with the operations: 2.1 GB with the
# 476 MB of HI-Small, and 2.8 GB with the 650 MB of LI-Small.
MEMORY: Final = 4.5


def configure(parser: argparse.ArgumentParser) -> None:
    parser.epilog = (
        "Everything stays in the folder that GRAPHSENTINEL_DATA names, or in `data`: the original files in "
        "`downloads`, and what is made of them in `tables`. An order that is killed halfway leaves there a "
        f"hidden folder, called `{UNFINISHED}` and something else. Delete it when no other order is running."
    )
    actions = parser.add_subparsers(required=True, metavar="action")
    listing = actions.add_parser("list", help="say which are prepared and what may be published of each one")
    listing.set_defaults(action=_list, names=[])
    preparing = actions.add_parser(
        "prepare", help="download the original files that are missing, check them and convert them"
    )
    preparing.add_argument("names", nargs="+", metavar="name", help="data set, as `list` calls it")
    preparing.set_defaults(action=_prepare)
    verifying = actions.add_parser(
        "verify", help="hash the original files and the tables again, and delete the ones that have changed"
    )
    verifying.add_argument("names", nargs="*", metavar="name", help="by default, all that are prepared")
    verifying.set_defaults(action=_verify)


def run(options: argparse.Namespace) -> int:
    from graphsentinel.settings import data_root

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        options.action(data_root(), options.names)
    except OSError as error:  # a folder without permission, for example
        raise UserError(str(error)) from error
    return 0


def _list(root: Path, _: Sequence[str]) -> None:
    from graphsentinel.components import DATASETS

    rows = [("NAME", "STATE", "LICENCE", "MAY BE PUBLISHED")]
    for name in DATASETS.names():
        spec = DATASETS.load(name)
        allowed = [
            what
            for what, may in (("rows", spec.publication.rows), ("models", spec.publication.weights))
            if may
        ]
        state = _state(spec, root / "tables" / name)
        rows.append((name, state, spec.publication.licence, " and ".join(allowed) or "only metrics"))
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


def _state(spec: AnyDatasetSpec, folder: Path) -> str:
    from graphsentinel.data import DataError, tables

    if spec.prepare is None:
        return "made by the program"
    try:
        tables.manifest(folder)
    except DataError:
        return "not prepared"
    return "prepared"


def _prepare(root: Path, names: Sequence[str]) -> None:
    from graphsentinel.data import tables

    chosen = {name: _preparation(name) for name in names}
    for name, prepare in chosen.items():
        prepare(root / "downloads", root / "tables")
        counts = tables.manifest(root / "tables" / name).counts
        print(f"{name}: {'; '.join(f'{what} {count:,}' for what, count in counts.items())}")


def _preparation(name: str) -> Callable[[Path, Path], None]:
    from graphsentinel.components import DATASETS
    from graphsentinel.data import ibm

    variant = ibm.catalogue().variants.get(name)
    if variant and not variant.tried:
        size = variant.operations.size / 1e9
        print(
            f"Nobody has tried {name} yet: only the size of its files is known, {size:,.0f} GB for the "
            f"operations, and converting them may take {size * MEMORY:,.0f} GB of memory",
            file=sys.stderr,
        )
        return partial(ibm.prepare, name)
    prepare = DATASETS.load(name).prepare
    if prepare is None:
        raise UserError(f"{name} is made by the program: there is nothing to prepare")
    return prepare


def _verify(root: Path, names: Sequence[str]) -> None:
    from graphsentinel.data import tables

    folder = root / "tables"
    names = names or sorted(path.name for path in folder.glob("[!.]*") if (path / tables.MANIFEST).exists())
    if not names:
        print("Nothing has been prepared yet")
    # All of them before deleting anything, because a name that is not there ends the order.
    manifests = {name: tables.manifest(folder / name) for name in names}
    broken: list[str] = []
    changed = False
    for name, found in manifests.items():
        places = ((root / "downloads", found.sources), (folder / name, found.tables))
        present = sum((place / file).exists() for place, files in places for file in files)
        originals, converted = (list(tables.altered(place, files)) for place, files in places)
        changed = changed or bool(originals or converted)
        if converted:
            broken.append(name)
        elif originals:
            print(f"{name}: its tables are as they were, and they do not need the original files")
        else:
            print(f"{name}: {present} files as they were")
    if changed:
        order = f". Make the tables again: `graphsentinel data prepare {' '.join(broken)}`" if broken else ""
        raise UserError(f"some files had changed and have been deleted{order}")
