"""Transactions of Bitcoin published by Elliptic, and which of their columns were known in time."""

from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Final
from zipfile import ZipFile

import polars as pl

from graphsentinel import settings
from graphsentinel.contracts.datasets import LoadOptions
from graphsentinel.contracts.labels import Labels
from graphsentinel.contracts.timing import Strict
from graphsentinel.contracts.transactions import TransactionGraph
from graphsentinel.data import DataError, tables
from graphsentinel.data.catalogue import FOLDER, Column
from graphsentinel.data.downloads import RemoteFile
from graphsentinel.data.order import fingerprints

NAME: Final = "elliptic"


class Files(Strict):
    """Each one is an archive with a single file inside."""

    columns: RemoteFile
    classes: RemoteFile
    edges: RemoteFile


class Catalogue(Strict):
    files: Files
    columns: Mapping[str, Column]  # in the order of the original file


@cache
def catalogue() -> Catalogue:
    return settings.read(FOLDER / "elliptic.toml", Catalogue)


def prepare(downloads: Path, root: Path) -> None:
    files = catalogue().files
    tables.prepare(root / NAME, downloads, (files.columns, files.classes, files.edges), convert)


def convert(columns: Path, classes: Path, edges: Path) -> tables.Converted:
    """Return the tables, with what was computed later in one of its own.

    Inside each step the transactions are sorted by a hash of their identifier, so that their place means
    nothing.
    """
    known = catalogue().columns
    later = [name for name, column in known.items() if column.available == "retrospective"]
    rows = _read(
        columns, {"tx_id": pl.Int64, "step": pl.Int64, **dict.fromkeys(known, pl.Float32)}, header=False
    )
    said = _read(classes, {"txId": pl.Int64, "class": pl.Enum(["1", "2", "unknown"])}, header=True)
    both = rows.join(said, left_on="tx_id", right_on="txId", validate="1:1")
    if not len(rows) == len(said) == len(both):
        raise DataError(f"{columns.name} and {classes.name} do not have the same transactions")
    both = both.with_columns(
        illicit=pl.col("class").replace_strict(
            {"1": True, "2": False}, default=None, return_dtype=pl.Boolean
        ),
        place=pl.Series(fingerprints(both["tx_id"].cast(pl.String))),
    ).sort("step", "place", "tx_id")

    pairs = _read(edges, {"txId1": pl.Int64, "txId2": pl.Int64}, header=True)
    positions = both.select("tx_id", position=pl.int_range(pl.len(), dtype=pl.Int64))
    # The file follows the money: the second transaction spends an output of the first.
    for name, end in (("txId1", "spent"), ("txId2", "spender")):
        found = positions.rename({"position": end})
        pairs = pairs.join(found, left_on=name, right_on="tx_id", how="left", validate="m:1")
    if any(pairs.null_count().row(0)):
        raise DataError(f"{edges.name} names transactions that are not in {columns.name}")
    counts = {
        "transactions": len(both),
        "edges": len(pairs),
        "steps": both["step"].n_unique(),
        "illicit": int((both["class"] == "1").sum()),
        "licit": int((both["class"] == "2").sum()),
    }
    return {
        "transactions": both.select(
            "tx_id", "step", "illicit", *(name for name in known if name not in later)
        ),
        "retrospective": both.select(later),
        "edges": pairs.select("spent", "spender").sort("spender", "spent"),
    }, counts


def _read(
    archive: Path, schema: Mapping[str, pl.DataType | type[pl.DataType]], *, header: bool
) -> pl.DataFrame:
    with ZipFile(archive) as inside:
        (name,) = inside.namelist()
        rows = pl.read_csv(inside.read(name), has_header=header, schema=schema)
    if any(rows.null_count().row(0)):
        raise DataError(f"{archive.name} has rows without all their values")
    return rows


def load(options: LoadOptions, columns: Sequence[str] | None = None) -> TransactionGraph:
    """Read the transactions, each one with what was known when it arrived.

    Those columns are the 51 of the catalogue that are given by default. The others have to be named, and
    the ones that were computed later also need options that accept a retrospective result. With those
    options, and without names, every column comes.
    """
    known = catalogue().columns
    if columns is None:
        columns = [
            name
            for name, column in known.items()
            if options.retrospective or (column.available == "arrival" and column.by_default)
        ]
    strange = [name for name in columns if name not in known]
    if strange:
        raise DataError(f"Elliptic has no column called {', '.join(strange)}")
    later = [name for name in columns if known[name].available == "retrospective"]
    if later and not options.retrospective:
        raise DataError(
            f"{', '.join(later)} cannot be used: Elliptic computed such columns with what happened after "
            "each transaction. Only `retrospective=True` gives them, and that marks every result"
        )
    folder = options.root / NAME
    now = [name for name in columns if name not in later]
    rows = tables.read(folder, "transactions", ["step", "illicit", *now])
    if later:
        rows = rows.hstack(tables.read(folder, "retrospective", later))
    edges = tables.read(folder, "edges")
    step = rows["step"].to_numpy()
    return TransactionGraph(
        time=step,
        columns=rows.select(columns).to_numpy(order="c"),
        names=tuple(columns),
        spent=edges["spent"].to_numpy(),
        spender=edges["spender"].to_numpy(),
        labels=Labels.from_optional(rows["illicit"].to_list(), step),
    )
