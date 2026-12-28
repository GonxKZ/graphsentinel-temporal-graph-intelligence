"""Keeps the converted tables of each data set in a folder, with a manifest that says what they come from."""

import shutil
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final, Literal

import polars as pl
from pydantic import ValidationError

from graphsentinel.contracts.releases import Sha256
from graphsentinel.contracts.timing import Strict
from graphsentinel.data import DataError
from graphsentinel.data.downloads import digest

MANIFEST: Final = "manifest.json"


class Manifest(Strict):
    """It holds neither dates nor machines: the same rows always give the same manifest."""

    version: Literal[1] = 1  # it changes with the tables, and those of another version are not read
    sources: Mapping[str, Sha256]  # original files, by their path among the downloads
    tables: Mapping[str, Sha256]
    counts: Mapping[str, int]


def write(
    folder: Path,
    frames: Mapping[str, pl.DataFrame],
    *,
    sources: Mapping[str, str],
    counts: Mapping[str, int],
) -> None:
    """Replace the folder with these tables. It appears whole or it stays as it was."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".unfinished-") as unfinished:
        draft = Path(unfinished) / folder.name
        draft.mkdir()
        for name, frame in frames.items():
            frame.rechunk().write_parquet(draft / f"{name}.parquet")  # the chunks would change the bytes
        found = {path.name: digest(path) for path in sorted(draft.iterdir())}
        manifest = Manifest(sources=sources, tables=found, counts=counts)
        (draft / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if folder.exists():
            shutil.rmtree(folder)
        draft.rename(folder)


def manifest(folder: Path) -> Manifest:
    order = f"`graphsentinel data prepare {folder.name}`"
    try:
        found = Manifest.model_validate_json((folder / MANIFEST).read_bytes())
    except FileNotFoundError as error:
        raise DataError(f"{folder} has no tables yet: {order}") from error
    except ValidationError as error:
        raise DataError(f"{folder} was made by another version of the program: {order}") from error
    missing = [name for name in found.tables if not (folder / name).is_file()]
    if missing:
        raise DataError(f"{folder} lacks {', '.join(missing)}: {order}")
    return found


def read(folder: Path, name: str, columns: Sequence[str] | None = None) -> pl.DataFrame:
    manifest(folder)
    return pl.read_parquet(folder / f"{name}.parquet", columns=None if columns is None else list(columns))


def altered(folder: Path) -> Iterator[Path]:
    """Hash the tables again. Delete the ones that have changed and say which they are."""
    for name, expected in manifest(folder).tables.items():
        if digest(folder / name) != expected:
            (folder / name).unlink()
            yield folder / name
