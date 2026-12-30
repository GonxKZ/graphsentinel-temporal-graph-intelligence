"""Tells what is installed, what the machine has, where the data are and what is missing."""

import argparse
import sqlite3
from importlib import metadata
from typing import Final

from graphsentinel.store import wal_is_safe

HELP = "Say what is installed, what this machine has, where the data are and what is missing."
FOLDERS: Final = ("downloads", "tables", "cache", "runs", "releases", "store")


def configure(parser: argparse.ArgumentParser) -> None:
    """It takes no options."""


def run(_: argparse.Namespace) -> int:
    from graphsentinel.components import DATASETS, DETECTORS
    from graphsentinel.errors import UserError
    from graphsentinel.provenance import code_version, hardware, packages
    from graphsentinel.settings import data_root

    code, machine, found, root = code_version(), hardware(), packages(), data_root()
    commit = f"commit {code.commit}" if code else "from an unknown commit"
    changes = ", with changes that it does not hold" if code and code.dirty else ""
    print(f"graphsentinel {metadata.version('graphsentinel')}, {commit}{changes}")
    print(f"Python {found.pop('python')}, SQLite {sqlite3.sqlite_version}")
    print(", ".join(f"{name} {found[name]}" for name in sorted(found)))
    if "fastapi" not in found:
        print("The service is missing: `uv sync --inexact --extra service`")
    if "torch" not in found:
        print("The networks are missing: `uv sync --inexact --extra cpu`, or `--extra cu132` with a GPU")

    print(f"\n{machine.cpu}, {machine.threads} threads, {machine.memory_gb} GB of memory")
    if machine.gpu is None:
        print("No NVIDIA card")
    elif "torch" in found:
        print(f"{machine.gpu}, which PyTorch {'can' if _pytorch_sees_it() else 'cannot'} use")
    else:
        print(machine.gpu)

    print(f"\nData in {root.absolute()}")
    try:
        made = [name for name in FOLDERS if (root / name).is_dir()]
    except OSError as error:
        raise UserError(f"{error.filename}: {error.strerror}") from error
    missing = [name for name in FOLDERS if name not in made]
    for state, folders in (("made", made), ("not made yet", missing)):
        if folders:
            print(f"  {state}: {', '.join(folders)}")
    print(f"Data sets: {', '.join(DATASETS.names())}")
    print(f"Detectors: {', '.join(DETECTORS.names())}")

    if wal_is_safe(sqlite3.sqlite_version_info):
        return 0
    print(f"\nSQLite {sqlite3.sqlite_version} can corrupt a database in WAL mode. Use the Python of uv.")
    return 1


def _pytorch_sees_it() -> bool:
    import torch

    return torch.cuda.is_available()
