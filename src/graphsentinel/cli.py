"""Joins the commands of `graphsentinel.commands`, so that adding one never touches this file."""

import argparse
import importlib
import pkgutil
import sys
from collections.abc import Sequence
from importlib import metadata
from typing import Protocol, cast

from graphsentinel import commands
from graphsentinel.errors import UserError


class Command(Protocol):
    """What every module of `commands` offers. Heavy imports go inside `run`, so that `--help` is instant."""

    HELP: str

    @staticmethod
    def configure(parser: argparse.ArgumentParser) -> None: ...

    @staticmethod
    def run(options: argparse.Namespace) -> int:
        """Do the work and return the exit code."""
        ...


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one command. What the user can fix ends with a message and code 1."""
    parser = argparse.ArgumentParser(
        prog="graphsentinel", description="Score operations with the past they had."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {metadata.version('graphsentinel')}"
    )
    choices = parser.add_subparsers(required=True, metavar="command")
    for name in sorted(module.name for module in pkgutil.iter_modules(commands.__path__)):
        if name.startswith("_"):
            continue
        command = cast("Command", importlib.import_module(f"graphsentinel.commands.{name}"))
        child = choices.add_parser(name, help=command.HELP, description=command.HELP)
        command.configure(child)
        child.set_defaults(run=command.run)
    options = parser.parse_args(arguments)
    try:
        return cast("int", options.run(options))
    except UserError as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 1
