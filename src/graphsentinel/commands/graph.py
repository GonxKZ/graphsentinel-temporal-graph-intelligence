"""Measures how the shape of a graph changes with time."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Sequence

    from graphsentinel.graph.shape import Shape

HELP = "Measure how the shape of a graph changes with time."
MINUTES: Final = {"day": 1440, "hour": 60}
# What is told of each stretch: its name in the table, the field and how it is written.
SIZE: Final = (
    ("nodes", "nodes", ","),
    ("new", "new_nodes", ".1%"),
    ("edges", "edges", ","),
    ("density", "density", ".1e"),
    ("degree p50", "degree_median", "g"),
    ("p90", "degree_p90", "g"),
    ("p99", "degree_p99", ".4g"),
    ("max", "degree_max", ","),
    ("shift", "degree_shift", ".3f"),
)
STRUCTURE: Final = (
    ("repeated", "repeated_pairs", ".1%"),
    ("both ways", "reciprocity", ".1%"),
    ("largest part", "largest_component", ".1%"),
    ("chain", "longest_chain", ","),
    ("illicit", "illicit", ","),
    ("groups", "illicit_groups", ","),
    ("largest", "largest_illicit_group", ","),
    ("homophily", "homophily", "z.3f"),
)


def configure(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(required=True, metavar="action")
    telling = "measure each step of the transactions, or each day or hour of the operations"
    describing = actions.add_parser("describe", help=telling, description=f"{telling.capitalize()}.")
    describing.add_argument("dataset", help="its name, as `graphsentinel doctor` lists it")
    describing.add_argument(
        "--by",
        choices=("step", *MINUTES),
        help="length of each stretch: a step for transactions, and a day, unless told, for operations",
    )
    describing.add_argument(
        "--with-test", action="store_true", help="measure also the test period, which is to be seen only once"
    )
    describing.add_argument(
        "--output", type=Path, metavar="FILE", help="keep every number and where it comes from in this JSON"
    )


def run(options: argparse.Namespace) -> int:
    from dataclasses import astuple, fields

    from graphsentinel.components import DATASETS
    from graphsentinel.contracts.datasets import LoadOptions
    from graphsentinel.contracts.events import EventLog
    from graphsentinel.contracts.runs import Table
    from graphsentinel.errors import UserError
    from graphsentinel.graph.shape import Shape, shapes
    from graphsentinel.provenance import Clock
    from graphsentinel.settings import data_root

    name, spec = options.dataset, DATASETS.load(options.dataset)
    possible = tuple(MINUTES) if spec.world is EventLog else ("step",)
    by = options.by or possible[0]
    if by not in possible:
        raise UserError(f"{name} can only be measured by {' or by '.join(possible)}")
    clock = Clock.start() if options.output else None
    world = spec.load(LoadOptions(data_root() / "tables"))
    if not options.with_test:
        world = world.before(min(period.score_start for period in spec.test))
    found = shapes(world, (*spec.validation, *spec.test), MINUTES.get(by, 1))

    print(f"{name} by {by}{'' if options.with_test else ', without its test period (see --with-test)'}")
    print("\nHow large each one is, how many edges its nodes have and how far that is from training")
    _tell(found, by, SIZE)
    print("\nHow its nodes are joined, and its illicit ones among themselves")
    _tell(found, by, STRUCTURE)
    if clock:
        columns = tuple(field.name for field in fields(Shape))
        table = Table(
            name=f"{name}_by_{by}",
            provenance=clock.stop(),
            columns=columns,
            rows=tuple(astuple(shape) for shape in found),
        )
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(table.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return 0


def _tell(found: Sequence[Shape], by: str, columns: Sequence[tuple[str, str, str]]) -> None:
    """Print a line for each stretch. What a stretch cannot tell is a dash."""
    rows = [[by, *(title for title, _, _ in columns)]]
    for shape in found:
        values = ((getattr(shape, field), how) for _, field, how in columns)
        cells = ("-" if value is None else format(value, how) for value, how in values)
        rows.append([_name(shape.start, by), *cells])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    for first, *rest in rows:
        cells = (cell.rjust(width) for cell, width in zip(rest, widths[1:], strict=True))
        print("  ".join((first.ljust(widths[0]), *cells)))


def _name(start: int, by: str) -> str:
    from datetime import UTC, datetime

    if by == "step":
        return str(start)
    moment = datetime.fromtimestamp(start * 60, UTC)
    return moment.strftime("%Y-%m-%d" if by == "day" else "%Y-%m-%d %H:%M")
