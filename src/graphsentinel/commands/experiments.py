"""Runs the experiments that are written in files, and locks those that read the test period."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from graphsentinel.contracts.timing import Period
    from graphsentinel.evaluation.results import ComparisonResult, ExperimentResult
    from graphsentinel.evaluation.runner import Step

HELP = "Run or resume experiments, and lock those that read the test period."


def configure(parser: argparse.ArgumentParser) -> None:
    orders = parser.add_subparsers(required=True, metavar="order")
    run = orders.add_parser("run", help="train what is missing, judge it and write the result")
    run.add_argument("files", nargs="+", type=Path, metavar="FILE", help="experiments/<area>/<name>.toml")
    run.add_argument(
        "--results", type=Path, metavar="FOLDER", help="write the results here instead of in results/"
    )
    run.set_defaults(order=_run)
    lock = orders.add_parser("lock", help="write down the hash of the experiments of experiments/final/")
    lock.add_argument("--reason", help="why more is locked after the first time")
    lock.set_defaults(order=_lock)


def run(options: argparse.Namespace) -> int:
    return options.order(options)


def _run(options: argparse.Namespace) -> int:
    from graphsentinel.evaluation.runner import Runner

    runner = Runner(options.results)
    for path in options.files:
        print(path, flush=True)
        result, written = runner.run(path, _tell)
        _summarise(result)
        print(f"\n{written}\n")
    return 0


def _tell(step: Step) -> None:
    record = step.run.record
    took = "already done" if step.repeated else f"{record.provenance.seconds:.1f} s"
    print(
        f"  {step.number:>3}/{step.total}  {step.variant}, seed {record.seed}, "
        f"{_told(record.dataset, record.period)}: {took}",
        flush=True,
    )


def _told(dataset: str, *periods: Period) -> str:
    from graphsentinel.components import DATASETS
    from graphsentinel.evaluation.blocks import span

    return ", ".join(span(DATASETS.load(dataset).world, one) for one in periods)


def _summarise(result: ExperimentResult) -> None:
    """Show what decides. The rest is in the file."""
    print("\n  Mean of windows and seeds")
    for one in result.estimates:
        (low, high), where = one.interval, _told(result.dataset, *one.periods)
        print(f"    {one.variant:<24}{one.metric:<30}{one.value:.3f}  [{low:.3f}, {high:.3f}]  {where}")
    for one in result.comparisons:
        print(f"  {one.asked.question}\n    {_answer(one)}")
    for note in result.notes:
        print(f"  Note: {note}")


def _answer(one: ComparisonResult) -> str:
    said = {"yes": "Yes", "no": "No", "cannot_tell": "They cannot be told apart"}[one.answer]
    (low, high), (won, rounds) = one.interval, one.periods_won
    return (
        f"{said}: {one.asked.variant} against {one.asked.against}, {one.asked.metric} {one.difference:+.3f} "
        f"[{low:+.3f}, {high:+.3f}], corrected p {one.adjusted_p_value:.3g}, as expected in {won} of {rounds}"
    )


def _lock(options: argparse.Namespace) -> int:
    from graphsentinel.evaluation.lock import lock

    for entry in lock(Path.cwd(), options.reason):
        print(f"{entry.sha256}  {entry.file}")
    print("Commit experiments/lock.json before running them.")
    return 0
