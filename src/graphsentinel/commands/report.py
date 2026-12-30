"""Writes the tables and the figures of the documents, or tells which ones are not what the results say."""

import argparse
import sys
from pathlib import Path

HELP = "Write the tables and figures of the documents from results/, or check them."


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "documents", nargs="*", type=Path, metavar="DOCUMENT", help="by default, README.md and all docs/"
    )
    parser.add_argument("--check", action="store_true", help="change nothing, and fail if something would")


def run(options: argparse.Namespace) -> int:
    from graphsentinel.evaluation.report import Report

    report = Report(Path())
    if not options.check:
        for path in report.write(options.documents):
            print(path)
        return 0
    wrong = report.wrong(options.documents)
    for one in wrong:
        print(f"{one}: it is not what the results say. Write it with `graphsentinel report`", file=sys.stderr)
    return 1 if wrong else 0
