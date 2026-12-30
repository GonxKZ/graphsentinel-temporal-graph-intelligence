"""Runs the service until it is told to stop."""

import argparse
from pathlib import Path

HELP = "Receive operations over HTTP, score them and record what people decide."


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        metavar="FILE",
        help="TOML file with the store, the released models, the secrets and the port",
    )


def run(options: argparse.Namespace) -> int:
    from graphsentinel.service.app import ServiceSettings, serve
    from graphsentinel.settings import read

    serve(read(options.config, ServiceSettings))
    return 0
