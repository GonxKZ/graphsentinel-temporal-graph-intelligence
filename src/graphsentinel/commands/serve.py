"""Runs the service until it is told to stop."""

import argparse
import os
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
    # XGBoost keeps a team of threads for each thread that asks it, and the requests have up to 40. One
    # operation is too little to share out, and all of them would pass the limit of a container.
    os.environ.setdefault("OMP_NUM_THREADS", "1")  # OpenMP reads it once, when XGBoost is imported

    from graphsentinel.service.app import ServiceSettings, serve
    from graphsentinel.settings import read

    serve(read(options.config, ServiceSettings))
    return 0
