"""Whether the process is alive, and whether it can answer. Nobody needs a token to ask."""

import sqlite3
from typing import Literal

from fastapi import APIRouter

from graphsentinel.contracts.timing import Strict
from graphsentinel.service.analysis import Running
from graphsentinel.service.problems import Problem, problems
from graphsentinel.store.operations import last_seq

router = APIRouter(tags=["health"])


class Health(Strict):
    status: Literal["alive", "ready"]


@router.get("/healthz")
def alive() -> Health:
    return Health(status="alive")


@router.get("/readyz", responses=problems(503))
def ready(analyst: Running) -> Health:
    """Read from the store. The files of the models were checked before the service started to listen."""
    try:
        with analyst.store.reading() as connection:
            last_seq(connection)
    except sqlite3.Error as error:
        raise Problem(503, "The store does not answer.") from error
    return Health(status="ready")
