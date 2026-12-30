"""The shape of the laundering scheme that an operation belongs to."""

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.evaluation import ExperimentError
from graphsentinel.evaluation.strata import Scene, Stratum

_GROUPS = (
    "none",
    "fan_out",
    "fan_in",
    "cycle",
    "gather_scatter",
    "scatter_gather",
    "chain",
    "stack",
    "bipartite",
    "random",
    "other",
)


def _split(log: EventLog, targets: Ints, scene: Scene) -> Ints:
    if scene.truth is None:
        raise ExperimentError("nobody knows the whole schemes of these data")
    attempts = scene.truth.attempts
    names = [kind.lower().replace("-", "_") for kind in attempts.kind]
    shape = np.array([_GROUPS.index(name if name in _GROUPS else "other") for name in names], np.int64)
    group = np.zeros(len(log), dtype=np.int64)
    inside = attempts.event < len(log)  # the truth also tells what has not happened yet
    group[attempts.event[inside]] = shape[attempts.attempt[inside]]
    return group[targets]


STRATUM = Stratum(_split, _GROUPS, EventLog)
