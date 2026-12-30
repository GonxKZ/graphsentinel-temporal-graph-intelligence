"""Whether both accounts of an operation had appeared while the model learnt."""

import numpy as np

from graphsentinel.contracts.arrays import Ints
from graphsentinel.contracts.events import EventLog
from graphsentinel.evaluation.controls.held_out_accounts import held_out
from graphsentinel.evaluation.strata import Scene, Stratum


def _split(log: EventLog, targets: Ints, scene: Scene) -> Ints:
    """Set apart those that `held_out_accounts` hides, to compare the model that saw them with the other."""
    past = log.time < scene.period.train_end
    seen = np.zeros(log.accounts, dtype=np.bool_)
    seen[log.payer[past]] = seen[log.payee[past]] = True
    payer, payee = log.payer[targets], log.payee[targets]
    apart = held_out(payer) | held_out(payee)
    return np.where(apart, 2, (~(seen[payer] & seen[payee])).astype(np.int64))


STRATUM = Stratum(_split, ("seen", "new", "held_out"), EventLog)
