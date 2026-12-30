"""Takes operations out of a log without moving the others."""

from dataclasses import replace

import numpy as np

from graphsentinel.contracts.arrays import Ints, Mask
from graphsentinel.contracts.events import EventLog


def without(log: EventLog, gone: Mask) -> EventLog:
    """Give those operations to an account that nobody uses, and hide their classes.

    Deleting their rows would rename all the later targets. Nobody asks for the history of that account,
    so nobody sees them.
    """
    nobody = log.accounts
    return replace(
        log,
        payer=np.where(gone, nobody, log.payer),
        payee=np.where(gone, nobody, log.payee),
        labels=log.labels.hide(gone),
        accounts=nobody + 1,
    )


def present(log: EventLog, targets: Ints) -> Ints:
    """Return those that `without` left in their place."""
    return targets[log.payer[targets] != log.accounts - 1]
