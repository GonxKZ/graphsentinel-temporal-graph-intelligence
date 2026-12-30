"""Loads a data set as the history of the service, before its first operation."""

from collections.abc import Iterable, Iterator

from graphsentinel.contracts.events import RawOperations
from graphsentinel.store.operations import MINUTE, Account, RawOperation, insert_many, instant, last_seq
from graphsentinel.store.schema import Store, StoreError


def import_history(store: Store, batches: Iterable[RawOperations], now: int) -> int:
    """Load every operation, or none if something fails, and return how many. Nothing is analysed.

    They arrive in the canonical order of the data set, which breaks the ties inside a minute as in
    training. Among operations that had arrived before, that order would be lost.
    """
    with store.writing() as connection:
        if last_seq(connection):
            raise StoreError(f"{store.path} already has operations, and a history only enters an empty store")
        for batch in batches:
            told = [(raw, store.usd_cents(raw.amount_paid, raw.currency_paid)) for raw in as_sent(batch)]
            insert_many(connection, told, now)
        return last_seq(connection)


def as_sent(batch: RawOperations) -> Iterator[RawOperation]:
    """Give each operation as its sender would tell it, and refuse what the service would not take."""
    for place, tx_id in enumerate(batch.tx_id):
        yield RawOperation(
            tx_id=tx_id,
            event_time=instant(int(batch.minute[place]) * MINUTE),
            payer=Account(bank=int(batch.payer_bank[place]), number=batch.payer_number[place]),
            payee=Account(bank=int(batch.payee_bank[place]), number=batch.payee_number[place]),
            amount_paid=int(batch.amount_paid[place]),
            currency_paid=batch.currency_paid[place],
            amount_received=int(batch.amount_received[place]),
            currency_received=batch.currency_received[place],
            payment_format=batch.payment_format[place],
        )
