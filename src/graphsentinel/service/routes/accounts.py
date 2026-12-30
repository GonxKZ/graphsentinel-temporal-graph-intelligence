"""Accounts: what they do and how risky the operations around them have been."""

from datetime import datetime

from fastapi import APIRouter

from graphsentinel.contracts.history import Direction
from graphsentinel.contracts.timing import Strict
from graphsentinel.service.analysis import Running
from graphsentinel.service.problems import problems
from graphsentinel.service.security import Reader
from graphsentinel.store.operations import MINUTE, Account, Bank, Instant, Name, Risk, instant

router = APIRouter(tags=["accounts"])


class ShownActivity(Strict):
    direction: Direction
    minutes: int  # length of the window
    events: int
    usd_cents: int
    counterparties: int


class ShownPartner(Strict):
    account: Account
    sent: int
    received: int
    last_time: datetime


class ShownAccount(Strict):
    account: Account
    until: datetime  # it tells what had happened before this instant
    activity: tuple[ShownActivity, ...]
    risk: Risk
    partners: tuple[ShownPartner, ...]  # of the last seven days, from the most frequent


@router.get("/v1/accounts/{bank}/{number}", responses=problems(401, 403, 404, 422, 503))
def read(bank: Bank, number: Name, _: Reader, analyst: Running, as_of: Instant | None = None) -> ShownAccount:
    """Tell what an account had done and its risk, now or at another instant, that minute included.

    The risk comes from its scored operations. Those that somebody still has to judge without their
    score are left out, and `withheld` says how many there are.
    """
    found = analyst.account(bank, number, as_of)
    return ShownAccount(
        account=Account(bank=bank, number=number),
        until=instant(found.cut * MINUTE),
        activity=tuple(
            ShownActivity(
                direction=direction,
                minutes=minutes,
                events=one.events,
                usd_cents=one.usd_cents,
                counterparties=one.counterparties,
            )
            for (direction, minutes), one in found.activity.items()
        ),
        risk=found.risk,
        partners=tuple(
            ShownPartner(
                account=one.account,
                sent=one.sent,
                received=one.received,
                last_time=instant(one.last_minute * MINUTE),
            )
            for one in found.partners
        ),
    )
