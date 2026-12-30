"""The thread of the explanations: what goes first, and what happens with an error or at the end."""

from collections.abc import Iterator
from concurrent.futures import CancelledError, Future
from threading import Event, Thread

import pytest

from graphsentinel.service.turns import Turns


@pytest.fixture
def turns() -> Iterator[Turns]:
    turns = Turns("tests")
    yield turns
    turns.close()


def busy(turns: Turns) -> tuple[Event, Future[bool]]:
    """Keep its thread with something until the event says so."""
    started, end = Event(), Event()

    def work() -> bool:
        started.set()
        return end.wait(60)

    answer = turns.ask(work, somebody_waits=True)
    assert started.wait(60)
    return end, answer


def test_what_somebody_waits_for_goes_first_and_the_rest_in_order(turns: Turns) -> None:
    done = list[int]()
    end, _ = busy(turns)
    waited = (False, True, False, True)
    answers = [turns.ask(lambda n=n: done.append(n), somebody_waits=one) for n, one in enumerate(waited)]
    end.set()
    for one in answers:
        one.result(60)
    assert done == [1, 3, 0, 2]


def test_an_error_reaches_whoever_waits_and_the_next_one_has_its_turn(turns: Turns) -> None:
    wrong = turns.ask(lambda: 1 // 0, somebody_waits=True)
    right = turns.ask(lambda: 2, somebody_waits=True)
    with pytest.raises(ZeroDivisionError):
        wrong.result(60)
    assert right.result(60) == 2


def test_what_nobody_wants_any_more_is_not_done(turns: Turns) -> None:
    done = list[int]()
    end, _ = busy(turns)
    left, stayed = (turns.ask(lambda n=n: done.append(n), somebody_waits=True) for n in range(2))
    assert left.cancel()
    end.set()
    stayed.result(60)
    assert done == [1]


def test_at_the_end_it_waits_for_what_has_started_and_forgets_the_rest() -> None:
    turns = Turns("tests")
    end, started = busy(turns)
    others = [turns.ask(lambda: True, somebody_waits=one) for one in (True, False)]
    closing = Thread(target=turns.close)
    closing.start()
    for one in others:
        with pytest.raises(CancelledError):
            one.result(60)
    assert closing.is_alive()
    end.set()
    closing.join(60)
    assert started.result(0)
