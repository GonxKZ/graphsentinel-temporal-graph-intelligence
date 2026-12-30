"""Work that takes long, in a thread of its own: one thing at a time, and first what somebody waits for."""

import itertools
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from queue import Empty, PriorityQueue
from typing import Any


@dataclass(order=True, frozen=True, slots=True)
class _Turn:
    nobody_waits: bool  # False goes before True
    place: int
    work: Callable[[], Any] = field(compare=False)
    answer: Future[Any] = field(compare=False)


class Turns:
    """A queue apart, so that what waits in it does not hold any of the threads that attend the requests."""

    def __init__(self, name: str) -> None:
        self._thread = ThreadPoolExecutor(1, name)
        self._queue, self._places = PriorityQueue[_Turn](), itertools.count()

    def ask[T](self, work: Callable[[], T], *, somebody_waits: bool) -> Future[T]:
        """Leave some work for its turn. Its answer, or its error, will be in what this returns."""
        answer = Future[T]()
        self._queue.put(_Turn(not somebody_waits, next(self._places), work, answer))
        self._thread.submit(self._attend)
        return answer

    def close(self) -> None:
        """Forget what has not started, and wait for what has."""
        self._thread.shutdown(wait=False, cancel_futures=True)
        while turn := self._next():
            turn.answer.cancel()
        self._thread.shutdown()

    def _next(self) -> _Turn | None:
        try:
            return self._queue.get_nowait()
        except Empty:
            return None

    def _attend(self) -> None:
        turn = self._next()
        if turn is None or not turn.answer.set_running_or_notify_cancel():
            return  # it has been closed, or whoever asked for it has left
        try:
            turn.answer.set_result(turn.work())
        except BaseException as error:
            turn.answer.set_exception(error)
