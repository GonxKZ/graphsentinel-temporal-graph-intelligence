"""Operations: they are sent, read and analysed again."""

from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from graphsentinel.contracts.timing import Moment, Strict
from graphsentinel.service import cases
from graphsentinel.service.analysis import Answer, Running
from graphsentinel.service.problems import problems
from graphsentinel.service.security import Reader, Sender
from graphsentinel.store.operations import EXACT, Instant, Name, RawOperation

router = APIRouter(tags=["transactions"])


class Asked(Strict):
    """Which model has to look at the operation again."""

    moment: Moment


@router.post(
    "/v1/transactions",
    status_code=201,
    responses={
        200: {"description": "It had been analysed before"},
        **problems(400, 401, 403, 409, 413, 422, 503),
    },
)
def receive(
    raw: RawOperation, _: Sender, analyst: Running, request: Request, response: Response
) -> cases.ShownAnalysis:
    """Keep an operation and score it with what happened before it.

    Sending it again returns the first analysis. If the model fails, the operation is kept, this answers
    503 and sending it again analyses it as it would have been then.
    """
    return _answer(analyst.receive(raw), request, response)


@router.get("/v1/transactions/{tx_id}", responses=problems(401, 403, 404, 422, 503))
async def read(tx_id: Name, _: Reader, analyst: Running) -> cases.Report:
    """Tell an operation and its analyses. The last one comes with its explanation."""
    return await cases.report(analyst, tx_id)


@router.get("/v1/transactions/{tx_id}/context", responses=problems(401, 403, 404, 422, 503))
def context(
    tx_id: Name,
    _: Reader,
    analyst: Running,
    cut: Instant | None = None,
    graph_seq: Annotated[int | None, Query(ge=1, le=EXACT)] = None,
) -> cases.Seen:
    """Tell which operations of the two accounts could be seen: on its arrival, or at another moment."""
    return cases.context(analyst, tx_id, cut, graph_seq)


@router.post(
    "/v1/transactions/{tx_id}/analyses",
    status_code=201,
    responses={
        200: {"description": "There is nothing new to say"},
        **problems(400, 401, 403, 404, 409, 413, 422, 503),
    },
)
def analyse(
    tx_id: Name, asked: Asked, _: Sender, analyst: Running, request: Request, response: Response
) -> cases.ShownAnalysis:
    """Analyse an operation again with everything that has arrived until now.

    If nobody had analysed it, it is analysed first as when it arrived.
    """
    return _answer(analyst.again(tx_id, asked.moment), request, response)


def _answer(answer: Answer, request: Request, response: Response) -> cases.ShownAnalysis:
    request.state.operation = answer.operation.seq  # for the log: the store does not say who has asked
    response.status_code = 201 if answer.new else 200
    return cases.answered(answer)
