"""Cases: the queue, the sheet of each one and the decisions."""

from typing import Annotated

from fastapi import APIRouter, Header, Path, Query, Response
from pydantic import StringConstraints

from graphsentinel.service import cases
from graphsentinel.service.analysis import Running
from graphsentinel.service.problems import Problem, problems
from graphsentinel.service.security import Reviewer
from graphsentinel.store.operations import EXACT
from graphsentinel.store.reviews import Decision, State

router = APIRouter(tags=["cases"])

type CaseId = Annotated[int, Path(ge=1, le=EXACT)]
type Key = Annotated[str, StringConstraints(pattern=r"^[\x21-\x7e]{1,200}$")]


@router.get("/v1/cases", responses=problems(401, 403, 422, 503))
def look(
    _: Reviewer,
    analyst: Running,
    state: State | None = None,
    after: Annotated[int, Query(ge=0, le=EXACT)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> cases.Page:
    """Tell the cases by order of arrival. `next` is the `after` of the next page."""
    return cases.page(analyst, state, after, limit)


@router.get("/v1/cases/{analysis_id}", responses=problems(401, 403, 404, 422, 503))
async def read(analysis_id: CaseId, _: Reviewer, analyst: Running) -> cases.Sheet:
    """Tell a case. A blind one has no score, no source and no explanation until somebody decides it."""
    return await cases.sheet(analyst, analysis_id)


@router.post(
    "/v1/cases/{analysis_id}/reviews",
    status_code=201,
    responses={
        200: {"description": "This same request had arrived before"},
        **problems(400, 401, 403, 404, 409, 413, 422, 503),
    },
)
def decide(
    analysis_id: CaseId,
    decision: Decision,
    reviewer: Reviewer,
    analyst: Running,
    response: Response,
    idempotency_key: Annotated[Key | None, Header()] = None,
) -> cases.ShownDecision:
    """Decide a case, or correct what was decided. Who decides is always the owner of the token.

    `expected_version` is the version of the case that they had in front. If somebody has decided it
    since then, this answers 409.
    """
    if idempotency_key is None:
        raise Problem(
            400, "A decision needs an Idempotency-Key, so that sending it twice is not two decisions."
        )
    decided, new = cases.judge(analyst, analysis_id, reviewer.name, idempotency_key, decision)
    response.status_code = 201 if new else 200
    return decided
