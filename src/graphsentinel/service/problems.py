"""What the service answers when it does not do what it was asked: `application/problem+json`, RFC 9457."""

import json
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, Final

from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import Response

MEDIA_TYPE: Final = "application/problem+json"


class Problem(HTTPException):
    """An error whose detail helps to put it right. The members are for programs.

    `operation` is the order of arrival of the one that it is about. Only the log tells it.
    """

    def __init__(
        self,
        status: int,
        detail: str,
        headers: Mapping[str, str] | None = None,
        *,
        operation: int | None = None,
        **members: object,
    ) -> None:
        super().__init__(status, detail, headers)
        self.operation, self.members = operation, members


async def tell(request: Request, error: Exception) -> Response:
    """Answer with an error, ours or of the framework, always with the same shape."""
    if isinstance(error, RequestValidationError):
        # What was received is not repeated. It can hold what does not fit in JSON, like NaN.
        wrong = [{"where": ".".join(map(str, one["loc"])), "what": one["msg"]} for one in error.errors()]
        error = Problem(422, "The request is not as the service expects it.", errors=wrong)
    if not isinstance(error, HTTPException):
        raise error
    if isinstance(error, Problem) and error.operation is not None:
        request.state.operation = error.operation
    content = {
        "title": HTTPStatus(error.status_code).phrase,
        "status": error.status_code,
        "detail": error.detail,
        **(error.members if isinstance(error, Problem) else {}),
    }
    return Response(json.dumps(content), error.status_code, error.headers, MEDIA_TYPE)


def problems(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """Describe the errors of a route in the OpenAPI document."""
    schema = {
        "type": "object",
        "required": ["title", "status", "detail"],
        "properties": {
            "title": {"type": "string"},
            "status": {"type": "integer"},
            "detail": {"type": "string"},
            "errors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["where", "what"],
                    "properties": {"where": {"type": "string"}, "what": {"type": "string"}},
                },
            },
        },
    }
    return {
        status: {"description": HTTPStatus(status).phrase, "content": {MEDIA_TYPE: {"schema": schema}}}
        for status in statuses
    }
