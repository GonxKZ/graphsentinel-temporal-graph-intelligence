"""Builds the service: its settings, what it opens before listening and what surrounds each request."""

import importlib
import logging
import pkgutil
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from importlib import metadata
from pathlib import Path
from secrets import token_hex
from typing import Annotated, Final

import uvicorn
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.telemetry import TelemetryConfig
from pydantic import Field
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from graphsentinel.contracts.timing import Strict
from graphsentinel.errors import UserError
from graphsentinel.releases import ReleasedModel
from graphsentinel.service import logs, routes
from graphsentinel.service.analysis import Analyst
from graphsentinel.service.logs import LOGGER, failure
from graphsentinel.service.problems import Problem, tell
from graphsentinel.service.security import Tokens, read_key, read_tokens
from graphsentinel.store.schema import Store, out_of_reach, usable

BODY_LIMIT: Final = 64 * 1024
# FastAPI describes each request to OpenTelemetry, with its path, and the path of an account has its number.
SILENT: Final[TelemetryConfig] = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}


class SecretFiles(Strict):
    """Files that are never in Git. In Compose they are its secrets."""

    tokens: Path
    audit_key: Path  # draws the audits and the blind cases
    session_key: Path  # will sign the sessions of the console


class ServiceSettings(Strict):
    store: Path
    arrival: Path  # folder of the released model that scores the operations when they arrive
    close: Path | None = None  # and of the one that scores them again once its wait is over
    audit_key_id: str  # the name that the policy of the models gives to the key
    secrets: SecretFiles
    host: str = "127.0.0.1"
    port: Annotated[int, Field(ge=0, le=65535)] = 8000


def serve(settings: ServiceSettings) -> None:
    """Open the service and answer until somebody stops it."""
    app = open_service(settings)
    logs.start()
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,  # its lines go through ours
        access_log=False,  # it would write the path, and there are accounts in it
        server_header=False,
        timeout_graceful_shutdown=5,  # seconds; an explanation may need a few more, and Docker kills after 10
    )


def open_service(settings: ServiceSettings) -> FastAPI:
    """Open everything. If something is missing or does not match, the service does not start."""
    arrival = ReleasedModel.open(settings.arrival)
    close = None if settings.close is None else ReleasedModel.open(settings.close)
    for model in filter(None, (arrival, close)):
        wanted = model.manifest.policy.audit_key_id
        if wanted != settings.audit_key_id:
            raise UserError(
                f"{model.manifest.model_version} draws its audits with the key {wanted!r}, "
                f"and the settings give {settings.audit_key_id!r}"
            )
    tokens = read_tokens(settings.secrets.tokens)
    audit_key, session_key = read_key(settings.secrets.audit_key), read_key(settings.secrets.session_key)
    with usable(settings.store):  # the models and the key are written down in it
        store = Store.open(settings.store, arrival.manifest.vocabulary.currencies)
        analyst = Analyst(store, arrival, close, audit_key)
    return build(analyst, tokens, session_key)


def build(analyst: Analyst, tokens: Tokens, session_key: bytes) -> FastAPI:
    """Join the routes of every module with what they need."""

    @asynccontextmanager
    async def life(_: FastAPI) -> AsyncGenerator[None]:
        yield
        analyst.close()

    app = FastAPI(
        title="GraphSentinel",
        version=metadata.version("graphsentinel"),
        lifespan=life,
        docs_url=None,  # like the other one, it loads code from the server of somebody else
        redoc_url=None,
        redirect_slashes=False,
        telemetry=SILENT,
        exception_handlers={HTTPException: tell, RequestValidationError: tell},
        middleware=[Middleware(Envelope)],
    )
    app.state.analyst, app.state.tokens, app.state.session_key = analyst, tokens, session_key
    for module in pkgutil.iter_modules(routes.__path__):
        app.include_router(importlib.import_module(f"{routes.__name__}.{module.name}").router)
    return app


class Envelope:
    """Gives each request a limit and a number, writes its line in the log and hides what fails inside."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        number, start, status, size = token_hex(8), time.perf_counter(), 0, 0

        async def limited() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > BODY_LIMIT:
                raise Problem(413, f"A request cannot have more than {BODY_LIMIT} bytes.")
            return message

        async def labelled(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message).update(
                    {"X-Request-Id": number, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
                )
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body"):
                _write_down(scope, number, status, time.perf_counter() - start)

        try:
            await self.app(scope, limited, labelled)
        except Exception as error:
            told = {"request": number, **failure(error)}
            LOGGER.error("a request has failed", extra={"fields": told})
            if not status:
                answer = await tell(Request(scope), _unexpected(error, number))
                await answer(scope, receive, labelled)


def _unexpected(error: Exception, number: str) -> Problem:
    """Tell whether it is worth asking again. What has failed is only told in the log."""
    if out_of_reach(error):
        detail = f"The service cannot use its store now. Send this again. Its log explains {number}."
        return Problem(503, detail, {"Retry-After": "5"})
    return Problem(500, f"Something has failed in the service. Its log explains {number}.")


def _write_down(scope: Scope, number: str, status: int, seconds: float) -> None:
    """Write the shape of the path and not the path, which can have an account."""
    route, state = scope.get("route"), scope.get("state", {})
    fields = {
        "request": number,
        "method": scope["method"],
        "route": getattr(route, "path", None),
        "status": status,
        "milliseconds": round(seconds * 1000, 1),
        "token": state.get("token"),
        "operation": state.get("operation"),  # its order of arrival, when somebody has it analysed
    }
    LOGGER.log(logging.ERROR if status >= 500 else logging.INFO, "request", extra={"fields": fields})
