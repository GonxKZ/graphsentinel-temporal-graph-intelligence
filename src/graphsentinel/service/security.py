"""Who may do what. The service keeps the hash of each token, never the token."""

import hmac
from collections.abc import Callable
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Final, Self

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, StringConstraints, model_validator

from graphsentinel import settings
from graphsentinel.contracts.releases import Sha256
from graphsentinel.contracts.timing import Strict
from graphsentinel.errors import UserError
from graphsentinel.service.problems import Problem

KEY_BYTES: Final = 32

type TokenName = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9._-]{0,49}$")]


class Permission(StrEnum):
    INGEST = "ingest"  # send operations and read what the model says of them
    READ = "read"  # look at operations and accounts
    REVIEW = "review"  # look at the cases and decide them


class Token(Strict):
    """What is known of a token: who has it and what for."""

    name: TokenName  # the one that is written next to each decision
    sha256: Sha256
    permissions: Annotated[frozenset[Permission], Field(min_length=1)]

    @model_validator(mode="after")
    def _no_reviewer_sends(self) -> Self:
        if {Permission.INGEST, Permission.REVIEW} <= self.permissions:
            raise ValueError(
                "nobody can have both ingest and review: whoever sends an operation reads its score, "
                "and some cases are judged without it"
            )
        return self


class Tokens(Strict):
    """The list of tokens, as its file has it."""

    tokens: tuple[Token, ...] = ()

    @model_validator(mode="after")
    def _all_different(self) -> Self:
        if len({token.name for token in self.tokens}) < len(self.tokens):
            raise ValueError("two tokens have the same name")
        return self

    def owner(self, secret: str) -> Token | None:
        """Find a token. It always takes the same time, so nobody can learn a hash from the delay."""
        asked, found = digest(secret), None
        for token in self.tokens:
            if hmac.compare_digest(token.sha256, asked):
                found = token
        return found


def digest(secret: str) -> str:
    """Return the hash of a token. They are random and long, so nobody can go through all of them."""
    return sha256(secret.encode()).hexdigest()


def read_tokens(path: Path) -> Tokens:
    return settings.read(path, Tokens)


def read_key(path: Path) -> bytes:
    """Read a key written in hexadecimal, like the ones that `openssl rand -hex 32` gives."""
    try:
        key = bytes.fromhex(path.read_text(encoding="ascii"))
    except OSError as error:
        raise UserError(f"{path}: {error.strerror}") from error
    except ValueError as error:
        raise UserError(f"{path} is not a key in hexadecimal") from error
    if len(key) < KEY_BYTES:
        raise UserError(f"the key of {path} is too short: it needs {KEY_BYTES} bytes")
    return key


_BEARER: Final = HTTPBearer(auto_error=False, description="A token of `graphsentinel tokens create`")


def _allowed(permission: Permission) -> Callable[..., Token]:
    def check(
        request: Request, given: Annotated[HTTPAuthorizationCredentials | None, Depends(_BEARER)]
    ) -> Token:
        tokens: Tokens = request.app.state.tokens
        token = tokens.owner(given.credentials) if given else None
        if token is None:
            raise Problem(401, "A valid token is needed.", {"WWW-Authenticate": "Bearer"})
        request.state.token = token.name  # for the log
        if permission not in token.permissions:
            raise Problem(403, f"This token has no permission to {permission}.")
        return token

    return check


# The parameter of a route says which permission it needs. It gives whoever is asking.
Sender = Annotated[Token, Depends(_allowed(Permission.INGEST))]
Reader = Annotated[Token, Depends(_allowed(Permission.READ))]
Reviewer = Annotated[Token, Depends(_allowed(Permission.REVIEW))]
