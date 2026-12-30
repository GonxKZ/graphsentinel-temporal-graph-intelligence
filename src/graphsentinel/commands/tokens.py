"""Makes the tokens that the service asks for."""

import argparse
import json
from pathlib import Path
from secrets import token_urlsafe
from typing import Final

HELP = "Make a token for whoever sends operations, looks at them or decides cases."
PERMISSIONS: Final = ("ingest", "read", "review")


def configure(parser: argparse.ArgumentParser) -> None:
    actions = parser.add_subparsers(required=True, metavar="action")
    create = actions.add_parser("create", help="add a token to the list and show it, only once")
    create.add_argument("file", type=Path, metavar="FILE", help="the list; it is made if it is not there")
    create.add_argument("--name", required=True, help="whose it is; the decisions are signed with it")
    create.add_argument(
        "--permission",
        required=True,
        action="append",
        choices=PERMISSIONS,
        help="what it is for; it can be repeated, but nobody has ingest and review at once",
    )


def run(options: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from graphsentinel.errors import UserError
    from graphsentinel.service.security import Token, Tokens, digest, read_tokens

    path, secret = options.file, token_urlsafe(32)
    try:
        known = read_tokens(path) if path.exists() else Tokens()
        new = Token(name=options.name, sha256=digest(secret), permissions=frozenset(options.permission))
        Tokens(tokens=(*known.tokens, new))
        with path.open("a", encoding="utf-8") as file:
            file.write(
                f'\n[[tokens]]\nname = "{new.name}"\nsha256 = "{new.sha256}"\n'
                f"permissions = {json.dumps(sorted(new.permissions))}\n"
            )
    except ValidationError as error:
        told = (one["msg"].removeprefix("Value error, ") for one in error.errors())
        raise UserError("; ".join(told)) from error
    except OSError as error:
        raise UserError(f"{path}: {error.strerror}") from error
    read_tokens(path)  # what the service will do
    print(secret)
    return 0
