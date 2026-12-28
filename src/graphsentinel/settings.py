"""One way of reading configuration, for experiments and for the service."""

import os
import tomllib
from pathlib import Path

from pydantic import ValidationError

from graphsentinel.contracts.timing import Strict
from graphsentinel.errors import UserError


class SettingsError(UserError, ValueError):
    """The file cannot be read, or something in it is not what the program expects."""


def read[S: Strict](path: Path, model: type[S]) -> S:
    """Read a TOML file. A misspelt field is an error that names it."""
    try:
        with path.open("rb") as file:
            return model.model_validate(tomllib.load(file))
    except OSError as error:
        raise SettingsError(f"{path}: {error.strerror}") from error
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, RecursionError) as error:
        raise SettingsError(f"{path}: {error}") from error
    except ValidationError as error:
        wrong = (".".join(map(str, one["loc"])) + ": " + one["msg"] for one in error.errors())
        raise SettingsError("\n".join(f"{path}: {line}" for line in wrong)) from error


def data_root() -> Path:
    """Folder of the tables, runs, releases and the store. It is never inside Git."""
    return Path(os.environ.get("GRAPHSENTINEL_DATA") or "data")
