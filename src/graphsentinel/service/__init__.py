"""The API that receives operations, says how risky they are and records what people decide."""

from importlib.util import find_spec

from graphsentinel.errors import UserError

if not (find_spec("fastapi") and find_spec("uvicorn")):
    raise UserError("The service is missing: `uv sync --inexact --extra service`")
