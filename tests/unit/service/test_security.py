"""Tokens and keys: what their files may hold, and what each token opens."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from graphsentinel.errors import UserError
from graphsentinel.service.security import Permission, Token, digest, read_key, read_tokens
from tests.unit.service.serving import PERMISSIONS, TOKENS, Service, body

HASH = "ab" * 32


def test_the_owner_of_a_token_is_found_by_the_hash() -> None:
    assert [TOKENS.owner(f"token-of-{name}") for name in PERMISSIONS] == list(TOKENS.tokens)
    assert TOKENS.owner("token-of-nobody") is None
    assert TOKENS.owner(TOKENS.tokens[0].sha256) is None  # whoever reads the file cannot enter with it
    assert digest("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"  # FIPS 180-2


def test_whoever_sends_operations_never_judges_them() -> None:
    for permissions in ({"ingest", "review"}, {"ingest", "read", "review"}, set[str]()):
        with pytest.raises(ValidationError):
            Token.model_validate({"name": "one", "sha256": HASH, "permissions": permissions})


@pytest.mark.parametrize(
    "content",
    [
        f'[[tokens]]\nname = "one"\nsha256 = "{HASH}"\npermissions = ["read"]\n' * 2,
        f'[[tokens]]\nname = "Someone Else"\nsha256 = "{HASH}"\npermissions = ["read"]\n',
        '[[tokens]]\nname = "one"\nsha256 = "the token itself"\npermissions = ["read"]\n',
        f'[[tokens]]\nname = "one"\nsha256 = "{HASH}"\npermissions = ["admin"]\n',
        "not a table",
    ],
)
def test_a_wrong_list_of_tokens_is_refused(content: str, tmp_path: Path) -> None:
    path = tmp_path / "tokens.toml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(UserError, match=str(path)):
        read_tokens(path)


def test_a_list_of_tokens_is_read_from_its_file(tmp_path: Path) -> None:
    path = tmp_path / "tokens.toml"
    path.write_text(f'[[tokens]]\nname = "one"\nsha256 = "{HASH}"\npermissions = ["read", "review"]\n')
    (token,) = read_tokens(path).tokens
    assert token.permissions == {Permission.READ, Permission.REVIEW}
    path.write_text("")
    assert read_tokens(path).tokens == ()


def test_a_key_is_long_and_hexadecimal(tmp_path: Path) -> None:
    path = tmp_path / "key"
    path.write_text(f"{HASH}\n")  # as openssl writes it
    assert read_key(path) == bytes.fromhex(HASH)
    for content in ("", "ab" * 31, "password", "é" * 64):
        path.write_text(content, encoding="utf-8")
        with pytest.raises(UserError, match=str(path)) as caught:
            read_key(path)
        assert not content or content not in str(caught.value)  # it ends in a terminal, or in a log
    with pytest.raises(UserError, match="missing"):
        read_key(tmp_path / "missing")


@pytest.mark.parametrize(
    "header", [None, "", "Bearer", "Bearer nobody", "Basic token-of-reader", "token-of-reader"]
)
def test_without_a_token_nobody_enters(header: str | None, service: Service) -> None:
    headers = {} if header is None else {"Authorization": header}
    answer = service.client.get("/v1/transactions/t-1", headers=headers)
    assert (answer.status_code, answer.headers["WWW-Authenticate"]) == (401, "Bearer")
    assert answer.headers["Content-Type"] == "application/problem+json"


def test_each_token_opens_only_what_it_was_made_for(service: Service) -> None:
    service.send(body(0.6))
    asked = {
        Permission.INGEST: [("POST", "/v1/transactions"), ("POST", "/v1/transactions/t-1/analyses")],
        Permission.READ: [
            ("GET", "/v1/transactions/t-1"),
            ("GET", "/v1/transactions/t-1/context"),
            ("GET", "/v1/accounts/11/A-1"),
        ],
        Permission.REVIEW: [("GET", "/v1/cases"), ("GET", "/v1/cases/1"), ("POST", "/v1/cases/1/reviews")],
    }
    for permission, routes in asked.items():
        for method, path in routes:
            refused = {
                name for name in PERMISSIONS if service.ask(name, method, path, json={}).status_code == 403
            }
            assert refused == {name for name, some in PERMISSIONS.items() if permission not in some}, path
