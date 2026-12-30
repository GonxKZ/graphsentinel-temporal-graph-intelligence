"""How a trained network is kept: weights in `safetensors`, which cannot run code, and the rest in JSON."""

from collections.abc import Callable
from pathlib import Path

from safetensors.torch import (  # pyright: ignore[reportMissingTypeStubs]
    load_file,  # pyright: ignore[reportUnknownVariableType]  # they leave the type of a path half said
    save_file,  # pyright: ignore[reportUnknownVariableType]
)
from torch import nn

from graphsentinel.contracts.timing import Strict
from graphsentinel.nn.training import device


def save(folder: Path, facts: Strict, network: nn.Module) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "detector.json").write_text(facts.model_dump_json(indent=2), encoding="utf-8")
    save_file(network.state_dict(), folder / "weights.safetensors")


def load[F: Strict, N: nn.Module](folder: Path, kind: type[F], build: Callable[[F], N]) -> tuple[F, N]:
    """Build the network that the facts describe and fill it. Weights that do not fit in it are refused."""
    facts = kind.model_validate_json((folder / "detector.json").read_text(encoding="utf-8"))
    network = build(facts)
    network.load_state_dict(load_file(folder / "weights.safetensors"))
    return facts, network.to(device()).eval()
