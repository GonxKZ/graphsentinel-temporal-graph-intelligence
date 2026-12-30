"""The loop that trains every network, on whole graphs or on batches of operations."""

import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from pydantic import Field
from torch import Tensor, nn

from graphsentinel.contracts.detectors import FitReport
from graphsentinel.contracts.timing import Strict


class Recipe(Strict):
    """How a network learns. What is compared is the architecture, never the recipe."""

    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    clip: float = Field(default=1.0, gt=0)
    schedule: Literal["constant", "one_cycle"] = "constant"
    optimizer: Literal["adamw"] = "adamw"  # there is no other, and the record of a run has to say it
    precision: Literal["float32"] = "float32"


@dataclass(frozen=True, slots=True)
class Progress:
    losses: tuple[float, ...]  # one per epoch
    seconds: float
    peak_memory_mb: float | None  # of the GPU


def device() -> torch.device:
    """The GPU if there is one. The service and the tests ask for the CPU with `CUDA_VISIBLE_DEVICES=`."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seeded(seed: int) -> torch.Generator:
    """Fix every source of chance of PyTorch. The same seed gives the same weights, also on the GPU."""
    # Without this variable, CUDA refuses to repeat a product of matrices.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # untyped in PyTorch
    return torch.Generator().manual_seed(seed)


def shuffled(places: Tensor, size: int, generator: torch.Generator) -> tuple[Tensor, ...]:
    """Split the places into batches, in random order."""
    order = places[torch.randperm(len(places), generator=generator)]
    return tuple(order[start : start + size] for start in range(0, len(order), size))


def train[B](
    network: nn.Module,
    batches: Callable[[int], Sequence[B]],
    loss: Callable[[B], Tensor | None],
    recipe: Recipe,
    after: Callable[[B], None] | None = None,
) -> Progress:
    """Visit `batches(epoch)` in order, and leave the network ready to score.

    A batch without targets has no loss, but `after` still sees it.
    """
    started, losses = time.perf_counter(), list[float]()
    on_gpu = next(network.parameters()).device.type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    optimizer = torch.optim.AdamW(
        network.parameters(), recipe.learning_rate, weight_decay=recipe.weight_decay
    )
    network.train()
    for epoch in range(recipe.epochs):
        visited, found = batches(epoch), list[Tensor]()
        for place, batch in enumerate(visited):
            value = loss(batch)
            if value is not None:
                if recipe.schedule == "one_cycle":
                    part, momentum = _one_cycle(epoch * len(visited) + place, recipe.epochs * len(visited))
                    optimizer.param_groups[0].update(lr=part * recipe.learning_rate, betas=(momentum, 0.999))
                optimizer.zero_grad(set_to_none=True)
                torch.autograd.backward(value)
                nn.utils.clip_grad_norm_(network.parameters(), recipe.clip)
                optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # PyTorch leaves its argument untyped
                found.append(value.detach())
            if after is not None:
                after(batch)
        if not found:
            raise ValueError(f"no batch of epoch {epoch} has a target to learn from")
        losses.append(float(torch.stack(found).mean()))
        if not math.isfinite(losses[-1]):
            raise FloatingPointError(f"the loss of epoch {epoch} is not a number: {losses[-1]}")
    network.eval()
    peak = torch.cuda.max_memory_allocated() / 2**20 if on_gpu else None
    return Progress(tuple(losses), time.perf_counter() - started, peak)


def report(
    network: nn.Module, stages: Sequence[Progress], started: float, diagnostics: Mapping[str, float]
) -> FitReport:
    """Sum up a training of one or more stages. Its losses are the ones of the last."""
    memory = [stage.peak_memory_mb for stage in stages if stage.peak_memory_mb is not None]
    return FitReport(
        epochs=len(stages[-1].losses),
        losses=stages[-1].losses,
        parameters=sum(one.numel() for one in network.parameters() if one.requires_grad),
        seconds=time.perf_counter() - started,
        peak_memory_mb=max(memory, default=None),
        diagnostics=diagnostics,
    )


def _one_cycle(step: int, steps: int) -> tuple[float, float]:
    """Return the part of the top rate and the momentum of a step: up during the first 15 %, and then down.

    They are the ones of `OneCycleLR` in PyTorch. That class has to know the total beforehand and fails on
    one step more, and here an epoch that draws its batches again may bring one more or one less.
    """
    top = 0.15 * steps - 1
    if step <= top:
        return _eased(1 / 25, 1, step / top), _eased(0.95, 0.85, step / top)
    rest = (step - top) / (steps - 1 - top)
    return _eased(1, 1 / 25e4, rest), _eased(0.85, 0.95, rest)


def _eased(start: float, end: float, part: float) -> float:
    """Go from one value to the other along half a cosine."""
    return end + (start - end) * (1 + math.cos(math.pi * part)) / 2
