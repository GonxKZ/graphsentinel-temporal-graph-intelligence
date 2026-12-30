"""The loop that trains every network, checked on a line whose slope and height are known."""

from collections.abc import Callable, Sequence
from itertools import accumulate
from typing import Literal

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor, nn

from graphsentinel.nn.training import Progress, Recipe, seeded, shuffled, train

type Batch = tuple[Tensor, Tensor]
SCHEDULES: tuple[Literal["constant", "one_cycle"], ...] = ("constant", "one_cycle")


def line(points: int = 64) -> Batch:
    x = torch.linspace(-1, 1, points, dtype=torch.float64)[:, None]
    return x, 2 * x + 1


def straight() -> nn.Linear:
    seeded(0)
    return nn.Linear(1, 1).double()


def error(network: nn.Module) -> Callable[[Batch], Tensor]:
    return lambda batch: nn.functional.mse_loss(network(batch[0]), batch[1])


def recipe(
    epochs: int, schedule: Literal["constant", "one_cycle"] = "constant", rate: float = 0.05
) -> Recipe:
    return Recipe(epochs=epochs, learning_rate=rate, weight_decay=0, schedule=schedule)


def split(batch: Batch, sizes: Sequence[int]) -> list[Batch]:
    ends = zip(accumulate(sizes), sizes, strict=True)
    return [(batch[0][end - size : end], batch[1][end - size : end]) for end, size in ends]


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("batches", [1, 8])
def test_it_learns_from_everything_at_once_and_from_batches(
    batches: int, schedule: Literal["constant", "one_cycle"]
) -> None:
    network, data = straight(), line()
    generator = seeded(0)

    def drawn(_: int) -> list[Batch]:
        places = shuffled(torch.arange(64), 64 // batches, generator)
        return [(data[0][one], data[1][one]) for one in places]

    progress = train(network, drawn, error(network), recipe(400 // batches, schedule))
    height, slope = network.bias.item(), network.weight.item()
    assert (height, slope) == pytest.approx((1, 2), abs=0.02)
    assert len(progress.losses) == 400 // batches
    assert progress.losses[-1] < 1e-3 < progress.losses[0]


def test_one_cycle_takes_the_same_steps_as_pytorch() -> None:
    """Written again with the scheduler of PyTorch, which needs to know every step beforehand."""
    ours, theirs, batches = straight(), straight(), split(line(), [16, 16, 32])
    chosen = Recipe(epochs=9, learning_rate=0.05, weight_decay=0.1, clip=0.5, schedule="one_cycle")
    train(ours, lambda _: batches, error(ours), chosen)

    optimizer = torch.optim.AdamW(theirs.parameters(), 0.05, weight_decay=0.1)
    rate = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.05, total_steps=27, pct_start=0.15)
    for _ in range(9):
        for batch in batches:
            optimizer.zero_grad()
            torch.autograd.backward(error(theirs)(batch))
            nn.utils.clip_grad_norm_(theirs.parameters(), 0.5)
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # PyTorch leaves its argument untyped
            rate.step()
    for one, other in zip(ours.parameters(), theirs.parameters(), strict=True):
        torch.testing.assert_close(one, other, rtol=1e-12, atol=0)


def test_each_epoch_brings_its_own_batches_and_not_always_as_many() -> None:
    network, sizes, asked = straight(), ([64], [16] * 4, [32, 32]), list[int]()

    def batches(epoch: int) -> list[Batch]:
        asked.append(epoch)
        return split(line(), sizes[epoch])

    progress = train(network, batches, error(network), recipe(3, "one_cycle"))
    assert asked == [0, 1, 2]  # drawing them can be slow: they are not asked for only to count them
    assert len(progress.losses) == 3


@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_batch_without_targets_teaches_nothing_but_is_still_seen(
    schedule: Literal["constant", "one_cycle"],
) -> None:
    network, (empty, full), seen = straight(), split(line(), [32, 32]), list[Batch]()
    before = [one.detach().clone() for one in network.parameters()]
    moved = list[bool]()

    def after(batch: Batch) -> None:
        seen.append(batch)
        moved.append(
            any(bool((one != old).any()) for one, old in zip(network.parameters(), before, strict=True))
        )

    train(
        network,
        lambda _: [empty, full],
        lambda batch: None if batch is empty else error(network)(batch),
        recipe(1, schedule),
        after,
    )
    assert [batch is empty for batch in seen] == [True, False]
    assert moved == [False, True]


def test_an_epoch_without_any_target_is_not_a_loss_of_zero() -> None:
    network = straight()
    with pytest.raises(ValueError, match="epoch 0"):
        train(network, lambda _: [line()], lambda _: None, recipe(1))


def test_a_loss_that_is_not_a_number_stops_the_training() -> None:
    network, (x, y) = straight(), line()
    broken = (x, torch.where(y > 2, torch.nan, y))
    with pytest.raises(FloatingPointError, match="epoch 0"):
        train(network, lambda _: [broken], error(network), recipe(5))


def test_a_huge_gradient_is_cut_before_it_counts() -> None:
    """AdamW divides by the size of the gradients it remembers: an outlier without a cut stops the rest."""
    x, y = line()
    batches = [(x, 1e6 * y), *([(x, y)] * 200)]
    cut, uncut = straight(), straight()
    train(cut, lambda _: batches, error(cut), Recipe(epochs=1, learning_rate=0.05, weight_decay=0, clip=1))
    train(
        uncut, lambda _: batches, error(uncut), Recipe(epochs=1, learning_rate=0.05, weight_decay=0, clip=1e9)
    )
    assert error(cut)((x, y)).item() < 0.01 < error(uncut)((x, y)).item()


def test_dropout_works_while_it_trains_and_not_afterwards() -> None:
    seeded(0)
    network = nn.Sequential(nn.Dropout(0.5), nn.Linear(1, 1)).double()
    network.eval()
    states = list[bool]()

    def loss(batch: Batch) -> Tensor:
        states.append(network.training)
        return error(network)(batch)

    train(network, lambda _: [line()], loss, recipe(2))
    assert states == [True, True]
    assert not network.training


def learnt(seed: int) -> tuple[Progress, list[Tensor]]:
    generator, data = seeded(seed), line()
    network = nn.Sequential(nn.Linear(1, 8), nn.Dropout(0.5), nn.Linear(8, 1)).double()
    progress = train(
        network,
        lambda _: [(data[0][one], data[1][one]) for one in shuffled(torch.arange(64), 16, generator)],
        error(network),
        recipe(3),
    )
    return progress, [one.detach() for one in network.parameters()]


def test_the_seed_decides_the_weights() -> None:
    (first, weights), (second, again), (_, other) = learnt(0), learnt(0), learnt(1)
    assert first.losses == second.losses
    assert all(torch.equal(one, same) for one, same in zip(weights, again, strict=True))
    assert not any(torch.equal(one, changed) for one, changed in zip(weights, other, strict=True))


def test_shuffled_visits_every_place_once_in_batches_of_that_size() -> None:
    places = torch.arange(100, 123)
    found = shuffled(places, 10, seeded(0))
    assert [len(batch) for batch in found] == [10, 10, 3]
    assert not torch.equal(torch.cat(found), places)
    assert torch.equal(torch.sort(torch.cat(found)).values, places)


@pytest.mark.parametrize(
    "wrong",
    [
        {"epochs": 0},
        {"learning_rate": 0},
        {"weight_decay": -1},
        {"clip": 0},
        {"schedule": "cosine"},
    ],
)
def test_a_recipe_without_a_meaning_is_rejected(wrong: dict[str, object]) -> None:
    (field,) = wrong
    with pytest.raises(ValidationError, match=field):
        Recipe.model_validate({"epochs": 1, "learning_rate": 0.1, "weight_decay": 0, **wrong})
