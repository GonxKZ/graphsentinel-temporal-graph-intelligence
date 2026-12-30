"""The losses, against values worked out by hand and against a problem whose answer is known."""

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from graphsentinel.nn.losses import LossName, correction, cross_entropy, focal, illicit_weight

type Loss = Callable[[Tensor, Tensor, Tensor | None], Tensor]
LOSSES: dict[str, Loss] = {
    "cross_entropy": cross_entropy,
    "weighted": lambda logits, illicit, known: cross_entropy(logits, illicit, known, weight=7.0),
    "focal": focal,
}


def logit(probability: float) -> float:
    return math.log(probability / (1 - probability))


def test_they_give_the_values_worked_out_by_hand() -> None:
    logits = torch.tensor([logit(0.9), logit(0.2)], dtype=torch.float64)
    illicit = torch.tensor([True, False])
    plain = [-math.log(0.9), -math.log(0.8)]
    assert cross_entropy(logits, illicit).item() == pytest.approx(sum(plain) / 2)
    assert cross_entropy(logits, illicit, weight=3).item() == pytest.approx((3 * plain[0] + plain[1]) / 2)
    hard = [0.25 * 0.1**2 * plain[0], 0.75 * 0.2**2 * plain[1]]
    assert focal(logits, illicit).item() == pytest.approx(sum(hard) / 2)


@pytest.mark.parametrize("name", LOSSES)
def test_an_unknown_class_is_never_read(name: str) -> None:
    known = torch.tensor([True, False, True, False])
    found = list[tuple[Tensor, Tensor]]()
    for behind in (False, True):  # what is written where nobody knows the class
        logits = torch.tensor([0.3, -2.0, 1.5, 4.0], dtype=torch.float64, requires_grad=True)
        illicit = torch.tensor([True, behind, False, behind])
        value = LOSSES[name](logits, illicit, known)
        found.append((value, torch.autograd.grad(value, logits)[0]))
    (first, slope), (second, _) = found
    assert first.item() == second.item()
    assert torch.equal(slope == 0, ~known)


@pytest.mark.parametrize("name", LOSSES)
def test_a_very_sure_network_still_gets_a_gradient_that_is_a_number(name: str) -> None:
    logits = torch.tensor([200.0, -200.0, 200.0, -200.0], requires_grad=True)
    value = LOSSES[name](logits, torch.tensor([True, True, False, False]), None)
    (slope,) = torch.autograd.grad(value, logits)
    assert math.isfinite(value.item())
    assert torch.isfinite(slope).all()
    assert (slope[1:3] != 0).all()  # the two that are wrong


@pytest.mark.parametrize(("name", "expected"), [("root_weighted", 3.0), ("weighted", 9.0)])
def test_the_weight_comes_from_the_balance_of_the_classes(name: LossName, expected: float) -> None:
    illicit = torch.tensor([True] * 10 + [False] * 90)
    assert illicit_weight(name, illicit) == pytest.approx(expected)


@pytest.mark.parametrize("name", ["cross_entropy", "focal"])
def test_the_other_losses_need_no_correction(name: LossName) -> None:
    assert correction(illicit_weight(name, torch.tensor([True, False, False]))) == 0


@pytest.mark.parametrize("illicit", [False, True])
def test_only_a_weight_needs_the_two_classes(illicit: bool) -> None:
    one_class = torch.full((4,), illicit)
    assert illicit_weight("cross_entropy", one_class) == 1
    with pytest.raises(ValueError, match="two classes"):
        illicit_weight("weighted", one_class)


@pytest.mark.parametrize("name", ["root_weighted", "weighted"])
def test_the_correction_gives_back_the_logits_of_the_loss_without_weights(name: LossName) -> None:
    """Three groups that no column tells apart: the best logit of each is the one of its proportion."""
    sizes, guilty = torch.tensor([50, 200, 1000]), torch.tensor([25, 10, 5])
    group = torch.arange(3).repeat_interleave(sizes)
    place = torch.arange(1250) - torch.tensor([0, 50, 250]).repeat_interleave(sizes)
    illicit = place < guilty[group]
    weight = illicit_weight(name, illicit)
    logits = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    for _ in range(50):  # Newton: the loss is convex and each group goes on its own
        value = cross_entropy(logits[group], illicit, weight=weight)
        (slope,) = torch.autograd.grad(value, logits, create_graph=True)
        (bend,) = torch.autograd.grad(slope.sum(), logits)
        logits = (logits - (slope / bend).clamp(-1, 1)).detach().requires_grad_()
    expected = torch.log(guilty.double() / (sizes - guilty))
    assert (logits - expected).abs().min() > 0.5  # the weight had moved them all
    torch.testing.assert_close(logits + correction(weight), expected, rtol=0, atol=1e-9)
