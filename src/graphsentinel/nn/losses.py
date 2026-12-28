"""What a network minimises: functions of its logits, the classes and which of them are known.

A class that nobody knows is never read, not even to multiply it by zero.
"""

import math

import torch
from torch import Tensor
from torch.nn import functional


def cross_entropy(
    logits: Tensor, illicit: Tensor, known: Tensor | None = None, *, weight: float = 1
) -> Tensor:
    """Average -w*y*ln(p) - (1-y)*ln(1-p) over the known classes, where w is the weight of the illicit."""
    logits, wanted = _known(logits, illicit, known)
    return functional.binary_cross_entropy_with_logits(logits, wanted, pos_weight=logits.new_tensor(weight))


def focal(
    logits: Tensor, illicit: Tensor, known: Tensor | None = None, *, gamma: float = 2, alpha: float = 0.25
) -> Tensor:
    """Average -a*(1-q)^gamma*ln(q), where q is what the network gives to the true class.

    The factor a is alpha for the illicit and 1-alpha for the others. No constant gives back the
    probabilities afterwards: whoever learns with this loss has to calibrate.
    """
    logits, wanted = _known(logits, illicit, known)
    surprise = functional.binary_cross_entropy_with_logits(logits, wanted, reduction="none")
    miss = torch.sigmoid(torch.where(wanted > 0, -logits, logits))
    share = torch.where(wanted > 0, alpha, 1 - alpha)
    return (share * miss**gamma * surprise).mean()


def illicit_weight(loss: str, illicit: Tensor) -> float:
    """Return w for the loss of that name, from how many licit targets there are for each illicit one."""
    guilty = int(illicit.sum())
    ratio = (len(illicit) - guilty) / guilty
    return {"root_weighted": math.sqrt(ratio), "weighted": ratio}.get(loss, 1.0)


def correction(weight: float) -> float:
    """Return what has to be added to a logit that was learnt with that weight.

    The weighted loss is least where p_w/(1-p_w) = w*p/(1-p), and so logit(p) = logit(p_w) - ln(w).
    """
    return -math.log(weight)


def _known(logits: Tensor, illicit: Tensor, known: Tensor | None) -> tuple[Tensor, Tensor]:
    if known is not None:
        logits, illicit = logits[known], illicit[known]
    return logits, illicit.to(logits.dtype)
