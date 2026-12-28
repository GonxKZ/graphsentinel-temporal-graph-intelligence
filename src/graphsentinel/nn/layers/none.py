"""No messages: a perceptron on the columns of each transaction. The others have to beat it."""

from torch import Tensor, nn

from graphsentinel.nn.layers import LayerSpec


class Alone(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.own = nn.Linear(size, size)

    def forward(self, h: Tensor, source: Tensor, target: Tensor) -> Tensor:
        found: Tensor = self.own(h)
        return found


LAYER = LayerSpec(Alone, edges=False)
