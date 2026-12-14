"""Independent, identically structured inverse heads on one frozen feature batch."""

from collections.abc import Callable

import torch
from torch import nn


class VectorizedHeads:
    """Own stacked training parameters for buffer-free heads created by one factory.

    Construct on the intended device before creating the optimizer. The leading
    dimension indexes independent heads. Use the sum of per-head losses, and
    avoid operations such as global gradient clipping that couple the heads.
    """

    def __init__(self, factory: Callable[[], nn.Module], count: int):
        if count < 1:
            raise ValueError("At least one head is required")
        heads = [factory().train() for _ in range(count)]
        if any(list(head.buffers()) for head in heads):
            raise ValueError("Stateful buffers require a separate training path")
        self.params, _ = torch.func.stack_module_state(heads)
        self._template = heads[0]

    def parameters(self):
        return self.params.values()

    def __call__(self, *features):
        """Share all feature inputs, including optional None inputs, across the heads."""
        def predict(params):
            return torch.func.functional_call(self._template, params, features, strict=True)

        return torch.vmap(predict, randomness="different")(self.params)

    def head_state(self, index: int) -> dict[str, torch.Tensor]:
        """Export weights that can be loaded into one ordinary head."""
        return {name: value[index].detach().clone() for name, value in self.params.items()}
