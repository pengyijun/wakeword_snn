"""Reusable spiking building blocks for the wake-word SNN.

These wrap SpikingJelly's multi-step layers and IF neurons so that the model
definition stays clean and the neuron settings live in a single place.
"""

import torch
import torch.nn as nn

from spikingjelly.activation_based import neuron
from spikingjelly.activation_based import surrogate
from spikingjelly.activation_based import layer


def make_if_node():
    """IF neuron with soft reset (subtraction), ATan surrogate, multi-step."""
    return neuron.IFNode(
        v_threshold=1.0,
        v_reset=None,          # reset by subtraction (soft reset)
        surrogate_function=surrogate.ATan(),
        detach_reset=True,
        step_mode="m",
    )


class ConvSpikeBlock(nn.Module):
    """conv -> batch-norm -> IF spike -> (optional) max-pool.

    Everything is multi-step (step_mode="m"), so the leading time dimension T
    is preserved end to end.
    """

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, pool=None):
        super().__init__()

        self.conv = layer.Conv2d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, step_mode="m",
        )
        self.bn = layer.BatchNorm2d(out_channels, step_mode="m")
        self.sn = make_if_node()

        if pool is not None:
            self.pool = layer.MaxPool2d(
                kernel_size=pool, stride=pool, step_mode="m"
            )
        else:
            self.pool = None

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.sn(x)
        if self.pool is not None:
            x = self.pool(x)
        return x
