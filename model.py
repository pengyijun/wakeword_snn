"""The wake-word SpikeCNN model.

Assembles the spiking blocks from ``layers`` into the two-layer convolutional
SNN described in the paper (Conv64 + Conv32 + 100-unit FC, IF neurons in three
places).
"""

import torch
import torch.nn as nn

from spikingjelly.activation_based import layer

from layers import make_if_node, ConvSpikeBlock


NUM_CLASSES = 9

# Input feature shape per sample: [1, 98, 40] (1 channel, 98 time frames, 40 MFCC).
INPUT_FRAMES = 98
INPUT_FEATURES = 40


class SpikeCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES,
                 input_frames=INPUT_FRAMES, input_features=INPUT_FEATURES):
        super().__init__()

        # Conv1: 64 filters, kernel 20 x 8, followed by 3x3 / stride 3 pooling.
        self.conv_block1 = ConvSpikeBlock(
            in_channels=1,
            out_channels=64,
            kernel_size=(20, 8),
            pool=3,
        )

        # Conv2: 32 filters, kernel 10 x 4 (no pooling).
        self.conv_block2 = ConvSpikeBlock(
            in_channels=64,
            out_channels=32,
            kernel_size=(10, 4),
            pool=None,
        )

        # Compute the FC input dimension using only the stateless conv/pool
        # layers (not bn/sn). This leaves no neuron state or running stats to
        # reset here, so the first functional.reset_net() call happens during
        # training with the fully-built model (all IF modules present).
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 1, input_frames, input_features)
            dummy = self.conv_block1.conv(dummy)
            dummy = self.conv_block1.pool(dummy)
            dummy = self.conv_block2.conv(dummy)
            self.flatten_dim = dummy.numel()

        # FC: 100 hidden units + IF, then the output layer.
        self.fc1 = layer.Linear(self.flatten_dim, 100, step_mode="m")
        self.sn3 = make_if_node()
        self.fc_out = layer.Linear(100, num_classes, step_mode="m")

    def forward(self, x):
        # x: [T, B, 1, H, W]
        #
        # Every layer below is multi-step (step_mode="m"), so the time
        # dimension T is kept intact end to end, and the IF neurons carry
        # their membrane potential across the T timesteps.

        x = self.conv_block1(x)
        x = self.conv_block2(x)

        # Flatten spatial+channel dims: [T, B, C, H, W] -> [T, B, C*H*W]
        x = torch.flatten(x, start_dim=2)

        x = self.fc1(x)
        x = self.sn3(x)

        # Output (membrane/synaptic readout, no output spikes needed).
        x = self.fc_out(x)

        return x
