"""
network.py  -  Residual coordinate field MLP: 2-in, 3-out. from Hongyu Zheng
"""

import torch
import torch.nn as nn


class DisplacementField3D(nn.Module):
    """
    Coordinate-MLP that maps normalized (h, w) pixel positions to
    pixel-space residual coordinates (drow, dcol, ddepth).

    Architecture: MLP with ReLU activations between hidden layers and
    no final activation, identical in style to the 2-D DisplacementField
    used in the legacy pipeline.

    Args:
        hidden_list      : list of hidden layer widths, default [64, 64, 64]
        zero_init_output : when True, initialize the last layer to exact zeros
                           so a fresh model starts from zero residuals.
    """

    def __init__(self, hidden_list=None, zero_init_output=False):
        super().__init__()
        if hidden_list is None:
            hidden_list = [64, 64, 64]

        dims = [2] + list(hidden_list) + [3]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

        if zero_init_output:
            last = self.net[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, x):
        """x: (N, 2) normalized coords -> (N, 3) residual coordinates."""
        return self.net(x)
