from __future__ import annotations

import torch
from torch import nn


class PositionMLP(nn.Module):

    def __init__(
        self,
        input_dim: int = 12,
        hidden1: int = 64,
        hidden2: int = 32,
        activation: str = "clipped_relu",
    ):

        super().__init__()

        def make_activation():

            if activation == "clipped_relu":

                return nn.Hardtanh(
                    min_val=0.0,
                    max_val=1.0,
                )

            if activation == "relu":

                return nn.ReLU()

            raise ValueError(activation)

        self.network = nn.Sequential(

            nn.Linear(input_dim, hidden1),

            make_activation(),

            nn.Linear(hidden1, hidden2),

            make_activation(),

            nn.Linear(hidden2, 1),
        )

    def forward(self, x):

        return self.network(x).squeeze(-1)
