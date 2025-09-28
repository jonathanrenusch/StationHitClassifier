"""
This file contains the FourierEdgeCNNModel, which is a graph neural network model
that combines Fourier encoding with edge convolution layers. The model is designed for compatibility 
with ONNX. 
Author: Davide Di Croce & Jonathan Renusch
Date: 2025-15-04
"""

import torch
from Classifier.models.Encodings_Normalization import normalize_percentiles
from Classifier.models.Layers_and_Blocks import Edge_ResidualBlock
from torch.nn import Linear, ReLU
from torch.nn import Linear


from Classifier.models.Encodings_Normalization import (
    fourier_encode,
    normalize_percentiles,
)


class FourierEdgeCNNModel(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        num_blocks: int = 2,
        min_hidden_ch: int = 64,
        dense_layers: int = 3,
        min_dense_nodes: int = 512,
        fourier_scales: list = [-3, -2, -1, 0, 1, 2, 3],
        fourier_base: int = 3,
        normalization_stats: dict | None = None,
        aggr: str = "mean",
        dropout_block: float = 0.2,
        dropout_dense: float = 0.2,
        activation_dense: torch.nn.Module = ReLU(),
        activation_block: torch.nn.Module = ReLU(),
        variables_to_normalize: dict | None = None,
        variables_to_normalize_mean: dict | None = None,
        variables_to_normalize_max: dict | None = None,
    ):
        super(FourierEdgeCNNModel, self).__init__()

        self.fourier_scales = fourier_scales
        self.fourier_base = fourier_base

        # Fourier-encoded input feature dimension
        self.fourier_dim = len(self.fourier_scales) * 2 * in_channels

        # Define hidden channels and dense layers
        hidden_channels = [min_hidden_ch * (2**i) for i in range(num_blocks)]
        dense_layer_nodes = [min_dense_nodes * (4**i) for i in reversed(range(dense_layers))]
        self.variables_to_normalize = variables_to_normalize
        self.variables_to_normalize_mean = variables_to_normalize_mean
        self.variables_to_normalize_max = variables_to_normalize_max
        self.activation_dense = activation_dense
        self.activation_sage = activation_block

        # Define SAGEResidualBlock layers
        self.blocks = torch.nn.ModuleList(
            [
                Edge_ResidualBlock(
                    in_channels=self.fourier_dim if i == 0 else hidden_channels[i - 1],
                    hidden_channels=hidden_channels[i],
                    aggr=aggr,
                    dropout=dropout_block,
                    activation=activation_block,
                )
                for i in range(num_blocks)
            ]
        )

        # Define dense layers
        self.fcs = torch.nn.ModuleList()
        input_size = hidden_channels[-1]  # Output of the last SAGE block
        for nodes in dense_layer_nodes:
            self.fcs.append(Linear(input_size, nodes))
            input_size = nodes

        # Final classification layer
        self.fc_final = Linear(input_size, 1)
        self.dropout = torch.nn.Dropout(dropout_dense)

        # Normalization statistics for input features
        self.normalization_stats = normalization_stats

    def forward(self, x, edge_index):
        """Forward pass of the model."""
        if self.normalization_stats is not None:
            x = normalize_percentiles(
                x,
                self.normalization_stats,
                self.variables_to_normalize,
                self.variables_to_normalize_mean,
                self.variables_to_normalize_max,
            )

        x = fourier_encode(x, fourier_scales=self.fourier_scales, fourier_base=self.fourier_base)

        for block in self.blocks:
            x = block(x, edge_index)

        for fc in self.fcs:
            x = self.activation_dense(fc(x))
            x = self.dropout(x)

        x = self.fc_final(x)
        return x
