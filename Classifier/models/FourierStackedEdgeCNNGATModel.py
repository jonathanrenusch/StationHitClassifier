"""
This file contains the FourierStackedEdgeCNNGATModel, which is highly performant and based on some 
Pytorch Geometric models. It combines the EdgeCNN and GAT models to create a powerful
graph neural network for classification tasks. The model uses Fourier encoding for input features and
applies normalization to the input data. 

Author: Jonathan Renusch
Date: 2025-15-04
"""

import torch
from torch_geometric.nn.models import GAT, EdgeCNN
from torch.nn import ReLU, LeakyReLU


from Classifier.models.Encodings_Normalization import (
    fourier_encode,
    normalize_percentiles,
)
from Classifier.models.Layers_and_Blocks import PyramidDenseLayer_v3


class FourierStackedEdgeCNNGATModel(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = -1,
        gat_dropout: float = 0.3,
        dense_dropout: float = 0.3,
        edge_cnn_dropout: float = 0.3,
        hidden_edge_ccn_channels: int = 128,
        hidden_gat_channels: int = 64,
        n_gat_layers: int = 6,
        n_edge_cnn_layers: int = 6,
        n_hidden_dense_layers: int = 4,
        n_attention_heads: int = 4,
        n_hidden_dense_channels: int = 256,
        add_self_loops: bool = False,
        fourier_scales: list = [-1, 0, 1, 2, 3, 4],
        fourier_base: int = 2,
        # n_node_features: int = 12,
        n_node_features: int = 7,
        EdgeCNN_act: torch.nn.Module = ReLU(),
        GAT_act: torch.nn.Module = LeakyReLU(),
        Dense_act: torch.nn.Module = ReLU(),
        final_sigmoid: bool = True,
        normalization_stats: dict | None = None,
        variables_to_normalize: dict | None = None,
        variables_to_normalize_mean: dict | None = None,
        variables_to_normalize_max: dict | None = None,
    ):

        super(FourierStackedEdgeCNNGATModel, self).__init__()
        # Building graph attention network

        self.variables_to_normalize = variables_to_normalize
        self.normalization_stats = normalization_stats
        self.variables_to_normalize_mean = variables_to_normalize_mean
        self.variables_to_normalize_max = variables_to_normalize_max
        self.fourier_scales = fourier_scales
        self.fourier_base = fourier_base

        out_channels = n_node_features * 2 * len(fourier_scales)
        self.embedder = EdgeCNN(
            in_channels=in_channels,
            hidden_channels=hidden_edge_ccn_channels,
            num_layers=n_edge_cnn_layers,
            dropout=edge_cnn_dropout,
            out_channels=out_channels,
            act=EdgeCNN_act,
            # norm="BatchNorm",
            norm="LayerNorm",
        )

        self.gat = GAT(
            in_channels=in_channels,
            hidden_channels=hidden_gat_channels,
            num_layers=n_gat_layers,
            out_channels=out_channels,
            dropout=gat_dropout,
            act=GAT_act,
            # act = {"name":"LeakyReLU",'negative_slope': 0.2},
            # act = "ELU",
            # act_kwargs=(),
            # norm="BatchNorm",
            norm="LayerNorm",
            v2=True,
            heads=n_attention_heads,
            add_self_loops=add_self_loops,
        )
        # Buildling Dense layers
        # self.dense = PyramidDenseLayer(
        #     in_channels=out_channels,
        #     out_channels=1,
        #     hidden_channels=n_hidden_dense_channels,
        #     dense_act=Dense_act,
        #     dropout=dense_dropout,
        #     final_sigmoid=final_sigmoid,
        #     n_layers=n_hidden_dense_layers,
        # )
        self.dense = PyramidDenseLayer_v3(
            in_channels=out_channels,
            out_channels=1,
            hidden_channels=n_hidden_dense_channels,
            dense_act=Dense_act,
            dropout=dense_dropout,
            final_sigmoid=final_sigmoid,
            n_layers=n_hidden_dense_layers,
        )

    def forward(self, x: torch.tensor, edge_index: torch.tensor):
        if self.variables_to_normalize is not None:
            x = normalize_percentiles(
                x,
                self.normalization_stats,
                self.variables_to_normalize,
                self.variables_to_normalize_mean,
                self.variables_to_normalize_max,
            )
        x = fourier_encode(x, fourier_scales=self.fourier_scales, fourier_base=self.fourier_base)
        x = x + self.embedder(x, edge_index)
        x = x + self.gat(x, edge_index)
        return self.dense(x)
