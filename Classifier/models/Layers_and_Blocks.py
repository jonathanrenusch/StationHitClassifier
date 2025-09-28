"""
This file contains custom layers for the PyTorch model.
It includes a pyramid dense layer and a simple 1D convolutional layer.
The pyramid dense layer is designed to create a pyramid-like structure of fully connected layers,
with batch normalization and dropout applied at each layer.
Author: Davide Di Croce & Jonathan Renusch
Date: 2025-15-04
"""

import torch
from torch import nn
from torch.nn import (
    Linear,
    ReLU,
    Sequential,
    BatchNorm1d,
    LayerNorm,
    Dropout,
    Sigmoid,
)


class PyramidDenseLayer(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = -1,
        out_channels: int = 1,
        hidden_channels: int = 1024,
        dense_act: torch.nn.Module = ReLU(),
        dropout: float = 0.3,
        final_sigmoid: bool = False,
        n_layers: int = 3,
    ):
        super(PyramidDenseLayer, self).__init__()
        self.dense = Sequential(
            BatchNorm1d(in_channels),
            Linear(in_channels, hidden_channels),
            Dropout(dropout),
            dense_act,
        )

        if n_layers > 2:
            batch_norm = [
                BatchNorm1d(int(hidden_channels / (2 ** (idx - 1)))) for idx in range(1, n_layers)
            ]
            linear_list = [
                Linear(
                    int(hidden_channels / (2 ** (idx - 1))),
                    int(hidden_channels / (2**idx)),
                )
                for idx in range(1, n_layers)
            ]

            for idx in range(n_layers - 1):
                # print(idx)
                self.dense.append(batch_norm[idx])
                self.dense.append(linear_list[idx])
                self.dense.append(Dropout(dropout))
                self.dense.append(dense_act)

            self.dense.append(BatchNorm1d(int(hidden_channels / (2 ** (n_layers - 1)))))
            self.dense.append(Linear(int(hidden_channels / (2 ** (n_layers - 1))), out_channels))
            if final_sigmoid:
                self.dense.append(Sigmoid())
        else:
            self.dense.append(BatchNorm1d(hidden_channels))
            self.dense.append(Linear(hidden_channels, out_channels))
            if final_sigmoid:
                self.dense.append(Sigmoid())

    def forward(self, x):
        return self.dense(x)


class PyramidDenseLayer_v2(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = -1,
        out_channels: int = 1,
        hidden_channels: int = 1024,
        dense_act: torch.nn.Module = ReLU(),
        dropout: float = 0.3,
        final_sigmoid: bool = False,
        n_layers: int = 3,
    ):
        super(PyramidDenseLayer_v2, self).__init__()

        # special case if n_layers == 1
        if n_layers == 1:
            self.dense = Sequential(
                BatchNorm1d(in_channels),
                Linear(in_channels, out_channels),
                Dropout(dropout),
                dense_act,
            )
        # every other case
        else:
            self.dense = Sequential(
                LayerNorm(in_channels),
                Linear(in_channels, hidden_channels),
                Dropout(dropout),
                dense_act,
            )
            if n_layers > 2:
                batch_norm = [
                    BatchNorm1d(int(hidden_channels / (2 ** (idx - 1))))
                    for idx in range(1, n_layers - 1)
                ]
                linear_list = [
                    Linear(
                        int(hidden_channels / (2 ** (idx - 1))),
                        int(hidden_channels / (2**idx)),
                    )
                    for idx in range(1, n_layers)
                ]

                for idx in range(n_layers - 2):
                    # print(idx)
                    self.dense.append(batch_norm[idx])
                    self.dense.append(linear_list[idx])
                    self.dense.append(Dropout(dropout))
                    self.dense.append(dense_act)

                self.dense.append(BatchNorm1d(int(hidden_channels / (2 ** (n_layers - 2)))))
                self.dense.append(
                    Linear(int(hidden_channels / (2 ** (n_layers - 2))), out_channels)
                )
                # self.dense.append(Dropout(dropout))
                # self.dense.append(dense_act)
                if final_sigmoid:
                    self.dense.append(Sigmoid())
            else:
                self.dense.append(BatchNorm1d(hidden_channels))
                self.dense.append(Linear(hidden_channels, out_channels))
                if final_sigmoid:
                    self.dense.append(Sigmoid())

    def forward(self, x):
        return self.dense(x)


class PyramidDenseLayer_v3(torch.nn.Module):
    def __init__(
        self,
        in_channels: int = -1,
        out_channels: int = 1,
        hidden_channels: int = 1024,
        dense_act: torch.nn.Module = ReLU(),
        dropout: float = 0.3,
        final_sigmoid: bool = False,
        n_layers: int = 3,
    ):
        super(PyramidDenseLayer_v3, self).__init__()

        # special case if n_layers == 1
        if n_layers == 1:
            self.dense = Sequential(
                LayerNorm(in_channels),
                Linear(in_channels, out_channels),
                Dropout(dropout),
                dense_act,
            )
        # every other case
        else:
            self.dense = Sequential(
                LayerNorm(in_channels),
                Linear(in_channels, hidden_channels),
                Dropout(dropout),
                dense_act,
            )
            if n_layers > 2:
                batch_norm = [
                    LayerNorm(int(hidden_channels / (2 ** (idx - 1))))
                    for idx in range(1, n_layers - 1)
                ]
                linear_list = [
                    Linear(
                        int(hidden_channels / (2 ** (idx - 1))),
                        int(hidden_channels / (2**idx)),
                    )
                    for idx in range(1, n_layers)
                ]

                for idx in range(n_layers - 2):
                    # print(idx)
                    self.dense.append(batch_norm[idx])
                    self.dense.append(linear_list[idx])
                    self.dense.append(Dropout(dropout))
                    self.dense.append(dense_act)

                self.dense.append(LayerNorm(int(hidden_channels / (2 ** (n_layers - 2)))))
                self.dense.append(
                    Linear(int(hidden_channels / (2 ** (n_layers - 2))), out_channels)
                )
                # self.dense.append(Dropout(dropout))
                # self.dense.append(dense_act)
                if final_sigmoid:
                    self.dense.append(Sigmoid())
            else:
                self.dense.append(LayerNorm(hidden_channels))
                self.dense.append(Linear(hidden_channels, out_channels))
                if final_sigmoid:
                    self.dense.append(Sigmoid())

    def forward(self, x):
        return self.dense(x)


class Simple1Convolution(nn.Module):
    def __init__(
        self,
        input_channels: int = 6,
        num_conv_layers: int = 2,
        conv_filters: int = 32,
        conv_kernel_size: int = 3,
        conv_activation: torch.nn.Module = ReLU(),
        conv_dropout_rate: float = 0.2,
    ):
        """
        Initializes the Simple1DCNN class in PyTorch.

        Args:
            input_channels (int): Number of input channels.
            num_conv_layers (int): Number of convolutional layers.
            conv_filters (int): Number of filters in each convolutional layer.
            conv_kernel_size (int): Kernel size of the convolutional layers.
            conv_activation (torch.nn.Module): Activation function to use after each convolutional layer.
            conv_dropout_rate (float): Dropout rate to use after each convolutional layer.
        """
        super(Simple1Convolution, self).__init__()

        self.conv_layers = nn.ModuleList()
        in_channels = input_channels
        for _ in range(num_conv_layers):
            conv_layer = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=conv_filters,
                    kernel_size=conv_kernel_size,
                    padding="same",
                ),
                nn.BatchNorm1d(conv_filters),
                conv_activation,
                nn.Dropout(conv_dropout_rate),
            )
            self.conv_layers.append(conv_layer)
            in_channels = conv_filters

        self.flatten = nn.Flatten()

    def forward(self, x):
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        return x


class CostumEdgeConvLayer(nn.Module):
    def __init__(self, nn, aggregation="mean", add_self_loops=True):
        """
        Args:
            nn: A neural network module for edge updates.
            aggregation: The type of aggregation to perform ("mean", "max", "sum").
            add_self_loops: Whether to add self-loops to the edge index.
        """
        super(CostumEdgeConvLayer, self).__init__()
        self.nn = nn
        self.aggregation = aggregation
        self.add_self_loops = add_self_loops

    def forward(self, x, edge_index):
        # Avoid dynamic unpacking for ONNX compatibility
        row = edge_index[0]
        col = edge_index[1]

        # Add self-loops if required
        if self.add_self_loops:
            self_loops = torch.arange(x.size(0), device=x.device).unsqueeze(0).repeat(2, 1)
            edge_index = torch.cat([edge_index, self_loops], dim=1)
            row = edge_index[0]
            col = edge_index[1]

        # Create edge features
        edge_features = torch.cat([x[row], x[col]], dim=-1)

        # Pass edge features through the neural network
        edge_out = self.nn(edge_features)  # [num_edges, hidden_dim]

        # Initialize the output tensor
        aggregated_out = torch.zeros((x.size(0), edge_out.size(1)), device=x.device)

        # Perform the aggregation based on the specified type
        if self.aggregation == "mean":
            # Aggregate using scatter_add
            aggregated_out = torch.zeros((x.size(0), edge_out.size(1)), device=x.device)
            aggregated_out.scatter_add_(0, row.unsqueeze(-1).expand_as(edge_out), edge_out)
            # Compute counts for mean aggregation
            counts = torch.zeros(x.size(0), device=x.device)
            counts.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))
            aggregated_out = aggregated_out / counts.clamp(min=1).unsqueeze(-1)
        elif self.aggregation == "max":
            # Aggregate using scatter_max
            aggregated_out = torch.full(
                (x.size(0), edge_out.size(1)), float("-inf"), device=x.device
            )
            aggregated_out = torch.maximum(
                aggregated_out, torch.zeros_like(aggregated_out)
            )  # Prevent inf issues
            aggregated_out.scatter_(0, row.unsqueeze(-1).expand_as(edge_out), edge_out)
        elif self.aggregation == "sum":
            # Aggregate using scatter_add
            aggregated_out.scatter_add_(0, row.unsqueeze(-1).expand_as(edge_out), edge_out)
        else:
            raise ValueError(f"Unsupported aggregation type: {self.aggregation}")

        return aggregated_out


class Edge_ResidualBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        dropout,
        aggr="mean",
        add_self_loops=True,
        activation=ReLU(),
    ):
        super(Edge_ResidualBlock, self).__init__()
        self.project = (
            Linear(in_channels, hidden_channels) if in_channels != hidden_channels else None
        )
        self.edge_conv1 = CostumEdgeConvLayer(
            nn.Sequential(
                Linear(2 * hidden_channels, hidden_channels),
                nn.ReLU(),
                Linear(hidden_channels, hidden_channels),
            ),
            aggregation=aggr,
            add_self_loops=add_self_loops,
        )

        self.edge_conv2 = CostumEdgeConvLayer(
            nn.Sequential(
                Linear(2 * hidden_channels, hidden_channels),
                nn.ReLU(),
                Linear(hidden_channels, hidden_channels),
            ),
            aggregation=aggr,
            add_self_loops=add_self_loops,
        )
        self.activation = activation
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x, edge_index):
        if self.project is not None:
            x = self.project(x)
        identity = x
        edge_out1 = self.activation(self.edge_conv1(x, edge_index))
        edge_out2 = self.edge_conv2(edge_out1, edge_index)
        edge_out2 = self.dropout(edge_out2)
        return identity + edge_out2
