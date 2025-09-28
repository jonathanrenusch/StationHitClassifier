"""
This file contains the MultiheadEdgeConvAttentionModel class.
This class implements a multi-head edge convolutional neural network with attention mechanisms (The weights
of the different GNNs are not being shared!).

Author: Jonathan Renusch
Date: 2025-15-04
"""

import torch
from Classifier.models.Encodings_Normalization import (
    normalize_percentiles,
)

from torch.nn import Linear, ReLU, GELU, Dropout

import torch.nn as nn


from typing import Optional

from torch.nn import (
    GELU,
    Module,
    Dropout,
    ModuleList,
    Linear,
    LayerNorm,
)

from Classifier.models.Layers_and_Blocks import CostumEdgeConvLayer, PyramidDenseLayer_v3

from Classifier.models.Encodings_Normalization import (
    fourier_encode,
    normalize_percentiles,
)


class MultiHeadAttentionGNN(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        d_model: int | None = None,
        num_heads=6,
        dropout=0.1,
        flash_attn=True,
    ):
        """
        Multi-head attention mechanism.

        Args:
            d_model (int): Dimension of the model (input embedding size).
            num_heads (int): Number of attention heads.
        """
        super(MultiHeadAttentionGNN, self).__init__()

        if d_model == None:
            self.d_model = embedding_dim  # type: ignore
        else:
            self.d_model = d_model  # type: ignore

        assert self.d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_k = self.d_model // num_heads  # Dimension of each head's key/query/value
        self.flash_attn = flash_attn

        self.W_q = nn.Linear(embedding_dim, self.d_model)
        self.W_k = nn.Linear(embedding_dim, self.d_model)
        self.W_v = nn.Linear(embedding_dim, self.d_model)
        self.W_o = nn.Linear(self.d_model, embedding_dim)

        # nn.init.xavier_uniform_(self.W_q)
        # nn.init.xavier_uniform_(self.W_k)
        # nn.init.xavier_uniform_(self.W_v)
        # nn.init.xavier_uniform_(self.W_o)

        self.dropout = nn.Dropout(dropout)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Custommized Scaled dot-product attention.

        Args:
            Q (torch.Tensor): Query tensor (num_heads, seq_len, d_k).
            K (torch.Tensor): Key tensor (num_heads, seq_len, d_k).
            V (torch.Tensor): Value tensor (num_heads, seq_len, d_k).
            mask (torch.Tensor, optional): Mask to apply to attention scores.

        Returns:
            torch.Tensor: Output tensor (num_heads, seq_len, d_k).
            torch.Tensor: Attention weights (num_heads, seq_len, seq_len).
        """

        # TDOO: Investigate if you can also do this matrix multiplication using sparse matrices
        attn_scores = torch.matmul(Q, K.transpose(1, 2)) / math.sqrt(
            self.d_k
        )  # (num_heads, seq_len, seq_len)
        if mask is not None:
            for attn_score in attn_scores:
                attn_score = attn_score.masked_fill(~mask, -1e9)  # Apply mask

        attn_weights = torch.softmax(attn_scores, dim=-1)  # (num_heads, seq_len, seq_len)
        attn_weights = self.dropout(attn_weights)
        output = torch.matmul(attn_weights, V)  # (num_heads, seq_len, d_k)
        return output

    def split_heads(self, x, seq_len):
        """
        Split the input tensor into multiple heads.

        Args:
            x (torch.Tensor): Input tensor (seq_len, d_model).

        Returns:
            torch.Tensor: Split tensor (batch_size, num_heads, seq_len, d_k).
        """
        # TODO: Investigate if you can make this more memory efficient using .view()
        # see if you can do a similar implementation to with the MultiheadSAGE
        return x.reshape(self.num_heads, seq_len, self.d_k)

    def combine_heads(self, x, seq_len):
        """
        Combine the multiple heads into a single tensor.

        Args:
            x (torch.Tensor): Input tensor (batch_size, num_heads, seq_len, d_k).

        Returns:
            torch.Tensor: Combined tensor (batch_size, seq_len, d_model).
        """
        return x.contiguous().view(seq_len, self.d_model)

    def forward(self, Q, K, V, mask=None):
        """
        Forward pass of multi-head attention.

        Args:
            Q (torch.Tensor): Query tensor (seq_len, d_embedding).
            K (torch.Tensor): Key tensor (seq_len, d_embedding).
            V (torch.Tensor): Value tensor (seq_len, d_embedding).
            mask (torch.Tensor, optional): Mask to apply to attention scores.

        Returns:
            torch.Tensor: Output tensor (seq_len, d_embedding).
            torch.Tensor: Attention weights (for visualization/analysis, optional).
        """
        Q = self.W_q(Q)  # (seq_len, d_model)
        K = self.W_k(K)  # (seq_len, d_model)
        V = self.W_v(V)  # (seq_len, d_model)

        seq_len = Q.size(0)

        Q = self.split_heads(Q, seq_len)  # (num_heads, seq_len, d_k)
        K = self.split_heads(K, seq_len)  # (num_heads, seq_len, d_k)
        V = self.split_heads(V, seq_len)  # (num_heads, seq_len, d_k)

        if self.flash_attn:
            output = torch.nn.functional.scaled_dot_product_attention(
                Q, K, V, attn_mask=mask, dropout_p=self.dropout.p
            )
        else:
            output = self.scaled_dot_product_attention(
                Q, K, V, mask
            )  # (num_heads, seq_len, d_k), (num_heads, seq_len, seq_len)

        output = self.combine_heads(output, seq_len)  # (seq_len, d_model)
        output = self.W_o(output)  # (seq_len, embedding_dim)

        return output


class MultiheadCustomEdgeConv(Module):
    """MultiheadEdgeConv
    Performs mesEdgeConv passing with multiple heads in parallel.
    Warning: This is not a multihead attention mechanism, but a multihead GCN.
    Output dimension will be the concatenation of the output of each head (num_heads * out_channels).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        dropout: float,
        heads: int = 2,
        num_layers: int = 2,
        activation: torch.nn.Module = GELU(),
        out_channels: Optional[int] = None,
        multihead_ready: bool = False,
        aggr="mean",
        add_self_loops=True,
        #  jk: Optional[str] = None,
    ):
        super(MultiheadCustomEdgeConv, self).__init__()

        if multihead_ready:
            assert in_channels % heads == 0, "in_channels must be divisible by heads"

        if multihead_ready:
            d_head = in_channels // heads

        self.in_channels = in_channels
        self.d_head = d_head if multihead_ready else in_channels
        self.activation = activation
        self.multihead_ready = multihead_ready
        self.heads = heads
        self.dropout = Dropout(dropout)
        self.multiheadconvs = ModuleList()
        self.multiheadnorms = ModuleList()

        for _ in range(heads):
            self.convs = ModuleList()
            self.batch_norms = ModuleList()
            if num_layers > 1:
                self.batch_norms.append(LayerNorm(d_head))
                self.convs.append(
                    CostumEdgeConvLayer(
                        nn.Sequential(
                            Linear(2 * d_head, hidden_channels),
                            activation,
                            Linear(hidden_channels, hidden_channels),
                        ),
                        aggregation=aggr,
                        add_self_loops=add_self_loops,
                    )
                )
                if isinstance(in_channels, (tuple, list)):
                    in_channels = (hidden_channels, hidden_channels)
                else:
                    in_channels = hidden_channels

                for _ in range(num_layers - 2):
                    self.batch_norms.append(LayerNorm(in_channels))
                    self.convs.append(
                        CostumEdgeConvLayer(
                            nn.Sequential(
                                Linear(2 * in_channels, hidden_channels),
                                activation,
                                Linear(hidden_channels, hidden_channels),
                            ),
                            aggregation=aggr,
                            add_self_loops=add_self_loops,
                        )
                    )
                    if isinstance(in_channels, (tuple, list)):
                        in_channels = (hidden_channels, hidden_channels)
                    else:
                        in_channels = hidden_channels

            if out_channels is not None:
                self.batch_norms.append(LayerNorm(in_channels))
                self.convs.append(
                    CostumEdgeConvLayer(
                        nn.Sequential(
                            Linear(2 * in_channels, hidden_channels),
                            activation,
                            Linear(hidden_channels, out_channels),
                        ),
                        aggregation=aggr,
                        add_self_loops=add_self_loops,
                    )
                )
            else:
                # Taking care of edge case where out_channels is not specified
                # and num_layers is 1
                # In this case, we need to set in_channels to d_head
                # to avoid dimension mismatch
                if num_layers == 1:
                    in_channels = d_head
                self.batch_norms.append(LayerNorm(in_channels))
                self.convs.append(
                    CostumEdgeConvLayer(
                        nn.Sequential(
                            Linear(2 * in_channels, hidden_channels),
                            activation,
                            Linear(hidden_channels, d_head),
                        ),
                        aggregation=aggr,
                        add_self_loops=add_self_loops,
                    )
                )
            self.multiheadconvs.append(self.convs)
            self.multiheadnorms.append(self.batch_norms)

        # Initialize biases
        for conv_head in self.multiheadconvs:
            for layer in conv_head:
                if hasattr(layer, "bias") and layer.bias is not None:
                    torch.nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):

        output = []
        if not self.multihead_ready:
            x_input = x.clone()
        else:
            x_input = x.view(x.shape[0], self.heads, self.d_head).clone()
        for head_count, (conv_head, norm_head) in enumerate(
            zip(self.multiheadconvs, self.multiheadnorms)
        ):
            for _, (layer, norm) in enumerate(zip(conv_head, norm_head)):

                if _ != 0:
                    x = norm(x)
                else:
                    x = norm(x_input[:, head_count, :])
                x = layer(x, edge_index)
                x = self.activation(x)
                x = self.dropout(x)
            output.append(x)
        return torch.cat(
            output, dim=-1
        )  # TODO: Make this more memory efficient by replacing cat with .view()


class MultiheadCustomEdgeConvBlock(Module):
    """
    MultiheadEdgeConvAttentionBlock
    Performs mesEdgeConv passing with multiple heads in parallel.
    Output dimension will be the concatenation of the output of each head (num_heads * out_channels).
    Uses attention mechanism to combine the outputs of the EdgeConv and the attention mechanism.
    """

    def __init__(
        self,
        in_channels: int = 6,
        # EdgeConv specific arguments
        hidden_channels_EdgeConv: int = 64,
        dropout: float = 0.3,
        heads_EdgeConv: int = 2,
        num_layers_EdgeConv: int = 2,
        activation_EdgeConv: torch.nn.Module = GELU(),
        out_channels_EdgeConv: Optional[int] = None,
        aggr: str = "mean",
        add_self_loops: bool = True,
        # Attention specific arguments
        attn_dim_model: int | None = 128,
        attn_heads: int = 2,
        attn_dropout: float = 0.1,
        attn_linear_dropout1: float = 0.1,
        attn_linear_dropout2: float = 0.1,
        attn_linear_activation: torch.nn.Module = GELU(),
        attn_d_hidden_linear: int | None = None,
    ):
        super(MultiheadCustomEdgeConvBlock, self).__init__()

        if attn_d_hidden_linear == None:
            attn_d_hidden_linear = in_channels

        self.EdgeConv = MultiheadCustomEdgeConv(
            in_channels=in_channels,
            hidden_channels=hidden_channels_EdgeConv,
            dropout=dropout,
            heads=heads_EdgeConv,
            num_layers=num_layers_EdgeConv,
            activation=activation_EdgeConv,
            out_channels=out_channels_EdgeConv,
            multihead_ready=True,
            aggr=aggr,
            add_self_loops=add_self_loops,
        )
        self.transformer = MultiHeadAttentionGNN(
            embedding_dim=in_channels,
            d_model=attn_dim_model,
            num_heads=attn_heads,
            dropout=attn_dropout,
        )

        self.in_channels = in_channels

        self.attention_norm = LayerNorm(in_channels)
        self.linear_norm = LayerNorm(in_channels)
        self.linear_layer1 = Linear(in_channels, attn_d_hidden_linear)
        self.linear_layer2 = Linear(attn_d_hidden_linear, in_channels)
        self.attn_linear_activation = attn_linear_activation
        self.attn_dropout = Dropout(attn_dropout)
        self.dropout_linear1 = Dropout(attn_linear_dropout1)
        self.dropout_linear2 = Dropout(attn_linear_dropout2)

        # Initialize biases
        # if self.linear.bias is not None:
        #     torch.nn.init.zeros_(self.linear.bias)
        # if self.norm.bias is not None:
        #     torch.nn.init.zeros_(self.norm.bias)

    def forward(self, x, edge_index, mask=None):
        """Input is assumed to be already normalized and fourier encoded"""

        # normalize features

        x = x + self.EdgeConv(x, edge_index)

        x = x + self.attn_dropout(
            self.transformer(
                self.attention_norm(x), self.attention_norm(x), self.attention_norm(x), mask=mask
            )
        )

        x = x + self.dropout_linear2(
            self.linear_layer2(
                self.dropout_linear1(
                    self.attn_linear_activation(self.linear_layer1(self.linear_norm(x)))
                )
            )
        )

        return x


class MultiheadEdgeConvAttentionModel(Module):
    def __init__(
        self,
        num_features: int = 6,
        num_blocks: int = 3,
        fourier_scales: list = [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6],
        fourier_base: int = 3,
        # EdgeConv specific arguments
        hidden_channels_EdgeConv: int = 64,
        dropout_EdgeConv: float = 0.3,
        heads_EdgeConv: int = 2,
        num_layers_EdgeConv: int = 2,
        activation_EdgeConv: torch.nn.Module = GELU(),
        out_channels_EdgeConv: Optional[int] = None,
        aggr: str = "mean",
        add_self_loops: bool = True,
        # Attention specific arguments
        attn_heads: int = 2,
        attn_dim_model: int | None = None,
        attn_dropout: float = 0.1,
        attn_linear_dropout1: float = 0.1,
        attn_linear_dropout2: float = 0.1,
        attn_linear_activation: torch.nn.Module = GELU(),
        attn_d_hidden_linear: int | None = None,
        # Dense specific arguments
        n_hidden_dense_layers: int = 4,
        n_hidden_dense_channels: int = 256,
        dense_dropout: float = 0.3,
        dense_act: torch.nn.Module = ReLU(),
        final_sigmoid: bool = False,
        # normalization stats
        normalization_stats: dict | None = None,
        variables_to_normalize: dict | None = None,
        variables_to_normalize_mean: dict | None = None,
        variables_to_normalize_max: dict | None = None,
    ):
        super(MultiheadEdgeConvAttentionModel, self).__init__()
        embedding_dim = 2 * len(fourier_scales) * num_features

        self.EdgeConv_attention_blocks = ModuleList()
        for _ in range(num_blocks):
            self.EdgeConv_attention_blocks.append(
                MultiheadCustomEdgeConvBlock(
                    in_channels=embedding_dim,
                    # EdgeConv specific arguments
                    hidden_channels_EdgeConv=hidden_channels_EdgeConv,
                    dropout=dropout_EdgeConv,
                    heads_EdgeConv=heads_EdgeConv,
                    num_layers_EdgeConv=num_layers_EdgeConv,
                    activation_EdgeConv=activation_EdgeConv,
                    out_channels_EdgeConv=out_channels_EdgeConv,
                    aggr=aggr,
                    add_self_loops=add_self_loops,
                    # Attention specific arguments
                    attn_heads=attn_heads,
                    attn_dropout=attn_dropout,
                    attn_dim_model=attn_dim_model,
                    attn_linear_dropout1=attn_linear_dropout1,
                    attn_linear_dropout2=attn_linear_dropout2,
                    attn_linear_activation=attn_linear_activation,
                    attn_d_hidden_linear=attn_d_hidden_linear,
                )
            )

        self.dense = PyramidDenseLayer_v3(
            in_channels=embedding_dim,
            hidden_channels=n_hidden_dense_channels,
            out_channels=1,
            dropout=dense_dropout,
            dense_act=dense_act,
            n_layers=n_hidden_dense_layers,
            final_sigmoid=final_sigmoid,
        )
        self.fourier_scales = fourier_scales
        self.fourier_base = fourier_base
        self.norm_stats = normalization_stats
        self.variables_to_normalize = variables_to_normalize
        self.variables_to_normalize_mean = variables_to_normalize_mean
        self.variables_to_normalize_max = variables_to_normalize_max

    def forward(self, x, edge_index):
        # normalize features
        x = normalize_percentiles(
            x,
            self.norm_stats,
            self.variables_to_normalize,
            self.variables_to_normalize_mean,
            self.variables_to_normalize_max,
        )
        x = fourier_encode(x, fourier_scales=self.fourier_scales, fourier_base=self.fourier_base)

        mask = torch.zeros(x.shape[0], x.shape[0], device=x.device)
        mask[edge_index[0], edge_index[1]] = 1
        mask = mask.bool()

        for block in self.EdgeConv_attention_blocks:
            # applying skip connections around the blocks as well
            x = x + block(x, edge_index, mask=mask)

        return self.dense(x)
