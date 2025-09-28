"""
This file contains collate_fn function.

Author: Davide Di Croce
Date: 2025-15-04
"""

import torch


def custom_fn_ONNX_GNN(batch):
    features_list = [item["features"] for item in batch]
    edge_index_list = [item["edge_index"] for item in batch]
    labels_list = [item["labels"] for item in batch]

    node_counts = [features.size(0) for features in features_list]
    node_offsets = torch.tensor([0] + node_counts[:-1]).cumsum(dim=0)

    features = torch.cat(features_list, dim=0)
    labels = torch.cat(labels_list, dim=0).unsqueeze(1)

    edge_index = torch.cat(
        [edge_index + node_offsets[idx] for idx, edge_index in enumerate(edge_index_list)], dim=1
    )

    if edge_index.max() >= features.size(0):
        raise ValueError(f"Edge index exceeds bounds: {edge_index.max()} >= {features.size(0)}")
    return {"x": features, "edge_index": edge_index, "y": labels, "batch_size": len(batch)}
