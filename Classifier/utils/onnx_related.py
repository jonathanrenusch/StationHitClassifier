"""
This file contains functions to export a PyTorch model to ONNX format, run inference using ONNX Runtime,
and quantize the ONNX model. It also includes a function to test the model on a dataset.

Author: Davide Di Croce
Date: 2025-15-04

"""

import os
import torch

import time

import torch
from tqdm import tqdm

import onnx
import onnxruntime

from onnxsim import simplify
from onnxruntime.quantization import quantize_dynamic, QuantType
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference


def test(model, test_dataset, device="cpu"):
    model.to(device)
    model.eval()

    output = []
    label = []
    time_start = time.time()
    with torch.no_grad():
        for features, edge_index, labels in tqdm(test_dataset, desc="Inference"):
            features, edge_index, labels = (
                features.to(device),
                edge_index.to(device),
                labels.to(device),
            )

            mask = labels != -1
            valid_labels = labels[mask]
            outputs = model(features, edge_index)
            valid_outputs = outputs[mask].squeeze(-1)

            output.append(valid_outputs.detach().cpu())
            label.append(valid_labels.detach().cpu())

    time_end = time.time() - time_start
    print(f"Time elapsed: {time_end:.3f} s")
    return torch.cat(output), torch.cat(label)


def export_to_onnx(model, onnx_path, example_features, example_edge_index):
    """Export the PyTorch model to ONNX format."""
    model.eval()

    # Ensure the directory exists
    onnx_dir = os.path.dirname(onnx_path)
    os.makedirs(onnx_dir, exist_ok=True)

    dynamic_axes = {
        "features": {0: "batch_size", 1: "num_features"},
        "edge_index": {1: "num_edges"},
        "output": {0: "batch_size"},
    }

    torch.onnx.export(
        model,
        (example_features, example_edge_index),
        onnx_path,
        input_names=["features", "edge_index"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        opset_version=16,
        do_constant_folding=True,
    )
    print(f"Model exported to ONNX at {onnx_path}")
    print(f"To visualize the model, use: netron.start('{onnx_path}')")


def run_onnx_inference_for_batches(onnx_path, dataloader, device="cpu"):
    """Run optimized ONNX inference for the dataset in batches of graphs."""

    providers = ["CUDAExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]

    session = onnxruntime.InferenceSession(
        onnx_path, providers=providers, sess_options=onnxruntime.SessionOptions()
    )
    session.get_session_options().enable_profiling = True

    all_predictions = []
    all_labels = []

    for batch in tqdm(dataloader, desc="ONNX Inference (Batches)"):
        features, edge_index, labels = batch["x"], batch["edge_index"], batch["y"]

        features = features.to(device, non_blocking=True)  # Use non-blocking transfers
        edge_index = edge_index.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        mask = labels != -1
        valid_labels = labels[mask]

        ort_inputs = {"features": features.cpu().numpy(), "edge_index": edge_index.cpu().numpy()}

        ort_outs = session.run(None, ort_inputs)
        predictions = torch.tensor(ort_outs[0], device=device)

        valid_predictions = predictions[mask].squeeze(-1)

        all_predictions.append(valid_predictions.cpu())
        all_labels.append(valid_labels.cpu())

    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    return all_predictions, all_labels


def quantize(onnx_path, quantized_onnx_path, simplified_onnx_path):
    """Quantize the ONNX model."""
    try:
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)

        inferred_model = SymbolicShapeInference.infer_shapes(model, auto_merge=True)
        onnx.save(inferred_model, simplified_onnx_path)

        simplified_model, check = simplify(inferred_model)
        if not check:
            raise ValueError("Simplified ONNX model could not be validated.")
        onnx.save(simplified_model, simplified_onnx_path)

        print("Quantizing ONNX model...")
        quantize_dynamic(
            model_input=simplified_onnx_path,  # Input simplified model
            model_output=quantized_onnx_path,  # Output quantized model
            weight_type=QuantType.QInt8,  # Use QInt8 for better compression
        )

    except Exception as e:
        print(f"Error during processing: {e}")
