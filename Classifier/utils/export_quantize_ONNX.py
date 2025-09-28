"""
This script is used to export a PyTorch model to ONNX format, perform quantization, and run inference on the model.
It also includes functions to plot ROC curves and confusion matrices for model evaluation.

Author: Jonathan Renusch 
Date: 2025-15-04
"""

import os, torch
from argparse import ArgumentParser
import numpy as np

import torch

from torch.utils.data import DataLoader
from torch.nn.modules import GELU


from Classifier.models.MultiheadEdgeConvAttentionModel import MultiheadEdgeConvAttentionModel
from Classifier.models.FourierEdgeCNNModel import FourierEdgeCNNModel
from Classifier.models.FourierStackedEdgeCNNGATModel import FourierStackedEdgeCNNGATModel
import yaml  # type: ignore
import torch
from torch.nn import ReLU, LeakyReLU, GELU, SiLU, SELU, Softplus, Mish

from Classifier.utils.collate_fn import custom_fn_ONNX_GNN
from Classifier.utils.plot_functions import plot_roc_curve, plot_confusion
from Classifier.utils.onnx_related import export_to_onnx, quantize, run_onnx_inference_for_batches


def main(args):
    with open(args.t_config, "r") as file:
        t_config = yaml.safe_load(file)

    # some global variables:
    root_dir = os.path.join(
        t_config["train"]["experiment_dir"],
        t_config["comet"]["project_name"],
        t_config["train"]["checkpoint_path"].split("/")[-3],
        "onnx_benchmarking",
    )
    if not os.path.exists(root_dir):
        os.makedirs(root_dir, exist_ok=True)

    checkpoint_path = t_config["train"]["checkpoint_path"]

    # Preparing paths for the ONNX and quantized models
    onnx_path = os.path.join(root_dir, "model.onnx")
    quantized_onnx_path = os.path.join(root_dir, "model_quantized.onnx")
    simplified_onnx_path = os.path.join(root_dir, "model_simplified.onnx")

    batch_size = t_config["train"]["batch_size"]

    print(f"Using {t_config['model']['model_name']}")
    act_base_mapping = {
        "ReLU": ReLU(),
        "LeakyReLU": LeakyReLU(),
        "GELU": GELU(),
        "SiLU": SiLU(),
        "SELU": SELU(),
        "Softplus": Softplus(),
        "Mish": Mish(),
    }

    # Load the model
    print("Loading model...")
    if t_config["model"]["model_name"] == "FourierStackedEdgeCNNGATModel":
        model = FourierStackedEdgeCNNGATModel(
            # in_channels=t_config["model"]["in_channels"],
            EdgeCNN_act=act_base_mapping[t_config["model"]["EdgeCNN_act"]],
            GAT_act=t_config["model"]["GAT_act"],
            n_node_features=t_config["model"]["n_node_features"],
            gat_dropout=t_config["model"]["gat_dropout"],
            dense_dropout=t_config["model"]["dense_dropout"],
            edge_cnn_dropout=t_config["model"]["edge_cnn_dropout"],
            hidden_edge_ccn_channels=t_config["model"]["hidden_edge_ccn_channels"],
            n_gat_layers=t_config["model"]["n_gat_layers"],
            hidden_gat_channels=t_config["model"]["hidden_gat_channels"],
            n_hidden_dense_layers=t_config["model"]["n_hidden_dense_layers"],
            n_attention_heads=t_config["model"]["n_attention_heads"],
            n_hidden_dense_channels=t_config["model"]["n_hidden_dense_channels"],
            add_self_loops=t_config["model"]["add_self_loops"],
            fourier_scales=t_config["model"]["fourier_scales"],
            fourier_base=t_config["model"]["fourier_base"],
            Dense_act=act_base_mapping[t_config["model"]["Dense_act"]],
            final_sigmoid=t_config["model"]["final_sigmoid"],
            n_edge_cnn_layers=t_config["model"]["n_edge_cnn_layers"],
            normalization_stats=np.load(
                t_config["model"]["normalization_stats"], allow_pickle=True
            ).item(),
            variables_to_normalize=t_config["model"]["variables_to_normalize"],
            variables_to_normalize_mean=t_config["model"]["variables_to_normalize_mean"],
            variables_to_normalize_max=t_config["model"]["variables_to_normalize_max"],
        )
    elif t_config["model"]["model_name"] == "FourierEdgeCNNModel":
        model = FourierEdgeCNNModel(
            in_channels=t_config["model"]["in_channels"],
            num_blocks=t_config["model"]["num_blocks"],
            min_hidden_ch=t_config["model"]["min_hidden_ch"],
            dense_layers=t_config["model"]["dense_layers"],
            min_dense_nodes=t_config["model"]["min_dense_nodes"],
            fourier_scales=t_config["model"]["fourier_scales"],
            fourier_base=t_config["model"]["fourier_base"],
            normalization_stats=np.load(
                t_config["model"]["normalization_stats"], allow_pickle=True
            ).item(),
            aggr=t_config["model"]["aggr"],
            dropout_block=t_config["model"]["dropout_block"],
            dropout_dense=t_config["model"]["dropout_dense"],
            variables_to_normalize=t_config["model"]["variables_to_normalize"],
            variables_to_normalize_mean=t_config["model"]["variables_to_normalize_mean"],
            variables_to_normalize_max=t_config["model"]["variables_to_normalize_max"],
            activation_dense=act_base_mapping[t_config["model"]["activation_dense"]],
            activation_block=act_base_mapping[t_config["model"]["activation_block"]],
        )

    elif t_config["model"]["model_name"] == "MultiheadEdgeConvAttentionModel":
        model = MultiheadEdgeConvAttentionModel(
            num_features=t_config["model"]["num_features"],
            num_blocks=t_config["model"]["num_blocks"],
            fourier_scales=t_config["model"]["fourier_scales"],
            fourier_base=t_config["model"]["fourier_base"],
            # EdgeConv specific arguments
            hidden_channels_EdgeConv=t_config["model"]["hidden_channels_EdgeConv"],
            dropout_EdgeConv=t_config["model"]["dropout_EdgeConv"],
            heads_EdgeConv=t_config["model"]["heads_EdgeConv"],
            num_layers_EdgeConv=t_config["model"]["num_layers_EdgeConv"],
            activation_EdgeConv=act_base_mapping[t_config["model"]["activation_EdgeConv"]],
            # Attention specific arguments
            attn_heads=t_config["model"]["attn_heads"],
            attn_dropout=t_config["model"]["attn_dropout"],
            attn_dim_model=t_config["model"]["attn_dim_model"],
            attn_linear_dropout1=t_config["model"]["attn_linear_dropout1"],
            attn_linear_dropout2=t_config["model"]["attn_linear_dropout2"],
            attn_linear_activation=act_base_mapping[t_config["model"]["attn_linear_activation"]],
            attn_d_hidden_linear=t_config["model"]["attn_d_hidden_linear"],
            # Dense specific arguments
            n_hidden_dense_layers=t_config["model"]["n_hidden_dense_layers"],
            n_hidden_dense_channels=t_config["model"]["n_hidden_dense_channels"],
            dense_dropout=t_config["model"]["dense_dropout"],
            dense_act=act_base_mapping[t_config["model"]["dense_act"]],
            final_sigmoid=t_config["model"]["final_sigmoid"],
            # normalization stats
            normalization_stats=np.load(
                t_config["model"]["normalization_stats"], allow_pickle=True
            ).item(),
            variables_to_normalize=t_config["model"]["variables_to_normalize"],
            variables_to_normalize_mean=t_config["model"]["variables_to_normalize_mean"],
            variables_to_normalize_max=t_config["model"]["variables_to_normalize_max"],
        )
    else:
        raise Exception(
            "Model specified in config file not available \
                        in this code!"
        )

    # Load data used for calibration and testing
    # Load the test dataset
    print("Loading test dataset...")
    test_list = torch.load(t_config["data"]["test_path"], weights_only=False)
    test_loader = DataLoader(
        test_list, batch_size=batch_size, shuffle=True, collate_fn=custom_fn_ONNX_GNN
    )

    # Initialize the model
    print("Initializing model...")
    for batch in test_loader:
        features, edge_index, labels = batch["x"], batch["edge_index"], batch["y"]
        model(features, edge_index)
        break

    # Export the model to ONNX format
    print("Exporting model to ONNX format...")
    example_features = test_list[0]["features"]
    example_edge_index = test_list[0]["edge_index"]
    state_dict = torch.load(checkpoint_path, map_location=torch.device("cuda"))["state_dict"]
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("model.", "")  # Remove the 'model.' prefix

        new_state_dict[new_key] = value

    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    # Export the model to ONNX format
    export_to_onnx(model, onnx_path, example_features, example_edge_index)

    # Running pre quantization inference:
    print("Running pre-quantization inference...")
    all_predictions, all_labels = run_onnx_inference_for_batches(
        onnx_path, test_loader, device="cuda"
    )
    roc_plot = plot_roc_curve(all_labels, all_predictions)
    confusion_plot = plot_confusion(
        all_labels.detach().cpu().numpy(), all_predictions.detach().cpu().numpy(), efficiency=0.995
    )
    roc_plot.savefig(
        os.path.join(root_dir, "pre_quantization_ROC_curve.png"), dpi=300, bbox_inches="tight"
    )
    confusion_plot[0].savefig(
        os.path.join(root_dir, "pre_quantization_confusion_matrix.png"),
        dpi=300,
        bbox_inches="tight",
    )
    # Quantize the model if needed
    if args.quantization_benchmarking:
        print("Quantizing the model...")
        quantize(onnx_path, quantized_onnx_path, simplified_onnx_path)
        print("Quantization complete.")
        # Running post quantization inference:
        print("Running post-quantization inference...")
        all_predictions, all_labels = run_onnx_inference_for_batches(
            quantized_onnx_path, test_loader, device="cuda"
        )
        roc_plot = plot_roc_curve(all_labels, all_predictions)
        confusion_plot = plot_confusion(
            all_labels.detach().cpu().numpy(),
            all_predictions.detach().cpu().numpy(),
            efficiency=0.995,
        )
        roc_plot.savefig(
            os.path.join(root_dir, "post_quantization_ROC_curve.png"), dpi=300, bbox_inches="tight"
        )
        confusion_plot[0].savefig(
            os.path.join(root_dir, "post_quantization_confusion_matrix.png"),
            dpi=300,
            bbox_inches="tight",
        )
    else:
        print("Skipping quantization benchmarking.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser = ArgumentParser()
    parser.add_argument("--t_config", "-ct", type=str, required=True)
    parser.add_argument("--quantization_benchmarking", "-q", action="store_true")
    args = parser.parse_args()

    main(args)
