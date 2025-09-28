"""
This script is used to perform hyperparameter tuning for the MultiheadEdgeConvAttention model using Optuna.
In terms of memory management and runtime it is optimzed for one A100 GPU with about 1 week runtime. 

Author: Jonathan Renusch
Date: 2025-15-04
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch.cuda.is_available(), "running on", torch.cuda.get_device_name())
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch.nn import LeakyReLU, Softplus, Mish, GELU, ReLU, SELU, SiLU


import optuna
from optuna.samplers import TPESampler
from torch.amp import GradScaler


from Classifier.utils.optuna_training_method import train_and_validate
from Classifier.utils.collate_fn import custom_fn_ONNX_GNN
from MuonBucketClassifierDemo.Classifier.models.MultiheadEdgeConvAttentionModel import (
    MultiheadEdgeConvAttentionModel,
)

# Script cleared for stable runs with max parameters on A100 GPUs


# having all hardcoded variables in one place

train_path = "<path/to/your/data/train_file.pt>"
val_path = "<path/to/your/data/val_file.pt>"

norm_stats = np.load(
    "<path/to/your/data/norm_stats.npy",
    allow_pickle=True,
).item()

base_root_dir = "<path/to/your/preferred/working_dir>"

if not os.path.exists(base_root_dir):
    os.mkdir(base_root_dir)

# Training parameters
batch_size = 1024
patience = 5
lr_patience = 3
device = "cuda"
epochs = 100
# optuna specific
warmup_trials = 20
n_trials = 600
early_stopping_auc = 0.875
max_norm = None
efficiency = 0.99

# Laoding data and taking care of memory management

train_dataset = torch.load(train_path, weights_only=False)
val_dataset = torch.load(val_path, weights_only=False)

# clean memory
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.reset_accumulated_memory_stats()
import gc

gc.collect()

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=4,
    prefetch_factor=4,
    collate_fn=custom_fn_ONNX_GNN,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=4,
    prefetch_factor=4,
    collate_fn=custom_fn_ONNX_GNN,
)

scaler = GradScaler()


def objective(trial):
    try:

        fourier_scales = trial.suggest_categorical("fourier_scales", ["a", "b", "c", "d"])

        fourier_base_mapping = {
            "a": [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6],
            "b": [
                -12,
                -11,
                -10,
                -9,
                -8,
                -7,
                -6,
                -5,
                -4,
                -3,
                -2,
                -1,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
            ],
            "c": [
                -18,
                -17,
                -16,
                -15,
                -14,
                -13,
                -12,
                -11,
                -10,
                -9,
                -8,
                -7,
                -6,
                -5,
                -4,
                -3,
                -2,
                -1,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
            ],
            "d": [
                -24,
                -23,
                -22,
                -21,
                -20,
                -19,
                -18,
                -17,
                -16,
                -15,
                -14,
                -13,
                -12,
                -11,
                -10,
                -9,
                -8,
                -7,
                -6,
                -5,
                -4,
                -3,
                -2,
                -1,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
            ],
        }

        act_base_mapping = {
            "ReLU": ReLU(),
            "LeakyReLU": LeakyReLU(),
            "GELU": GELU(),
            "SiLU": SiLU(),
            "SELU": SELU(),
            "Softplus": Softplus(),
            "Mish": Mish(),
        }

        attn_dense_act = trial.suggest_categorical(
            "attn_dense_act", ["ReLU", "LeakyReLU", "GELU", "SiLU", "SELU", "Softplus", "Mish"]
        )
        edg_conv_act = trial.suggest_categorical(
            "edg_conv_act", ["ReLU", "LeakyReLU", "GELU", "SiLU", "SELU", "Softplus", "Mish"]
        )
        heads = trial.suggest_categorical("heads", [1, 2, 4, 6])
        model = MultiheadEdgeConvAttentionModel(
            # Common paramters
            num_features=6,
            fourier_scales=fourier_base_mapping[fourier_scales],
            num_blocks=trial.suggest_categorical("num_blocks", [1, 2, 4, 8, 12, 16]),
            # SAGE specific arguments
            hidden_channels_EdgeConv=trial.suggest_categorical(
                "hidden_channels_EdgeConv", [16, 32, 64, 128, 256]
            ),
            dropout_EdgeConv=trial.suggest_categorical("dropout_EdgeConv", [0.1, 0.2, 0.3]),
            # heads_EdgeConv=trial.suggest_categorical("heads_EdgeConv", [1, 2, 4, 6]),
            heads_EdgeConv=heads,
            num_layers_EdgeConv=trial.suggest_categorical("num_layers_EdgeConv", [1, 2, 4]),
            activation_EdgeConv=act_base_mapping[edg_conv_act],
            out_channels_EdgeConv=None,
            # Attention specific arguments
            attn_heads=heads,
            attn_dim_model=None,
            attn_dropout=trial.suggest_categorical("attn_dropout", [0.1, 0.2, 0.3]),
            attn_linear_dropout1=trial.suggest_categorical("attn_linear_dropout1", [0.1, 0.2, 0.3]),
            attn_linear_dropout2=trial.suggest_categorical("attn_linear_dropout2", [0.1, 0.2, 0.3]),
            attn_linear_activation=act_base_mapping[attn_dense_act],
            attn_d_hidden_linear=trial.suggest_categorical(
                "attn_d_hidden_linear", [24, 156, 300, 444, 612, None]
            ),
            # Dense specific arguments
            n_hidden_dense_layers=trial.suggest_categorical("n_hidden_dense_layers", [2, 3, 4]),
            n_hidden_dense_channels=trial.suggest_categorical(
                "n_hidden_dense_channels", [128, 256, 512, 1024, 2048]
            ),
            # dense_dropout=0.3,
            dense_dropout=trial.suggest_categorical("dense_dropout", [0.1, 0.2, 0.3]),
            dense_act=Softplus(),
            final_sigmoid=False,
            # Normalization parameters
            normalization_stats=norm_stats,
            variables_to_normalize={
                "localPositionX": 0,
                "localPositionY": 1,
                "localPositionZ": 2,
                "id_stationIndex": 3,
                "driftR": 4,
                "relative_layer": 5,
            },
            variables_to_normalize_mean={
                "localPositionX": 0,
                "localPositionY": 1,
                "localPositionZ": 2,
            },
            variables_to_normalize_max={"id_stationIndex": 3, "driftR": 4},
        ).to(device)

        # initializing model weights
        for batch in val_loader:
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            model(x, edge_index)
            break
        # model.compile()

        # Select optimizer
        optimizer_name = trial.suggest_categorical(
            "optimizer",
            ["Adam", "AdamW", "RMSprop", "SGD", "Adagrad"],
        )

        lr = trial.suggest_categorical("lr", [0.001, 0.0001, 0.00001])
        lr = 0.001
        weight_decay = 10e-6
        # weight_decay = trial.suggest_float("weight_decay", 1e-6, 10e-6, log=True)

        if optimizer_name == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "AdamW":
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "RMSprop":
            optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "SGD":
            momentum = trial.suggest_float("momentum", 0.0, 0.9)
            optimizer = torch.optim.SGD(
                model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum
            )
        elif optimizer_name == "Adagrad":
            optimizer = torch.optim.Adagrad(model.parameters(), lr=lr, weight_decay=weight_decay)

        # Select loss function
        loss_name = trial.suggest_categorical(
            "loss",
            ["BCEWithLogitsLoss", "FocalLoss", "MSELoss", "SoftMarginLoss"],
        )

        if loss_name == "BCEWithLogitsLoss":
            criterion = torch.nn.BCEWithLogitsLoss()
        elif loss_name == "BCELoss":
            criterion = torch.nn.BCELoss()
        elif loss_name == "FocalLoss":

            class FocalLoss(torch.nn.Module):
                def __init__(self, alpha=1, gamma=2, reduction="mean"):
                    super(FocalLoss, self).__init__()
                    self.alpha = alpha
                    self.gamma = gamma
                    self.reduction = reduction
                    self.bce = torch.nn.BCEWithLogitsLoss(reduction="none")

                def forward(self, logits, targets):
                    bce_loss = self.bce(logits, targets)
                    pt = torch.sigmoid(logits)
                    focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
                    if self.reduction == "mean":
                        return focal_loss.mean()
                    elif self.reduction == "sum":
                        return focal_loss.sum()
                    else:
                        return focal_loss

            criterion = FocalLoss(alpha=0.8, gamma=2)
        elif loss_name == "MSELoss":
            criterion = torch.nn.MSELoss()
        elif loss_name == "SoftMarginLoss":
            criterion = torch.nn.SoftMarginLoss()

        print(f"Trial {trial.number}: {trial.params}")

        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=lr_patience)

        # Train the model and validate
        best_val_auc, best_rejection_rate = train_and_validate(
            model,
            train_loader,
            val_loader,
            optimizer,
            scheduler,
            criterion,
            epochs=epochs,
            device=device,
            root_dir=f"{base_root_dir}/trial_{trial.number}",
            patience=patience,
            early_stopping_auc=early_stopping_auc,
            max_norm=max_norm,
            efficiency=efficiency,
        )

        return best_rejection_rate

    except Exception as e:
        print(f"Trial {trial.number} failed with error: {e}")
        return 0.0


study = optuna.create_study(
    direction="maximize", sampler=TPESampler(n_startup_trials=warmup_trials)
)
study.optimize(objective, n_trials=n_trials)

# Best hyperparameters
print("Best trial:")
trial = study.best_trial
print(f"  Value: {trial.value}")
print("  Params:")
for key, value in trial.params.items():
    print(f"    {key}: {value}")
