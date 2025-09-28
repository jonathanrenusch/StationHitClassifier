"""
This script is used to tune the hyperparameters of the FourierStackedEdgeCNNGATModel model using Optuna.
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
from torch.nn import GELU, SELU, ReLU, LeakyReLU, Softplus, Mish, SiLU


import optuna
from optuna.samplers import TPESampler
from torch.amp import GradScaler


from Classifier.models.FourierStackedEdgeCNNGATModel import FourierStackedEdgeCNNGATModel
from Classifier.utils.optuna_training_method import train_and_validate
from Classifier.utils.collate_fn import custom_fn_ONNX_GNN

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
batch_size = 512
patience = 10
lr_patience = 3
device = "cuda"
epochs = 100
# optuna specific
warmup_trials = 20
n_trials = 500
early_stopping_auc = 0.85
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

        fourier_scales = trial.suggest_categorical("fourier_scales", ["a", "b", "c"])

        fourier_base_mapping = {
            "a": [-3, -2, -1, 0, 1, 2, 3],
            "b": [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6],
            "c": [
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

        EdgeCNN_act = trial.suggest_categorical(
            "EdgeCNN_act", ["ReLU", "LeakyReLU", "GELU", "SiLU", "SELU", "Softplus", "Mish"]
        )
        GAT_act = trial.suggest_categorical(
            "GAT_act", ["ReLU", "LeakyReLU", "GELU", "SiLU", "SELU", "Softplus", "Mish"]
        )
        Dense_act = trial.suggest_categorical(
            "Dense_act", ["ReLU", "LeakyReLU", "GELU", "SiLU", "SELU", "Softplus", "Mish"]
        )

        model = FourierStackedEdgeCNNGATModel(
            # Common paramters
            add_self_loops=False,
            n_node_features=6,
            final_sigmoid=True,
            fourier_scales=fourier_base_mapping[fourier_scales],
            fourier_base=3,
            # EdgeCNN parameters
            hidden_edge_ccn_channels=trial.suggest_categorical(
                "hidden_edge_ccn_channels", [256, 512, 1024]
            ),
            EdgeCNN_act=act_base_mapping[EdgeCNN_act],
            n_edge_cnn_layers=trial.suggest_categorical("n_edge_cnn_layers", [2, 4, 6]),
            edge_cnn_dropout=0.3,
            # GAT parameters
            hidden_gat_channels=trial.suggest_categorical("hidden_gat_channels", [64, 128, 256]),
            GAT_act=act_base_mapping[GAT_act],
            n_gat_layers=trial.suggest_categorical("n_gat_layers", [6, 8, 12]),
            gat_dropout=0.3,
            n_attention_heads=trial.suggest_categorical("n_attention_heads", [1, 2, 4]),
            # Dense parameters
            n_hidden_dense_channels=trial.suggest_categorical(
                "n_hidden_dense_channels", [512, 1024, 2048]
            ),
            Dense_act=act_base_mapping[Dense_act],
            dense_dropout=0.2,
            n_hidden_dense_layers=trial.suggest_categorical("n_hidden_dense_layers", [2, 3]),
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
            "optimizer", ["Adam", "AdamW", "RMSprop", "SGD", "Adagrad"]
        )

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
            "loss", ["BCEWithLogitsLoss", "FocalLoss", "MSELoss", "SoftMarginLoss"]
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

        # criterion = torch.nn.MSELoss()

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
