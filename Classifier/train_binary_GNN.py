"""
This script is used to train different GNN models using PyTorch Lightning and CometML. 
It takes a configuration file as input, which specifies the model architecture, training parameters, and data paths.

Author: Jonathan Renusch
Date: 2025-15-04
"""

import os
import yaml  # type: ignore
import argparse
from argparse import ArgumentParser
import numpy as np


def main(args: argparse.Namespace) -> None:
    import yaml  # type: ignore

    with open(args.t_config, "r") as file:
        t_config = yaml.safe_load(file)

    # Have to split imports in this way to have proper optional comet_ml loggging
    if t_config["comet"]["use_comet"]:
        import comet_ml  # Prevent removal

    import torch

    from pytorch_lightning.loggers import CometLogger, CSVLogger
    from pytorch_lightning import Trainer
    from pytorch_lightning.tuner.tuning import Tuner
    from pytorch_lightning.callbacks import RichProgressBar, LearningRateMonitor
    from pytorch_lightning.callbacks.progress.rich_progress import RichProgressBarTheme

    from torch.utils.data import DataLoader
    from torch.nn import ReLU, LeakyReLU, GELU, SiLU, SELU, Softplus, Mish

    from Classifier.models.FourierStackedEdgeCNNGATModel import FourierStackedEdgeCNNGATModel

    from Classifier.models.FourierEdgeCNNModel import FourierEdgeCNNModel
    from Classifier.lightning.model_lightning_module import ModelLightningModule
    from Classifier.models.MultiheadEdgeConvAttentionModel import MultiheadEdgeConvAttentionModel
    from Classifier.utils.collate_fn import custom_fn_ONNX_GNN

    # torch.set_float32_matmul_precision("medium")
    torch.set_float32_matmul_precision("high")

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

    print("Loading Data...")
    train_dataset_list = torch.load(
        t_config["data"]["train_path"], weights_only=False, map_location="cpu", mmap=True
    )
    print("Train data loaded")
    train_loader = DataLoader(
        train_dataset_list,
        batch_size=t_config["train"]["batch_size"],
        shuffle=True,
        num_workers=t_config["data"]["num_workers"],
        prefetch_factor=4,
        collate_fn=custom_fn_ONNX_GNN,
    )

    val_dataset_list = torch.load(
        t_config["data"]["val_path"], weights_only=False, map_location="cpu", mmap=True
    )
    print("Validation data loaded")
    val_loader = DataLoader(
        val_dataset_list,
        batch_size=t_config["train"]["batch_size"],
        shuffle=False,
        num_workers=t_config["data"]["num_workers"],
        prefetch_factor=4,
        collate_fn=custom_fn_ONNX_GNN,
    )

    test_dataset_list = torch.load(
        t_config["data"]["test_path"], weights_only=False, map_location="cpu", mmap=True
    )
    print("Test data loaded")
    test_loader = DataLoader(
        test_dataset_list,
        batch_size=t_config["train"]["batch_size"],
        shuffle=False,
        num_workers=t_config["data"]["num_workers"],
        prefetch_factor=4,
        collate_fn=custom_fn_ONNX_GNN,
    )
    # initializing model weights
    for batch in val_loader:
        # print(batch)
        model(batch["x"], batch["edge_index"])
        break

    # model.compile()

    LitModel = ModelLightningModule(
        model,
        learning_rate=t_config["train"]["learning_rate"],
        comet_ml=t_config["comet"]["use_comet"],
        # train_dataset,
        lr_patience=t_config["train"]["lr_scheduler_patience"],
        batch_size=t_config["train"]["batch_size"],
        early_stopping_patience=t_config["train"]["early_stopping_patience"],
        optimizer_name=t_config["train"]["optimizer_name"],
        loss_name=t_config["train"]["loss_name"],
        momentum=t_config["train"]["momentum"],
        weight_decay=t_config["train"]["weight_decay"],
        lr_scheduler_name=t_config["train"]["lr_scheduler_name"],
        metric_callbacks=t_config["train"]["metric_callbacks"],
        # learning_rate=t_config["train"]["learning_rate"],
    )

    use_comet = t_config["comet"]["use_comet"]
    if use_comet:
        import comet_ml  # Prevent removal

        logger = CometLogger(
            api_key=os.environ.get("COMET_API_KEY"),
            workspace=os.environ.get("COMET_WORKSPACE"),
            project_name=t_config["comet"]["project_name"],  # Optional
            experiment_name=t_config["comet"]["exp_name"],  # Optional
        )
        # logging config file:
        logger.experiment.log_text(t_config)
    else:
        logger = CSVLogger(
            save_dir=t_config["train"]["experiment_dir"],
            name=t_config["comet"]["project_name"],
        )
        logger.log_hyperparams(t_config)

    progress_bar = RichProgressBar(
        theme=RichProgressBarTheme(
            description="green_yellow",
            progress_bar="green1",
            progress_bar_finished="green1",
            progress_bar_pulse="#6206E0",
            batch_progress="green_yellow",
            time="grey82",
            processing_speed="grey82",
            metrics="grey82",
            metrics_text_delimiter="\n",
            metrics_format=".4f",
        )
    )

    lr_monitor = LearningRateMonitor(
        logging_interval="epoch", log_momentum=True, log_weight_decay=True
    )

    if not os.path.exists(t_config["train"]["experiment_dir"]):
        os.mkdir(t_config["train"]["experiment_dir"])

    # batch_size_finder = BatchSizeFinder()
    trainer = Trainer(
        default_root_dir=t_config["train"]["experiment_dir"],
        accelerator=t_config["train"]["accelerator"],
        devices=t_config["train"]["devices"],
        strategy=t_config["train"]["strategy"],
        num_nodes=t_config["train"]["num_nodes"],
        callbacks=[progress_bar, lr_monitor],
        # callbacks=[lr_monitor],
        precision=t_config["train"]["precision"],
        # callbacks=[checkpoint_callback, progress_bar],
        fast_dev_run=args.debug_mode,
        max_epochs=t_config["train"]["max_epochs"],
        gradient_clip_val=t_config["train"]["gradient_clip_val"],
        gradient_clip_algorithm=t_config["train"]["gradient_clip_algorithm"],
        logger=logger,
        log_every_n_steps=25,
    )

    if not args.debug_mode and t_config["train"]["find_lr"]:
        tuner = Tuner(trainer)
        lr_finder = tuner.lr_find(
            LitModel, train_dataloaders=train_loader, val_dataloaders=val_loader, num_training=50
        )
        fig = lr_finder.plot(suggest=True)
        if t_config["comet"]["use_comet"]:
            # CometLogger.log_graph
            logger.experiment.log_figure(figure_name="lr_selection", figure=fig)
        else:
            fig.savefig(
                os.path.join(
                    logger.log_dir,
                    "lr_selection.png",
                )
            )
        # CometLogger.log_graph
        LitModel.hparams.lr = lr_finder.suggestion()

    # LitModel = torch.compile(LitModel)

    trainer.fit(
        LitModel,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=t_config["train"]["checkpoint_path"],
    )

    # Testing can only be done on one device,
    # please test in seperate run if you were training on multiple devices
    if isinstance(t_config["train"]["devices"], list):
        if len(t_config["train"]["devices"]) == 1:
            trainer.test(LitModel, dataloaders=test_loader, ckpt_path="best")
    elif t_config["train"]["devices"] == -1:
        if torch.cuda.device_count() == 1:
            trainer.test(LitModel, dataloaders=test_loader, ckpt_path="best")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--t_config", "-ct", type=str, required=True)
    parser.add_argument("--debug_mode", "-d", action="store_true")
    args = parser.parse_args()

    main(args)
