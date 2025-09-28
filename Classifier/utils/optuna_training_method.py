"""
This is a training method for the PyTorch model.
It is designed to be used with the Optuna framework for hyperparameter tuning.
It includes early stopping based on validation AUC and rejection rate.
It also includes a learning rate scheduler and gradient clipping.

Author: Jonathan Renusch
Date: 2025-15-04
"""

# WARNING: This method is made for optuna optimizations not ra tune
# Reporting for rayt une with train is missing for this method

import os
import sys
import torch
import gc
from torch.amp import GradScaler
from sklearn.metrics import roc_auc_score
from sklearn.metrics import confusion_matrix, roc_curve


def train_and_validate(
    model,
    # train_dataset,
    # val_dataset,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    criterion,
    # batch_size=512,
    epochs=100,
    device="cuda",
    root_dir="/train_storage",
    patience=10,
    early_stopping_auc=0.90,
    efficiency=0.995,
    max_norm=None,
):
    # Sorting out devicees:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(torch.cuda.is_available(), "running on", torch.cuda.get_device_name())
    model.to(device)

    scaler = GradScaler()

    lr_rate = []
    train_loss = []
    val_loss = []
    train_acc = []
    val_acc = []
    train_auc = []
    val_auc = []
    best_val_auc = 0
    best_rejection_rate = 0
    testing_patience = 0

    if not os.path.exists(root_dir):
        os.mkdir(root_dir)

    prev_lr = optimizer.param_groups[0]["lr"]
    best_check_point_path = None

    for epoch in range(epochs):
        # current_lr = optimizer.param_groups[0]['lr']
        # print(f"Epoch {epoch+1}/{epochs}, Learning Rate: {current_lr}")

        # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Training phase
        # progress_bar = tqdm(train_loader, total=len(train_loader), desc=f"epoch {epoch}", leave=True)

        total_train_loss = 0
        total_train_accuracy = 0
        all_train_preds = []
        all_train_labels = []
        num_train_batches = 0
        model.train(True)
        # for batch in progress_bar:
        for batch in train_loader:
            optimizer.zero_grad()

            (
                x,
                y,
                edge_index,
            ) = (
                batch["x"].to(device),
                batch["y"].to(device),
                batch["edge_index"].to(device),
            )

            out = model(x, edge_index)

            loss = criterion(out, y)

            if max_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            predictions = (out > 0.5).float()
            all_train_preds.append(out.detach().cpu())
            all_train_labels.append(y.detach().cpu())
            correct = (predictions == y).sum().item()
            total = y.size(0)

            accuracy = correct / total

            total_train_loss += loss.item()
            total_train_accuracy += accuracy
            num_train_batches += 1

            avg_train_loss = total_train_loss / num_train_batches
            avg_train_accuracy = total_train_accuracy / num_train_batches

            # progress_bar.set_description(
            #     f"Train Loss: {avg_train_loss:.4f}, Train Accuracy: {avg_train_accuracy:.4f}"
            # )
        # torch.cuda.empty_cache()
        # gc.collect()
        # Calculate AUC for training
        all_train_preds = torch.cat(all_train_preds).numpy()
        all_train_labels = torch.cat(all_train_labels).numpy()
        train_auc_epoch = roc_auc_score(all_train_labels, all_train_preds)
        train_auc.append(train_auc_epoch)

        # Validation phase
        # progress_bar_val = tqdm(val_loader, total=len(val_loader), desc="Validation", leave=True)
        total_val_loss = 0
        total_val_accuracy = 0
        all_val_preds = []
        all_val_labels = []
        num_val_batches = 0
        model.eval()
        with torch.no_grad():
            # for batch in progress_bar_val:
            for batch in val_loader:
                (
                    x,
                    y,
                    edge_index,
                ) = (
                    batch["x"].to(device),
                    batch["y"].to(device),
                    batch["edge_index"].to(device),
                )

                out = model(x, edge_index)

                loss = criterion(out, y)

                predictions = (out > 0.5).float()
                all_val_preds.append(out.detach().cpu())
                all_val_labels.append(y.detach().cpu())
                correct = (predictions == y).sum().item()
                total = y.size(0)

                accuracy = correct / total

                total_val_loss += loss.item()
                total_val_accuracy += accuracy
                num_val_batches += 1

                avg_val_loss = total_val_loss / num_val_batches
                avg_val_accuracy = total_val_accuracy / num_val_batches

                # progress_bar_val.set_description(
                #     f"Val Loss: {avg_val_loss:.4f}, Val Accuracy: {avg_val_accuracy:.4f}"
                # )
        torch.cuda.empty_cache()
        gc.collect()

        # Calculate AUC for validation
        all_val_preds = torch.cat(all_val_preds).numpy().flatten()
        all_val_labels = torch.cat(all_val_labels).numpy().flatten()
        val_auc_epoch = roc_auc_score(all_val_labels, all_val_preds)
        val_auc.append(val_auc_epoch)

        # Calculate rejection rate
        true_labels = all_val_labels.ravel()

        predicted_probs = all_val_preds.ravel()

        # Convert predicted probabilities to binary predictions (0 or 1)
        predicted_labels = (predicted_probs >= efficiency).astype(int)

        # Compute confusion matrix
        fpr, tpr, _ = roc_curve(true_labels, predicted_probs)

        # Extract TP, TN, FP, and FN from the confusion matrix
        cut = _[tpr > efficiency][0]

        predicted_labels = (predicted_probs >= cut).astype(int)
        cm = confusion_matrix(true_labels, predicted_labels)

        # Extract TP, TN, FP, and FN from the confusion matrix
        TN, FP, FN, TP = cm.ravel()
        rejection_rate = TN / (TN + FP)  # True Negative Rate (Specificity)

        train_loss.append(avg_train_loss)
        train_acc.append(avg_train_accuracy)
        val_loss.append(avg_val_loss)
        val_acc.append(avg_val_accuracy)

        # print(
        #     f"Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}, Train Accuracy: {avg_train_accuracy:.4f}, Train AUC: {train_auc_epoch:.4f}"
        # )
        # print(
        #     f"       - Val Loss: {avg_val_loss:.4f}, Val Accuracy: {avg_val_accuracy:.4f}, Val AUC: {val_auc_epoch:.4f}"
        #     f", Rejection Rate: {rejection_rate:.4f}"
        # )

        # Scheduler
        scheduler.step(val_auc_epoch)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr < prev_lr:
            # print(
            #     f"Learning rate reduced from {prev_lr:.6f} to {new_lr:.6f}. Reloading best model weights..."
            # )
            if best_check_point_path:
                model.load_state_dict(torch.load(best_check_point_path, weights_only=False))
        prev_lr = new_lr
        lr_rate.append(new_lr)
        # sys.stdout.flush()

        # Save the best model
        # if val_auc_epoch > best_val_auc:
        if rejection_rate > best_rejection_rate:

            testing_patience = 0
            if epoch > 0:
                os.remove(best_check_point_path)
            os.makedirs(root_dir, exist_ok=True)
            best_check_point_path = (
                root_dir
                + f"/ckpt_epoch_{epoch}_best_val_auc_{val_auc_epoch}_"
                + f"best_rejection_rate_{best_rejection_rate}.pt"
            )
            torch.save(model.state_dict(), best_check_point_path)
            best_val_auc = val_auc_epoch
            best_rejection_rate = rejection_rate
            best_epoch = epoch
        else:
            testing_patience += 1

        # metrics = {
        #     "val_auc_epoch": best_val_auc,
        #     "val_acc_epoch": best_val_acc,
        # }

        # Early stopping
        if testing_patience == patience - 1:
            print(
                f"- Early stopping with patience {patience} after {epoch} epochs, "
                f"best epoch was {best_epoch} with val_auc of {best_val_auc} and best rejection rate of "
                f"{best_rejection_rate}."
            )
            # sys.stdout.flush()
            model.load_state_dict(torch.load(best_check_point_path, weights_only=False))
            torch.save(model.state_dict(), root_dir + f"/best_model.pt")
            return best_val_auc, best_rejection_rate

        # Early stopping if AUC is too low
        elif best_val_auc < early_stopping_auc:
            if epoch > 1:
                os.remove(best_check_point_path)
            print(
                f"- Early stopping after {epoch} epochs, because best val_auc was {best_val_auc} was lower than {early_stopping_auc} "
                f"best epoch was {best_epoch} with val_auc of {best_val_auc} and best rejection rate of "
                f"{best_rejection_rate}."
            )
            sys.stdout.flush()
            return best_val_auc, best_rejection_rate

        elif epoch == epochs - 1:
            print(
                f"- Early stopping with patience {patience} after {epoch} epochs, "
                f"best epoch was {best_epoch} with val_auc of {best_val_auc} and best rejection rate of "
                f"{best_rejection_rate}."
            )
            sys.stdout.flush()
            return best_val_auc, best_rejection_rate
