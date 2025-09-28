"""
This file contains some utility plot functions for evaluating the performance of a binary classifier.

Author: Davide Di Croce & Jonathan Renusch
Date: 2025-15-04
"""

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, roc_curve, auc


def calculate_rejection_rate(true_labels, predicted_probs, efficiency=0.99):
    """
    Computes the rejection rate based on the confusion matrix.
    """
    """
    Plots the ROC curve and calculates the AUC.

    Args:
        true_labels (np.array): The true labels (binary: 0 or 1).
        predicted_probs (np.array): The predicted probabilities (probabilities or logits).
    """

    # Ensure the true labels are 1D
    true_labels = true_labels.ravel()
    predicted_probs = predicted_probs.ravel()

    # Compute ROC curve and ROC area
    fpr, tpr, _ = roc_curve(true_labels, predicted_probs)

    cut = _[tpr > efficiency][0]
    predicted_labels = (predicted_probs >= cut).astype(int)

    # Compute confusion matrix
    cm = confusion_matrix(true_labels, predicted_labels)

    # Extract TP, TN, FP, and FN from the confusion matrix
    TN, FP, FN, TP = cm.ravel()

    TNR = TN / (TN + FP)  # True Negative Rate (Specificity)

    rejection_rate = TNR

    return rejection_rate


def plot_confusion_metrics_matrix(true_labels, predicted_probs, cut=0.5):
    """
    Plots a 2x2 matrix with True Positive Rate, False Negative Rate,
    False Positive Rate, and True Negative Rate based on the confusion matrix.

    Args:
        true_labels (np.array): The true labels (binary: 0 or 1).
        predicted_probs (np.array): The predicted probabilities (probabilities or logits).
    """
    # Ensure both arrays are 1D
    true_labels = true_labels.ravel()
    predicted_probs = predicted_probs.ravel()

    # Convert predicted probabilities to binary predictions (0 or 1)
    predicted_labels = (predicted_probs >= cut).astype(int)

    # Compute confusion matrix
    cm = confusion_matrix(true_labels, predicted_labels)

    # Extract TP, TN, FP, and FN from the confusion matrix
    TN, FP, FN, TP = cm.ravel()

    # Calculate rates
    TPR = TP / (TP + FN)  # True Positive Rate (Recall or Sensitivity)
    TNR = TN / (TN + FP)  # True Negative Rate (Specificity)
    FPR = FP / (FP + TN)  # False Positive Rate
    FNR = FN / (FN + TP)  # False Negative Rate

    # Create a 2x2 matrix with the rates
    rates_matrix = np.array([[TPR, FNR], [FPR, TNR]])

    rejection_rate = TNR
    # Labels for the axes
    metric_labels = [
        ["True Positive Rate (TPR)", "False Negative Rate (FNR)"],
        ["False Positive Rate (FPR)", "True Negative Rate (TNR)"],
    ]

    # Plot the confusion metric matrix as a heatmap
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(
        rates_matrix,
        annot=True,
        fmt=".4f",
        cmap="Blues",
        xticklabels=["Predicted Positive", "Predicted Negative"],
        yticklabels=["Actual Positive", "Actual Negative"],
    )

    # Add title and axis labels
    plt.title(f"Confusion Matrix cut at {cut}")
    plt.xlabel("Prediction")
    plt.ylabel("Actual")

    # Show the plot
    plt.tight_layout()
    plt.show()
    return fig, rejection_rate


def plot_roc_curve(true_labels, predicted_probs):
    """
    Plots the ROC curve and calculates the AUC.

    Args:
        true_labels (np.array): The true labels (binary: 0 or 1).
        predicted_probs (np.array): The predicted probabilities (probabilities or logits).
    """
    # Ensure the true labels are 1D
    true_labels = true_labels.ravel()
    predicted_probs = predicted_probs.ravel()

    # Compute ROC curve and ROC area
    fpr, tpr, _ = roc_curve(true_labels, predicted_probs)
    roc_auc = auc(fpr, tpr)

    # Plot ROC curve
    fig = plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=4, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=4, linestyle="--")  # Diagonal line for random chance

    # Labels and title
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")

    # Show the plot
    plt.tight_layout()
    plt.show()
    return fig


def plot_confusion(true_labels, predicted_probs, efficiency=0.99):
    """
    Plots the ROC curve and calculates the AUC.

    Args:
        true_labels (np.array): The true labels (binary: 0 or 1).
        predicted_probs (np.array): The predicted probabilities (probabilities or logits).
    """
    # Ensure the true labels are 1D
    true_labels = true_labels.ravel()
    predicted_probs = predicted_probs.ravel()

    # Compute ROC curve and ROC area
    fpr, tpr, _ = roc_curve(true_labels, predicted_probs)
    auc(fpr, tpr)

    # cut = _[tpr > 0.995][0]
    cut = _[tpr > efficiency][0]

    fig, rejection_rate = plot_confusion_metrics_matrix(true_labels, predicted_probs, cut=cut)
    return fig, rejection_rate
