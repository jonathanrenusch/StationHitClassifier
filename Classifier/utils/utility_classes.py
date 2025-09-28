"""
Utility classes for the Muon Bucket Classifier Demo.
This module contains the FocalLoss class, which implements the focal loss function
for training deep learning models. The focal loss is designed to address class imbalance
by down-weighting easy examples and focusing on hard-to-classify examples.

Author: Jonathan Renusch
Date: 2025-15-04
"""

import torch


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
