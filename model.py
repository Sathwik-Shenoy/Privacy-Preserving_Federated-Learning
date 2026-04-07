"""Model definitions for federated learning experiments."""

from typing import Tuple

import torch
from torch import nn


class YinStyleCNN(nn.Module):
    """Two-convolution CNN with two fully connected layers for 10-class output."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            # Keeps a stable FC input size across MNIST and CIFAR10.
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 1034),
            nn.ReLU(inplace=True),
            nn.Linear(1034, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def create_model(dataset: str) -> YinStyleCNN:
    """Build a model compatible with the chosen dataset."""
    dataset_upper = dataset.upper()
    if dataset_upper == "MNIST":
        return YinStyleCNN(in_channels=1)
    if dataset_upper == "CIFAR10":
        return YinStyleCNN(in_channels=3)
    raise ValueError(f"Unsupported dataset: {dataset}")


def model_parameter_count(dataset: str) -> Tuple[int, int]:
    """Return parameter counts for transparency against target scale."""
    model = create_model(dataset)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def loss_fn() -> nn.Module:
    """Cross-entropy loss for 10-class classification."""
    return nn.CrossEntropyLoss()
