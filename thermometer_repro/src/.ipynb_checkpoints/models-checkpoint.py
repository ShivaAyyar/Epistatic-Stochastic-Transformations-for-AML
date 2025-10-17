""" NOTE: ALL CODE WRITTEN WITH ChatGPT

models.py
----------
CNN architectures for the Thermometer Encoding robustness experiments.

Includes:
- SimpleCNN: baseline CNN for MNIST
- MadryCNN: adversarially-trainable CNN (Madry-style)
- ThermometerCNN: identical architecture but expects thermometer-encoded input

These are small but sufficiently expressive models for MNIST or SVHN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    A simple CNN for MNIST classification.
    Input shape: (batch_size, 1, 28, 28)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class MadryCNN(nn.Module):
    """
    Architecture similar to the Madry et al. (2017) adversarial training model.
    Works well on MNIST and SVHN.

    Input shape: (batch_size, C, H, W)
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class ThermometerCNN(nn.Module):
    """
    Same architecture as MadryCNN, but the input channel dimension
    scales with the thermometer encoding levels.

    For example, if levels=10, each original pixel channel becomes
    10 binary channels stacked depthwise.
    """

    def __init__(self, levels: int = 10, num_classes: int = 10):
        super().__init__()
        in_channels = levels  # 10 thermometer levels for grayscale MNIST
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # Input is thermometer-encoded image: shape [B, levels, H, W]
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


if __name__ == "__main__":
    # Quick test
    model = ThermometerCNN(levels=10)
    x = torch.randn(8, 10, 28, 28)
    out = model(x)
    print("Output shape:", out.shape)  # [8, 10]
