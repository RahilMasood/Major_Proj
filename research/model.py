"""
fedsec/model.py
---------------
Configurable model zoo.

Models are built to fit whatever dataset was loaded — channel count, image
size and class count all come from the DataSpec, so pointing the config at
CIFAR-10 or your own data needs no change here.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig
from .datasets import DataSpec


class SimpleCNN(nn.Module):
    def __init__(self, cfg: ModelConfig, spec: DataSpec):
        super().__init__()
        channels = [spec.channels] + list(cfg.conv_channels)
        self.convs = nn.ModuleList(
            nn.Conv2d(channels[i], channels[i + 1], kernel_size=3, padding=1)
            for i in range(len(cfg.conv_channels))
        )
        self.pool = nn.MaxPool2d(2, 2)

        # Each conv block halves the spatial size; stop pooling once it would
        # reach zero so small images still work.
        spatial = spec.image_size
        self.pool_count = 0
        for _ in cfg.conv_channels:
            if spatial // 2 >= 1:
                spatial //= 2
                self.pool_count += 1

        flat = cfg.conv_channels[-1] * spatial * spatial
        self.fc1 = nn.Linear(flat, cfg.hidden)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc2 = nn.Linear(cfg.hidden, spec.num_classes)

    def forward(self, x):
        for index, conv in enumerate(self.convs):
            x = F.relu(conv(x))
            if index < self.pool_count:
                x = self.pool(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig, spec: DataSpec):
        super().__init__()
        flat = spec.channels * spec.image_size * spec.image_size
        self.fc1 = nn.Linear(flat, cfg.hidden)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc2 = nn.Linear(cfg.hidden, spec.num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x.flatten(1)))
        x = self.dropout(x)
        return self.fc2(x)


class LogReg(nn.Module):
    def __init__(self, cfg: ModelConfig, spec: DataSpec):
        super().__init__()
        flat = spec.channels * spec.image_size * spec.image_size
        self.fc2 = nn.Linear(flat, spec.num_classes)

    def forward(self, x):
        return self.fc2(x.flatten(1))


_ARCHITECTURES = {"cnn": SimpleCNN, "mlp": MLP, "logreg": LogReg}


def build_model(cfg: ModelConfig, spec: DataSpec) -> nn.Module:
    return _ARCHITECTURES[cfg.architecture](cfg, spec)


def output_bias_key(model: nn.Module) -> str:
    """
    Name of the final classification layer's bias. The detector uses this one
    tensor to estimate a client's class skew without seeing any private data.
    """
    return "fc2.bias"
