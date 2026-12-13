"""ResNet-18 for 28x28 BloodMNIST. Implemented by O3."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18


def build_resnet18(num_classes: int = 8) -> nn.Module:
    """MedMNIST-style ResNet-18 (3x3 stem, no maxpool on input).

    torchvision ResNet-18 keeps ``layer4``, so Grad-CAM can hook ``layer4[-1]``.
    The 7x7 stride-2 stem and the input max-pool are replaced so a 28x28 image
    still reaches the residual blocks at full resolution.
    """
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model
