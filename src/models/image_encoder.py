import torch.nn as nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)


class ImageEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Remove classification head
        self.backbone.fc = nn.Identity()

    def forward(self, x):
        return self.backbone(x)