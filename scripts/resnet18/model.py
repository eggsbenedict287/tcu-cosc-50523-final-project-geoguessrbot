"""Pretrained ResNet-18 with a country-classification head."""
import torch.nn as nn
import torchvision

from common.cnn_pipeline import PretrainedBase


class ResNet18(PretrainedBase):
    """ImageNet-pretrained ResNet-18 adapted for ``num_classes`` countries.

    Partial freeze (``--freeze partial``) freezes ``conv1``, ``bn1``, ``layer1``,
    and ``layer2``; ``layer3``, ``layer4``, and ``fc`` remain trainable.
    """

    HEAD_ATTR = "fc"
    EARLY_PREFIXES = ("conv1", "bn1", "layer1", "layer2")

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze: str = "none",
    ) -> None:
        super().__init__(freeze=freeze)
        self.net = torchvision.models.get_model(
            "resnet18", weights="DEFAULT" if pretrained else None
        )
        self.net.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.net.fc.in_features, num_classes),
        )
        self._apply_freeze()
