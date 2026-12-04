"""Pretrained MobileNetV3-Large with a country-classification head."""
import torch.nn as nn
import torchvision

from common.cnn_pipeline import PretrainedBase


class MobileNetV3Large(PretrainedBase):
    """ImageNet-pretrained MobileNetV3-Large adapted for ``num_classes`` countries.

    Partial freeze (``--freeze partial``) freezes ``features[0..8]``;
    ``features[9..16]`` and ``classifier`` remain trainable.
    """

    HEAD_ATTR = "classifier"
    EARLY_PREFIXES = tuple(f"features.{i}" for i in range(9))

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze: str = "none",
    ) -> None:
        super().__init__(freeze=freeze)
        self.net = torchvision.models.get_model(
            "mobilenet_v3_large", weights="DEFAULT" if pretrained else None
        )
        # Keep the pretrained hidden Linear(960, 1280) + Hardswish; replace dropout and final Linear.
        self.net.classifier[2] = nn.Dropout(dropout)
        self.net.classifier[3] = nn.Linear(self.net.classifier[3].in_features, num_classes)
        self._apply_freeze()
