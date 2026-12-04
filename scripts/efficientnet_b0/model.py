"""Pretrained EfficientNet-B0 with a country-classification head."""
import torch.nn as nn
import torchvision

from common.cnn_pipeline import PretrainedBase


class EfficientNetB0(PretrainedBase):
    """ImageNet-pretrained EfficientNet-B0 adapted for ``num_classes`` countries.

    Partial freeze (``--freeze partial``) freezes ``features[0..4]`` (stem +
    first 4 MBConv stages); ``features[5..8]`` and ``classifier`` remain trainable.
    """

    HEAD_ATTR = "classifier"
    EARLY_PREFIXES = tuple(f"features.{i}" for i in range(5))

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
        freeze: str = "none",
    ) -> None:
        super().__init__(freeze=freeze)
        self.net = torchvision.models.get_model(
            "efficientnet_b0", weights="DEFAULT" if pretrained else None
        )
        self.net.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.net.classifier[1].in_features, num_classes),
        )
        self._apply_freeze()
