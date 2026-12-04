"""DenseNet-121 multi-label chest X-ray classifier (CheXNet-style baseline)."""
import torch.nn as nn
from torchvision import models

from ..data.nih import LABELS

def build_densenet121(num_classes: int = len(LABELS), pretrained: bool = True) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model
