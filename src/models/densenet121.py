import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights


def build_densenet121(pretrained: bool = True, num_classes: int = 1) -> nn.Module:
    weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = densenet121(weights=weights)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, num_classes)
    return model