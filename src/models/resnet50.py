import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


def build_resnet50(pretrained: bool = True, num_classes: int = 1) -> nn.Module:
    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model
