"""ResNet-18 sa 7 izlaza (pozadina + 6 tipova defekata)."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.experiment_1_resnet.config import NUM_CLASSES


def build_model(pretrained: bool = True) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.fc.in_features, NUM_CLASSES))
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for name, param in model.named_parameters():
        if not name.startswith("fc."):
            param.requires_grad = trainable
