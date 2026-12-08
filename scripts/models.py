import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, ResNet101_Weights, ResNet152_Weights,
    VGG11_Weights, VGG11_BN_Weights, VGG13_Weights, VGG13_BN_Weights,
    VGG16_Weights, VGG16_BN_Weights, VGG19_Weights, VGG19_BN_Weights,
    MobileNet_V2_Weights, MobileNet_V3_Small_Weights, MobileNet_V3_Large_Weights,
    ConvNeXt_Tiny_Weights
)

def resnet(size, pretrained=True):
    # pretrained=False builds the bare architecture, to load a trained checkpoint without downloads
    if size == '18':

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '34':

        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '50':

        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '101':

        weights = ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet101(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '152':

        weights = ResNet152_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet152(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)
    
    return model

# VGG

VGG_VARIANTS = {
    ('11', False): (models.vgg11, VGG11_Weights.IMAGENET1K_V1),
    ('11', True): (models.vgg11_bn, VGG11_BN_Weights.IMAGENET1K_V1),
    ('13', False): (models.vgg13, VGG13_Weights.IMAGENET1K_V1),
    ('13', True): (models.vgg13_bn, VGG13_BN_Weights.IMAGENET1K_V1),
    ('16', False): (models.vgg16, VGG16_Weights.IMAGENET1K_V1),
    ('16', True): (models.vgg16_bn, VGG16_BN_Weights.IMAGENET1K_V1),
    ('19', False): (models.vgg19, VGG19_Weights.IMAGENET1K_V1),
    ('19', True): (models.vgg19_bn, VGG19_BN_Weights.IMAGENET1K_V1),
}

def vgg(size, batch_norm=False, pretrained=True):
    """size: '11', '13', '16' ou '19'. batch_norm=True usa a variante _bn."""
    if (size, batch_norm) not in VGG_VARIANTS:
        raise ValueError(f"VGG inválida: size={size!r}, batch_norm={batch_norm}")

    builder, weights = VGG_VARIANTS[(size, batch_norm)]
    model = builder(weights=weights if pretrained else None)
    # classifier = [Linear, ReLU, Dropout, Linear, ReLU, Dropout, Linear(4096, 1000)]
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)

    return model

# MobileNet

MOBILENET_VARIANTS = {
    'v2': (models.mobilenet_v2, MobileNet_V2_Weights.IMAGENET1K_V1),
    'v3_small': (models.mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    'v3_large': (models.mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V1),
}

def mobilenet(version, pretrained=True):
    """version: 'v2', 'v3_small' ou 'v3_large'."""
    if version not in MOBILENET_VARIANTS:
        raise ValueError(f"MobileNet inválida: version={version!r}")

    builder, weights = MOBILENET_VARIANTS[version]
    model = builder(weights=weights if pretrained else None)
    # A última camada do classifier é a Linear(..., 1000) nas três versões
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)

    return model

# ConvNeXt

def convnext_tiny(pretrained=True):
    model = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
    # classifier = [LayerNorm2d, Flatten, Linear(768, 1000)]
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)

    return model

# Swin-B pretrained on aerial images (SatlasPretrain)

# Weights of allenai/satlas-pretrain on Hugging Face, aerial_swinb_si.pth (0.5-2 m/px RGB aerial
# imagery, single image). Downloaded by hand: not in git, 504 MB.
SATLAS_WEIGHTS = Path(os.environ.get("SATLAS_WEIGHTS",
                                     Path(__file__).resolve().parent.parent / "weights" / "aerial_swinb_si.pth"))


def satlas_swinb_aerial(pretrained=True):
    """torchvision Swin-V2-B with the SatlasPretrain aerial backbone. It expects RGB in [0, 1],
    without ImageNet normalization (train.TileTransform does that for models named satlas_*)."""
    model = models.swin_v2_b()
    if pretrained:
        state = torch.load(SATLAS_WEIGHTS, map_location="cpu", weights_only=True)
        prefix = "backbone.backbone."
        missing, unexpected = model.load_state_dict(
            {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}, strict=False)
        if unexpected or any(not k.startswith("head.") for k in missing):
            raise RuntimeError(f"SatlasPretrain weights do not fit: missing {missing}, unexpected {unexpected}")
    model.head = nn.Linear(model.head.in_features, 2)
    return model
