import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, ResNet101_Weights, ResNet152_Weights,
    VGG11_Weights, VGG11_BN_Weights, VGG13_Weights, VGG13_BN_Weights,
    VGG16_Weights, VGG16_BN_Weights, VGG19_Weights, VGG19_BN_Weights,
    MobileNet_V2_Weights, MobileNet_V3_Small_Weights, MobileNet_V3_Large_Weights
)

def resnet(size):
    if size == '18':

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '34':

        weights = ResNet34_Weights.IMAGENET1K_V1
        model = models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '50':

        weights = ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '101':

        weights = ResNet101_Weights.IMAGENET1K_V1
        model = models.resnet101(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)

    elif size == '152':

        weights = ResNet152_Weights.IMAGENET1K_V1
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

def vgg(size, batch_norm=False):
    """size: '11', '13', '16' ou '19'. batch_norm=True usa a variante _bn."""
    if (size, batch_norm) not in VGG_VARIANTS:
        raise ValueError(f"VGG inválida: size={size!r}, batch_norm={batch_norm}")

    builder, weights = VGG_VARIANTS[(size, batch_norm)]
    model = builder(weights=weights)
    # classifier = [Linear, ReLU, Dropout, Linear, ReLU, Dropout, Linear(4096, 1000)]
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)

    return model

# MobileNet

MOBILENET_VARIANTS = {
    'v2': (models.mobilenet_v2, MobileNet_V2_Weights.IMAGENET1K_V1),
    'v3_small': (models.mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    'v3_large': (models.mobilenet_v3_large, MobileNet_V3_Large_Weights.IMAGENET1K_V1),
}

def mobilenet(version):
    """version: 'v2', 'v3_small' ou 'v3_large'."""
    if version not in MOBILENET_VARIANTS:
        raise ValueError(f"MobileNet inválida: version={version!r}")

    builder, weights = MOBILENET_VARIANTS[version]
    model = builder(weights=weights)
    # A última camada do classifier é a Linear(..., 1000) nas três versões
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)

    return model