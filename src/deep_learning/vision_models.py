"""PyTorch image classifiers; optional dependencies."""
import torch.nn as nn
from torchvision import models


class BasicCNN(nn.Module):
    def __init__(self,n_classes):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),
            nn.Dropout(.2),nn.Linear(128,n_classes))
    def forward(self,x): return self.net(x)


def get_vision_model(name,n_classes,pretrained=False):
    # Set pretrained=True for ImageNet transfer learning (requires weight download).
    if name=="cnn": return BasicCNN(n_classes)
    if name=="resnet18":
        m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc=nn.Linear(m.fc.in_features,n_classes)
    elif name=="mobilenet_v3":
        m=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,n_classes)
    elif name=="efficientnet_b0":
        m=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,n_classes)
    elif name=="convnext_tiny":
        m=models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,n_classes)
    else: raise ValueError(f"Unknown image model: {name}")
    return m
