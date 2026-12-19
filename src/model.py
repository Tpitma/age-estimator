"""Age regression model: an ImageNet-pretrained CNN with a single-output head.

The network predicts a *normalised* age (z-score). The AgeRegressor wrapper
turns that back into years, so callers always get ages directly.
"""

import torch
import torch.nn as nn
from torchvision import models

ARCHS = ("resnet18", "resnet50", "mobilenet_v3", "efficientnet_b0")


def build_backbone(arch="resnet18", pretrained=True):
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, 1))
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.fc.in_features, 1))
    elif arch == "mobilenet_v3":
        m = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {ARCHS}")
    return m


class AgeRegressor(nn.Module):
    def __init__(self, arch="resnet18", pretrained=True, age_mean=33.0, age_std=20.0):
        super().__init__()
        self.arch = arch
        self.backbone = build_backbone(arch, pretrained)
        # Stored as buffers so they are saved inside the checkpoint.
        self.register_buffer("age_mean", torch.tensor(float(age_mean)))
        self.register_buffer("age_std", torch.tensor(float(age_std)))

    def forward(self, x):
        """Returns predicted age in years, shape (batch,)."""
        z = self.backbone(x).squeeze(1)
        return z * self.age_std + self.age_mean


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")  # Apple Silicon Macs
    return torch.device("cpu")


def save_checkpoint(path, model, img_size, extra=None):
    torch.save({
        "arch": model.arch,
        "img_size": img_size,
        "state_dict": model.state_dict(),
        **(extra or {}),
    }, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = AgeRegressor(arch=ckpt["arch"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict_with_flip(model, x):
    """Test-time augmentation: average the prediction with a mirrored copy."""
    return 0.5 * (model(x) + model(torch.flip(x, dims=[3])))
