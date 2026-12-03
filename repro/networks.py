"""Independently written task adaptations, NOT recovered paper implementations.

See docs/REPRODUCIBILITY.md for architecture and attribution boundaries.
"""
import torch
from torch import nn
import torch.nn.functional as F

from models import DeepUnfoldedMLEM, normalize_image
from repro.compton_reference import ComptonNetReference
from repro.dense_deconnet import DenseDeconNet


class DenseBlock(nn.Module):
    def __init__(self, channels, growth=8, layers=4):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv2d(channels + i * growth, growth, 3, padding=1)
            for i in range(layers)
        ])

    def forward(self, x):
        for conv in self.layers:
            x = torch.cat((x, F.relu(conv(x))), dim=1)
        return x


class DenseDeconNet2DAdapted(nn.Module):
    """Three dense blocks; an explicitly new 2D dense-deconvolution baseline."""
    def __init__(self, width=32):
        super().__init__()
        self.stem = nn.Conv2d(1, width, 3, padding=1)
        self.blocks = nn.ModuleList([DenseBlock(width) for _ in range(3)])
        self.transitions = nn.ModuleList([nn.Conv2d(width + 32, width, 1) for _ in range(3)])
        self.head = nn.Conv2d(width, 1, 3, padding=1)

    def forward(self, x):
        x = F.relu(self.stem(x))
        for block, transition in zip(self.blocks, self.transitions):
            x = F.relu(transition(block(x)))
        return normalize_image(F.softplus(self.head(x)))


class ComptonNetEventsAdapted(nn.Module):
    """New accepted-event MLP/mean-pooling adapter, not ComptonNet-v1/v2.

    Shared event MLP 8->64->128; permutation-invariant mean; image MLP
    128->256->H*W; softplus and unit-mass normalization. No CNN/backprojection
    input and no use of the source-position labels as features.
    """
    def __init__(self, shape=(81, 81)):
        super().__init__()
        self.shape = tuple(shape)
        self.events = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU())
        self.image = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, shape[0] * shape[1]))

    def forward(self, events):
        x = self.image(self.events(events).mean(dim=1))
        return normalize_image(F.softplus(x).view(-1, 1, *self.shape))


def double_conv(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class UNetSmall(nn.Module):
    """New two-level U-Net; interpolation to skip size supports odd grids."""
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.mid = double_conv(1, 16), double_conv(16, 32), double_conv(32, 64)
        self.d2, self.d1 = double_conv(96, 32), double_conv(48, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        a = self.e1(x); b = self.e2(F.avg_pool2d(a, 2))
        x = self.mid(F.avg_pool2d(b, 2))
        x = self.d2(torch.cat((F.interpolate(x, size=b.shape[-2:], mode="nearest"), b), 1))
        x = self.d1(torch.cat((F.interpolate(x, size=a.shape[-2:], mode="nearest"), a), 1))
        return normalize_image(F.softplus(self.head(x)))


def make_model(name, cfg, shape):
    if name == "dense-reference":
        return DenseDeconNet(spatial_dims=2)
    if name == "compton-reference":
        return ComptonNetReference(shape=shape)
    if name == "dense-adapted":
        return DenseDeconNet2DAdapted()
    if name == "compton-adapted":
        return ComptonNetEventsAdapted(shape)
    if name == "unet":
        return UNetSmall()
    if name not in ("unfolded", "no-correction", "gamma-only", "fixed"):
        raise ValueError(f"Unknown model {name}")
    model = DeepUnfoldedMLEM(cfg["gamma_init"], cfg["correction_init"], cfg["layers"],
                             use_correction=name == "unfolded")
    for key, p in model.named_parameters():
        enabled = name != "fixed"
        if name == "gamma-only":
            enabled = key.endswith("raw_gamma")
        elif name == "no-correction":
            enabled = ".cnn." not in key
        p.requires_grad_(enabled)
    return model


def predict(model, name, batch, depth):
    if isinstance(model, DeepUnfoldedMLEM):
        return model(batch["op"], batch["y"], batch["target"].shape[-2:],
                     b=batch["background"], depth=depth)[-1]
    if name == "compton-reference":
        return model(batch["events"])
    if name == "compton-adapted":
        return model(batch["events"])
    # Common deterministic input for image CNNs: observed RL image or CC
    # backprojection. Mean intensity 1 avoids 1/(H*W) input magnitudes.
    x = batch["y"] if batch["task"] == "rl" else batch["op"].adjoint(batch["y"])
    x = normalize_image(x) * (x.shape[-2] * x.shape[-1])
    out = model(x)
    # The reference microscopy head is signed; this Poisson-image adapter is not.
    return normalize_image(F.softplus(out)) if name == "dense-reference" else out
