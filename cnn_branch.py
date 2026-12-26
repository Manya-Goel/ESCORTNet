"""CNN branch: EfficientNet-B0 (torchvision), exposing multi-scale feature maps.

Stage outputs (input 224x224) mirror the reference diagram's F1..F5:
  F1 112x112x16 (features[1])   F2 56x56x24 (features[2])
  F3 28x28x40  (features[3])    F4 14x14x112 (features[5])
  F5 7x7x320   (features[7])    final 7x7x1280 (features[8])
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

MULTISCALE_INDICES = {"f1": 1, "f2": 2, "f3": 3, "f4": 5, "f5": 7}
MULTISCALE_CHANNELS = {"f1": 16, "f2": 24, "f3": 40, "f4": 112, "f5": 320}
FINAL_CHANNELS = 1280


class CNNBranch(nn.Module):
    def __init__(self, pretrained: bool = True, freeze_stages: bool = False):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features  # nn.Sequential of 9 stages

        if freeze_stages:
            # Freeze the low-level stages (generic edge/texture filters transfer well;
            # keep the last two stages trainable so the model can adapt to leaf lesions).
            for idx in range(0, 6):
                for p in self.features[idx].parameters():
                    p.requires_grad = False

        # Grad-CAM++ target layer: the last conv layer of the final MBConv block.
        self.gradcam_target_layer = self.features[8][0]

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs: dict[str, torch.Tensor] = {}
        h = x
        for i, stage in enumerate(self.features):
            h = stage(h)
            for name, idx in MULTISCALE_INDICES.items():
                if i == idx:
                    outputs[name] = h
        outputs["final"] = h  # 7x7x1280
        return outputs
