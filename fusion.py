"""Multi-Scale Feature Fusion: fuses CNN/Transformer feature pairs at each shared
resolution (56x56, 28x28, 14x14, 7x7 -> "Low/Mid/High/Global-Level" in the
reference diagram), then compresses all four fused scales into one 7x7 map.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# (cnn_key, cnn_channels, transformer_key, transformer_channels)
SCALE_PAIRS = [
    ("f2", 24, "t1", 96),    # 56x56 - low-level
    ("f3", 40, "t2", 192),   # 28x28 - mid-level
    ("f4", 112, "t3", 384),  # 14x14 - high-level
    ("f5", 320, "t4", 768),  # 7x7   - global-level
]


class ScaleFusionBlock(nn.Module):
    def __init__(self, cnn_channels: int, transformer_channels: int, out_channels: int):
        super().__init__()
        self.compress = nn.Sequential(
            nn.Conv2d(cnn_channels + transformer_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, cnn_feat: torch.Tensor, transformer_feat: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([cnn_feat, transformer_feat], dim=1)
        return self.compress(fused)


class MultiScaleFeatureFusion(nn.Module):
    """`output_size` is the spatial size all four fused scales get pooled to before
    concatenation. It is set dynamically per forward call to match whatever the
    CNN/Transformer branches' final-stage spatial size actually is for the given
    input resolution (e.g. 7x7 for 224px input, 5x5 for 160px input), rather than
    a fixed constant, so the model works at any configured image_size.
    """

    def __init__(self, per_scale_channels: int = 128, out_channels: int = 512):
        super().__init__()
        self.blocks = nn.ModuleDict(
            {
                cnn_key: ScaleFusionBlock(cnn_ch, t_ch, per_scale_channels)
                for cnn_key, cnn_ch, t_key, t_ch in SCALE_PAIRS
            }
        )
        self.final_compress = nn.Sequential(
            nn.Conv2d(per_scale_channels * len(SCALE_PAIRS), out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.out_channels = out_channels

    def forward(self, cnn_features: dict[str, torch.Tensor], transformer_features: dict[str, torch.Tensor], output_size) -> torch.Tensor:
        fused_scales = []
        for cnn_key, _, t_key, _ in SCALE_PAIRS:
            fused = self.blocks[cnn_key](cnn_features[cnn_key], transformer_features[t_key])
            fused_scales.append(nn.functional.adaptive_avg_pool2d(fused, output_size))
        concatenated = torch.cat(fused_scales, dim=1)
        return self.final_compress(concatenated)
