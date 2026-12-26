"""CBAM (channel + spatial attention) and Cross-Attention Fusion between the CNN
and Transformer branches, matching the reference diagram's attention/fusion block.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_out = self.mlp(self.avg_pool(x).view(b, c))
        max_out = self.mlp(self.max_pool(x).view(b, c))
        scale = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out, _ = x.max(dim=1, keepdim=True)
        scale = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class CBAM(nn.Module):
    """Channel attention followed by spatial attention (Woo et al., 2018)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class CrossAttentionFusion(nn.Module):
    """Query = CNN features, Key/Value = Transformer features (both NCHW, same
    spatial size). Flattens each to spatial tokens, runs multi-head scaled
    dot-product attention, then concatenates the attended output back onto the
    (CBAM-refined) CNN features, matching the diagram's
    "Concatenation (CNN Features + Attention Output)" step.
    """

    def __init__(self, cnn_channels: int, transformer_channels: int, embed_dim: int, num_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.q_proj = nn.Conv2d(cnn_channels, embed_dim, kernel_size=1)
        self.k_proj = nn.Conv2d(transformer_channels, embed_dim, kernel_size=1)
        self.v_proj = nn.Conv2d(transformer_channels, embed_dim, kernel_size=1)
        self.mha = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.out_channels = cnn_channels + embed_dim

    def forward(self, cnn_feat: torch.Tensor, transformer_feat: torch.Tensor) -> torch.Tensor:
        b, _, h, w = cnn_feat.shape
        q = self.q_proj(cnn_feat).flatten(2).transpose(1, 2)          # (B, HW, embed_dim)
        k = self.k_proj(transformer_feat).flatten(2).transpose(1, 2)
        v = self.v_proj(transformer_feat).flatten(2).transpose(1, 2)

        attn_out, _ = self.mha(q, k, v)                                # (B, HW, embed_dim)
        attn_out = attn_out.transpose(1, 2).reshape(b, self.embed_dim, h, w)

        return torch.cat([cnn_feat, attn_out], dim=1)                  # (B, cnn_channels+embed_dim, H, W)
