"""EscortNet hybrid CNN-Transformer architecture (disease classification only —
no severity head: the source datasets carry no severity labels, so that branch
of the reference diagram is omitted rather than trained on invented labels).

Pipeline: CNN branch + Transformer branch -> CBAM(CNN final) -> Cross-Attention
Fusion(CBAM-CNN as Q, Transformer-final as K/V) in parallel with Multi-Scale
Feature Fusion(F2..F5 x T1..T4) -> concatenate -> 1x1 compress -> Global Average
Pool -> feature vector -> Disease Classification Head (Dense+ReLU+Dropout+Dense).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from escortnet.models.attention import CBAM, CrossAttentionFusion
from escortnet.models.cnn_branch import CNNBranch
from escortnet.models.cnn_branch import FINAL_CHANNELS as CNN_FINAL_CHANNELS
from escortnet.models.fusion import MultiScaleFeatureFusion
from escortnet.models.transformer_branch import FINAL_CHANNELS as TRANSFORMER_FINAL_CHANNELS
from escortnet.models.transformer_branch import TransformerBranch


class EscortNetHybrid(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone_stages: bool = True,
        fusion_dim: int = 1024,
        cbam_reduction: int = 16,
        cross_attention_embed_dim: int = 512,
        cross_attention_heads: int = 8,
        multiscale_channels: int = 128,
        multiscale_out_channels: int = 512,
        classifier_hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.cnn_branch = CNNBranch(pretrained=pretrained, freeze_stages=freeze_backbone_stages)
        self.transformer_branch = TransformerBranch(pretrained=pretrained, freeze_stages=freeze_backbone_stages)

        self.cbam = CBAM(CNN_FINAL_CHANNELS, reduction=cbam_reduction)
        self.cross_attention = CrossAttentionFusion(
            cnn_channels=CNN_FINAL_CHANNELS,
            transformer_channels=TRANSFORMER_FINAL_CHANNELS,
            embed_dim=cross_attention_embed_dim,
            num_heads=cross_attention_heads,
        )
        self.multiscale_fusion = MultiScaleFeatureFusion(
            per_scale_channels=multiscale_channels, out_channels=multiscale_out_channels
        )

        combined_channels = self.cross_attention.out_channels + self.multiscale_fusion.out_channels
        self.feature_compress = nn.Sequential(
            nn.Conv2d(combined_channels, fusion_dim, kernel_size=1),
            nn.BatchNorm2d(fusion_dim),
            nn.ReLU(inplace=True),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.disease_head = nn.Sequential(
            nn.Linear(fusion_dim, classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

        # Grad-CAM++ hooks into the CNN branch's last conv layer (per diagram: "uses
        # last convolutional features from CNN branch").
        self.gradcam_target_layer = self.cnn_branch.gradcam_target_layer

    def forward(self, x: torch.Tensor, return_features: bool = False):
        cnn_features = self.cnn_branch(x)
        transformer_features = self.transformer_branch(x)

        cnn_final_refined = self.cbam(cnn_features["final"])
        cross_attn_out = self.cross_attention(cnn_final_refined, transformer_features["final"])
        target_hw = cross_attn_out.shape[-2:]
        multiscale_out = self.multiscale_fusion(cnn_features, transformer_features, output_size=target_hw)

        combined = torch.cat([cross_attn_out, multiscale_out], dim=1)
        compressed = self.feature_compress(combined)
        pooled = self.gap(compressed).flatten(1)

        logits = self.disease_head(pooled)

        if return_features:
            return logits, pooled
        return logits


def build_model(cfg, num_classes: int) -> EscortNetHybrid:
    m = cfg.model
    return EscortNetHybrid(
        num_classes=num_classes,
        pretrained=m.pretrained,
        freeze_backbone_stages=m.freeze_backbone_stages,
        fusion_dim=m.fusion_dim,
        cbam_reduction=m.cbam_reduction,
        cross_attention_heads=m.cross_attention_heads,
        classifier_hidden_dim=m.classifier_hidden_dim,
        dropout=m.dropout,
    )
