"""
Track A model: pretrained backbone + two classification heads.

Architecture:
  image [B,3,224,224]
    → backbone (ResNet-18, ImageNet weights, fc replaced by Identity)
    → features [B,512]
    → dropout
    → sleeve_head Linear(512,5) → sleeve_logits [B,5]
    → length_head Linear(512,9) → length_logits [B,9]

Logits are raw (no softmax) — masking and loss are applied downstream.
"""

import torch.nn as nn
import torchvision.models as models


class TrackAModel(nn.Module):
    def __init__(self, backbone="resnet18", pretrained=True, dropout=0.2):
        super().__init__()

        # Load backbone with ImageNet weights
        weights = "IMAGENET1K_V1" if pretrained else None
        self.backbone = getattr(models, backbone)(weights=weights)

        # The backbone's fc layer outputs 1000 ImageNet classes — we don't need it.
        # Replace with Identity so forward() returns the 512-d feature vector instead.
        feat_dim = self.backbone.fc.in_features  # 512 for resnet18, 2048 for resnet50
        self.backbone.fc = nn.Identity()

        self.drop = nn.Dropout(p=dropout)
        self.sleeve_head = nn.Linear(feat_dim, 5)
        self.length_head = nn.Linear(feat_dim, 9)

    def forward(self, x):
        features = self.backbone(x)         # [B, 512]
        features = self.drop(features)      # [B, 512]
        sleeve_logits = self.sleeve_head(features)  # [B, 5]
        length_logits = self.length_head(features)  # [B, 9]
        return sleeve_logits, length_logits


def set_backbone_trainable(model, trainable):
    """Freeze or unfreeze the backbone parameters.

    Used for two-stage training: Stage A freezes the backbone and trains
    only the heads; Stage B unfreezes everything for fine-tuning.
    """
    for param in model.backbone.parameters():
        param.requires_grad = trainable
