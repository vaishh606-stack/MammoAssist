"""Untrained PyTorch architecture scaffold for four-view research experiments.

Inputs are ordered [LCC, LMLO, RCC, RMLO]. Output logits and heatmaps are raw
model outputs. They are not calibrated probabilities, BI-RADS assessments,
or clinical findings. Train and validate on appropriately licensed,
patient-separated data before considering any research inference.
"""
from __future__ import annotations

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised only without ML extras
    raise ImportError("Install the ML extras: pip install -r requirements-ml.txt") from exc


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class FourViewFusionNet(nn.Module):
    """Compact baseline: shared encoder + cross-view attention + per-view heatmaps.

    Tensor input: [batch, 4, 1, height, width].
    Output dictionary:
      malignancy_logit: [batch, 1] raw uncalibrated logit
      density_logits: [batch, 4] research density-class logits (requires labels)
      lesion_heatmaps: [batch, 4, 1, height/8, width/8] raw localization logits
    """

    view_order = ("LCC", "LMLO", "RCC", "RMLO")

    def __init__(self, feature_dim: int = 128, attention_heads: int = 4, layers: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(1, 32, stride=2),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, feature_dim, stride=2),
        )
        self.view_pool = nn.AdaptiveAvgPool2d(1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=attention_heads,
            dim_feedforward=feature_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.cross_view = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        # Explicitly encode which of the four ordered projections each token represents.
        self.view_embeddings = nn.Parameter(torch.zeros(1, 4, feature_dim))
        nn.init.normal_(self.view_embeddings, mean=0.0, std=0.02)
        self.malignancy_head = nn.Sequential(
            nn.LayerNorm(feature_dim * 4),
            nn.Linear(feature_dim * 4, feature_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 1),
        )
        self.density_head = nn.Linear(feature_dim * 4, 4)
        self.heatmap_head = nn.Conv2d(feature_dim, 1, kernel_size=1)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if images.ndim != 5 or images.shape[1] != 4 or images.shape[2] != 1:
            raise ValueError("Expected input shape [B, 4, 1, H, W] ordered LCC, LMLO, RCC, RMLO.")
        batch, views, channels, height, width = images.shape
        flattened = images.reshape(batch * views, channels, height, width)
        feature_maps = self.encoder(flattened)
        view_features = self.view_pool(feature_maps).flatten(1).reshape(batch, views, -1)
        attended = self.cross_view(view_features + self.view_embeddings)
        fused = attended.reshape(batch, -1)
        heatmaps = self.heatmap_head(feature_maps).reshape(batch, views, 1, feature_maps.shape[-2], feature_maps.shape[-1])
        return {
            "malignancy_logit": self.malignancy_head(fused),
            "density_logits": self.density_head(fused),
            "lesion_heatmaps": heatmaps,
        }
