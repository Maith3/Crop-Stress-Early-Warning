"""PyTorch Multimodal Spatial Convolutional Neural Network (Conv2D + Context MLP).

Processes genuine 2D geospatial satellite patches (MODIS MOD13Q1, MOD11A2, WorldCover 2021,
and District Spatial Mask) via PyTorch Conv2d + BatchNorm2d + ReLU + MaxPool2d + AdaptiveAvgPool2d,
and fuses them with hydro-meteorological, soil-wetness, and crop/district/season context embeddings.
Strictly excludes GRU, LSTM, Transformer, and traditional ML algorithms.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class SpatialPatchCNN(nn.Module):
    """2D Convolutional encoder for (B, C_img, H, W) geospatial district patches."""

    def __init__(self, in_channels: int, base_channels: int = 32, out_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 64 -> 32

            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 32 -> 16

            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),  # 16 -> 8

            nn.Conv2d(base_channels * 4, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        h = self.features(x_img).flatten(1)
        return self.dropout(h)


class MultimodalSpatialCNN(nn.Module):
    """
    Multimodal 2D Spatial CNN combining:
      1. Geospatial Conv2d Patch Branch: (B, 8, 64, 64) MODIS + WorldCover + District Mask
      2. Weather, Soil Wetness & Crop Context MLP Branch: CHIRPS + NASA POWER + Crop/District/Season Embeddings

    Outputs standardized within-crop log-yield deviation `pred_z` and reconstructed `pred_log_yield`:
        pred_log_yield = baseline_log + crop_scale * pred_z
    """

    def __init__(
        self,
        img_channels: int,
        context_dim: int,
        n_crops: int,
        n_districts: int,
        n_seasons: int,
        base_channels: int = 32,
        cnn_out_dim: int = 128,
        context_hidden_dim: int = 96,
        fusion_hidden_dim: int = 96,
        dropout: float = 0.25,
        emb_crop: int = 16,
        emb_district: int = 12,
        emb_season: int = 4,
        modality_mode: str = "full",
    ) -> None:
        super().__init__()
        self.modality_mode = modality_mode

        self.spatial_cnn = SpatialPatchCNN(
            in_channels=img_channels,
            base_channels=base_channels,
            out_dim=cnn_out_dim,
            dropout=dropout,
        )

        self.crop_emb = nn.Embedding(n_crops, emb_crop)
        self.district_emb = nn.Embedding(n_districts, emb_district)
        self.season_emb = nn.Embedding(n_seasons, emb_season)

        ctx_in = context_dim + emb_crop + emb_district + emb_season
        self.context_mlp = nn.Sequential(
            nn.Linear(ctx_in, context_hidden_dim),
            nn.LayerNorm(context_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(context_hidden_dim, cnn_out_dim),
            nn.LayerNorm(cnn_out_dim),
            nn.ReLU(inplace=True),
        )

        self.gate_net = nn.Sequential(
            nn.Linear(cnn_out_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(cnn_out_dim * 2, fusion_hidden_dim),
            nn.LayerNorm(fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden_dim, fusion_hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden_dim // 2, 1),
        )

    def forward(
        self,
        x_img: torch.Tensor,
        x_ctx: torch.Tensor,
        crop_idx: torch.Tensor,
        district_idx: torch.Tensor,
        season_idx: torch.Tensor,
        baseline_log: torch.Tensor,
        crop_scale: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        h_spatial = self.spatial_cnn(x_img)

        c_e = self.crop_emb(crop_idx)
        d_e = self.district_emb(district_idx)
        s_e = self.season_emb(season_idx)

        if self.modality_mode == "spatial_cnn_only":
            ctx_in = torch.cat([torch.zeros_like(x_ctx), c_e, d_e, s_e], dim=-1)
        else:
            ctx_in = torch.cat([x_ctx, c_e, d_e, s_e], dim=-1)

        h_ctx = self.context_mlp(ctx_in)

        if self.modality_mode == "spatial_cnn_only":
            h_ctx = torch.zeros_like(h_ctx)
        elif self.modality_mode == "context_only":
            h_spatial = torch.zeros_like(h_spatial)

        concat_rep = torch.cat([h_spatial, h_ctx], dim=-1)
        gates = torch.softmax(self.gate_net(concat_rep), dim=-1)  # (B, 2): [spatial_cnn, context_mlp]

        fused = torch.cat([h_spatial * gates[:, 0:1], h_ctx * gates[:, 1:2]], dim=-1)
        pred_z = self.fusion_head(fused).squeeze(-1)
        pred_log_yield = baseline_log + crop_scale * pred_z

        return {
            "pred_z": pred_z,
            "pred_log_yield": pred_log_yield,
            "modality_gates": gates,
        }
