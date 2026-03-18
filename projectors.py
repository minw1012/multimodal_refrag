#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Projectors — map encoder outputs into decoder embedding space.

VisualProjector : CLIP hidden dim (1280) → decoder embed dim
TextProjector   : RoBERTa hidden dim (768) → decoder embed dim

Both are 2-layer MLPs with Tanh activation (same style as original REFRAG).
These are TRAINED in both Phase A and Phase B.
"""
import torch
import torch.nn as nn


class VisualProjector(nn.Module):
    """
    Projects CLIP ViT-H-14 tokens (CLS or patch) into decoder embedding space.

    Used in two modes:
        compressed : project CLS token [B, 1280] → [B, 1, D_dec]
        expanded   : project patch tokens [B, 256, 1280] → [B, 256, D_dec]

    The same linear weights handle both; batch dims are transparent to Linear.
    """

    def __init__(self, in_dim: int = 1280, out_dim: int = 2048, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., in_dim]  — any leading batch/sequence dims OK

        Returns:
            [..., out_dim]
        """
        return self.net(x)


class TextProjector(nn.Module):
    """
    Projects RoBERTa tokens (CLS or all tokens) into decoder embedding space.

    Used in two modes:
        compressed : project CLS token [B, 768] → [B, 1, D_dec]
        expanded   : project all tokens [B, T, 768] → [B, T, D_dec]
    """

    def __init__(self, in_dim: int = 768, out_dim: int = 2048, hidden_dim: int = 2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [..., in_dim]

        Returns:
            [..., out_dim]
        """
        return self.net(x)
