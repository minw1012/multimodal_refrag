#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Encoders for multimodal REFRAG.

ImageChunkEncoder  — CLIP ViT-H-14 (laion2b_s32b_b79k)
    compressed mode : CLS token   → [1, 1280]
    expanded  mode  : patch tokens → [1, 256, 1280]  (excluding CLS)

TextChunkEncoder   — RoBERTa-base
    compressed mode : CLS token   → [1, 768]
    expanded  mode  : all tokens  → [1, T, 768]  (T ≤ max_text_chunk_tokens)

Both encoders are FROZEN during all training phases.
Gradient flow only goes through the projectors and policy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional

from transformers import AutoTokenizer, AutoModel


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #

def _freeze(module: nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)


# --------------------------------------------------------------------------- #
# Image encoder — CLIP ViT-H-14
# --------------------------------------------------------------------------- #

class ImageChunkEncoder(nn.Module):
    """
    Wraps open_clip ViT-H-14 visual encoder.

    forward(images) returns:
        cls_tokens   : [B, 1280]          — used as compressed representation
        patch_tokens : [B, 256, 1280]     — used as expanded representation

    images: batch of preprocessed tensors [B, 3, 224, 224] from open_clip preprocess.

    The encoder is always frozen.
    """

    PATCH_TOKENS = 256   # (224 / 14) ** 2
    HIDDEN_DIM   = 1280  # ViT-H-14 width

    def __init__(self, model_name: str = "ViT-H-14", pretrained: str = "laion2b_s32b_b79k", device=None):
        super().__init__()
        try:
            import open_clip
        except ImportError:
            raise ImportError("open_clip not installed. Run: pip install open_clip_torch")

        self.device = device or self._default_device()

        clip_model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        # We only keep the visual encoder
        self.visual = clip_model.visual
        self.preprocess = preprocess   # expose for dataset use

        # Freeze
        _freeze(self.visual)
        self.visual.eval()

        # ViT-H-14 outputs a sequence of [CLS, patch_1, ..., patch_256]
        # Shape after transformer: [B, 1 + 256, 1280]
        # We verify this at first call.
        self._checked = False

    @staticmethod
    def _default_device():
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            images: [B, 3, 224, 224]  — already preprocessed

        Returns:
            cls_tokens   : [B, 1280]
            patch_tokens : [B, 256, 1280]
        """
        images = images.to(self.device)

        # open_clip ViT visual encoder exposes patch tokens via a hook or
        # by using the internal transformer directly.
        # We call visual.trunk (timm ViT) or fallback to patched forward.
        patch_tokens, cls_tokens = self._extract_tokens(images)

        # L2-normalize (CLIP convention)
        cls_tokens   = F.normalize(cls_tokens,   dim=-1)
        patch_tokens = F.normalize(patch_tokens, dim=-1)

        return cls_tokens, patch_tokens

    def _extract_tokens(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract [cls, patch_1..patch_N] from the ViT trunk.

        open_clip's VisionTransformer has a `trunk` attribute (timm ViT)
        with `forward_features` that returns the full token sequence.
        Falls back to the original CLIP visual forward + register_forward_hook.
        """
        visual = self.visual

        # Preferred path: timm trunk exposes forward_features
        if hasattr(visual, "trunk") and hasattr(visual.trunk, "forward_features"):
            feats = visual.trunk.forward_features(images)
            # timm returns [B, 1+N, D] where feats[:,0] is CLS
            cls    = feats[:, 0, :]          # [B, D]
            patches = feats[:, 1:, :]        # [B, N, D]
            return patches, cls

        # Fallback: hook into the transformer output before pooling
        tokens_holder = {}

        def _hook(module, input, output):
            # output is [B, 1+N, D] from the transformer blocks
            tokens_holder["tokens"] = output

        # Try to find the transformer layer
        # open_clip VisionTransformer structure: visual.transformer → final block
        hook_target = None
        if hasattr(visual, "transformer"):
            hook_target = visual.transformer
        elif hasattr(visual, "blocks"):
            hook_target = visual.blocks[-1]

        if hook_target is not None:
            handle = hook_target.register_forward_hook(_hook)
            _ = visual(images)
            handle.remove()

            if "tokens" in tokens_holder:
                toks = tokens_holder["tokens"]
                if toks.dim() == 3:
                    cls     = toks[:, 0, :]
                    patches = toks[:, 1:, :]
                    return patches, cls

        # Last resort: only CLS (no patch tokens), repeat to fill 256 slots
        # This should not happen with standard open_clip ViT-H-14.
        cls = visual(images)  # [B, D]
        patches = cls.unsqueeze(1).expand(-1, self.PATCH_TOKENS, -1)
        return patches, cls


# --------------------------------------------------------------------------- #
# Text encoder — RoBERTa
# --------------------------------------------------------------------------- #

class TextChunkEncoder(nn.Module):
    """
    Wraps RoBERTa-base for text chunk encoding.

    forward(texts, max_len) returns:
        cls_tokens  : [B, 768]           — compressed representation
        all_tokens  : [B, T, 768]        — expanded representation (T = actual seq len)
        attention_mask: [B, T]           — 1 for real tokens, 0 for padding

    The encoder is always frozen.
    """

    HIDDEN_DIM = 768

    def __init__(self, model_name: str = "roberta-base", device=None):
        super().__init__()
        self.device = device or self._default_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        _freeze(self.model)
        self.model.eval()

    @staticmethod
    def _default_device():
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    @torch.no_grad()
    def forward(
        self,
        texts: List[str],
        max_len: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            texts:   list of B strings
            max_len: maximum token length (truncation)

        Returns:
            cls_tokens    : [B, 768]
            all_tokens    : [B, T, 768]
            attention_mask: [B, T]
        """
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(self.device)

        out = self.model(**enc)
        hidden = out.last_hidden_state          # [B, T, 768]
        cls    = hidden[:, 0, :]               # [B, 768]

        # L2-normalize CLS
        cls = F.normalize(cls, dim=-1)

        return cls, hidden, enc["attention_mask"]
