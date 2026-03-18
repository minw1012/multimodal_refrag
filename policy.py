#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MultimodalSelectPolicy — decides which chunks to expand vs. compress.

Input per chunk:
    cls_emb      : [D_enc]   CLS vector from CLIP (1280) or RoBERTa (768)
    modality_flag: scalar    0.0 = text, 1.0 = image
    pos01        : scalar    normalized position in the chunk list [0, 1]

Output per chunk:
    logit  : scalar   Bernoulli logit for expand probability

The policy uses a shared MLP that accepts a fixed-size input regardless of
encoder dim. We project both modalities to a common dim first.

GRPO training (Phase B):
    For each question, G trajectories are sampled (each with a different
    expand mask z_i ∈ {0,1}^N).  Reward per trajectory:
        R = -CE_loss(answer | Q, context)
    where CE_loss is teacher-forced cross-entropy on the ground-truth answer.
    Expansion cost is controlled by max_expand_fraction hard constraint.
    Advantage: A_i = (R_i − mean(R)) / std(R)
    Policy loss: −mean_i( A_i · log π(z_i | Q, C) )
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


# --------------------------------------------------------------------------- #
# Policy network
# --------------------------------------------------------------------------- #

class MultimodalSelectPolicy(nn.Module):
    """
    Shared policy for image and text chunks.

    Both modalities are projected to `common_dim` before the decision MLP,
    so the policy can compare image and text chunks on equal footing.

    Architecture:
        [visual_proj | text_proj] → common_dim
        MLP(common_dim + 2) → 1 logit
              ↑ +2 for modality_flag and pos01
    """

    def __init__(
        self,
        clip_dim: int = 1280,
        text_dim: int = 768,
        common_dim: int = 512,
        hidden_dim: int = 512,
    ):
        super().__init__()

        # Per-modality projections to a shared space
        self.visual_proj = nn.Linear(clip_dim, common_dim)
        self.text_proj   = nn.Linear(text_dim,  common_dim)

        # Decision MLP: common_dim + modality_flag(1) + pos01(1)
        self.mlp = nn.Sequential(
            nn.Linear(common_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        cls_embs: torch.Tensor,        # [N, D_enc]  mixed image+text CLS vectors
        modality_flags: torch.Tensor,  # [N]         0=text, 1=image
        pos01: torch.Tensor,           # [N]         normalized positions [0,1]
    ) -> torch.Tensor:
        """
        Args:
            cls_embs       : [N, D_enc]  — D_enc is CLIP dim (1280) for images,
                                           RoBERTa dim (768) for text.
                                           NOTE: caller must split and project separately.
            modality_flags : [N]
            pos01          : [N]

        Returns:
            logits: [N]   Bernoulli logits (expand if sigmoid(logit) > 0.5)

        Usage pattern — caller splits by modality:
            img_mask = modality_flags == 1
            txt_mask = modality_flags == 0
            common = torch.zeros(N, common_dim)
            common[img_mask] = self.visual_proj(cls_embs[img_mask])
            common[txt_mask] = self.text_proj(cls_embs[txt_mask])
            ... but forward() does this internally for convenience.
        """
        N = cls_embs.size(0)
        device = cls_embs.device
        common_dim = self.visual_proj.out_features

        common = torch.zeros(N, common_dim, device=device, dtype=cls_embs.dtype)

        img_mask = modality_flags.bool()
        txt_mask = ~img_mask

        if img_mask.any():
            common[img_mask] = self.visual_proj(cls_embs[img_mask])
        if txt_mask.any():
            common[txt_mask] = self.text_proj(cls_embs[txt_mask])

        # Concatenate auxiliary inputs
        flags = modality_flags.unsqueeze(-1).float()   # [N, 1]
        pos   = pos01.unsqueeze(-1).float()            # [N, 1]
        x = torch.cat([common, flags, pos], dim=-1)   # [N, common_dim+2]

        logits = self.mlp(x).squeeze(-1)               # [N]
        return logits


# --------------------------------------------------------------------------- #
# GRPO sampler  (used during Phase B training)
# --------------------------------------------------------------------------- #

class GRPOSampler:
    """
    Group Relative Policy Optimisation (GRPO) helper for the expansion policy.

    For each question, G trajectories (expand masks) are sampled.  Each gets
    a scalar reward.  Advantage is computed relative to the group mean, which
    acts as a built-in baseline — no EMA state needed.

    Usage:
        sampler = GRPOSampler()

        # sample G masks for the same question
        masks, log_probs = sampler.sample_group(logits, G=4)
        # masks    : list of G  [N] bool tensors
        # log_probs: list of G  scalar tensors

        # evaluate each mask → compute reward per trajectory
        rewards = [compute_reward(mask) for mask in masks]   # list of G scalars

        # compute GRPO policy loss
        loss = sampler.grpo_loss(log_probs, rewards)
        loss.backward()
    """

    def sample(
        self,
        logits: torch.Tensor,          # [N]
        max_expand_fraction: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample one expand mask from Bernoulli(sigmoid(logits)).

        Returns:
            mask     : [N] bool
            log_prob : scalar — sum log-prob of the sampled mask
        """
        probs = torch.sigmoid(logits)
        dist  = torch.distributions.Bernoulli(probs=probs)
        mask  = dist.sample().bool()

        # Cap expansion
        N = logits.size(0)
        max_expand = max(1, int(round(max_expand_fraction * N)))
        if mask.sum().item() > max_expand:
            topk_idx = torch.topk(logits, k=max_expand).indices
            mask = torch.zeros_like(mask)
            mask[topk_idx] = True

        log_prob = dist.log_prob(mask.float()).sum()
        return mask, log_prob

    def sample_group(
        self,
        logits: torch.Tensor,          # [N]
        G: int,
        max_expand_fraction: float = 0.5,
    ) -> Tuple[list, list]:
        """
        Sample G independent masks for the same logits.

        Returns:
            masks     : list of G [N] bool tensors
            log_probs : list of G scalar tensors
        """
        masks, log_probs = [], []
        for _ in range(G):
            mask, lp = self.sample(logits, max_expand_fraction)
            masks.append(mask)
            log_probs.append(lp)
        return masks, log_probs

    @staticmethod
    def grpo_loss(
        log_probs: list,    # list of G scalar tensors (requires_grad)
        rewards:   list,    # list of G float scalars
    ) -> torch.Tensor:
        """
        GRPO policy loss (DeepSeekMath, Shao et al. 2024; REFRAG, Lin et al. 2025).

        advantage_i = (reward_i - mean(rewards)) / std(rewards)
        loss = -mean_i( advantage_i * log_prob_i )

        Std-normalization prevents reward scale from affecting gradient
        magnitude and stabilises training across different reward ranges.
        When all rewards are identical (std < eps), returns zero loss.
        """
        import torch as _torch
        rewards_t = _torch.tensor(rewards, dtype=_torch.float32)
        mean_r    = rewards_t.mean()
        std_r     = rewards_t.std()
        if std_r < 1e-8:
            # All rewards identical → zero advantage → no update
            return _torch.tensor(0.0, dtype=_torch.float32,
                                 device=log_probs[0].device,
                                 requires_grad=True)
        advantages = (rewards_t - mean_r) / std_r   # [G]

        loss = _torch.tensor(0.0, dtype=_torch.float32,
                             device=log_probs[0].device,
                             requires_grad=False)
        for i, lp in enumerate(log_probs):
            loss = loss + (-advantages[i].to(lp.device) * lp)
        return loss / len(log_probs)
