#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Loss functions for multimodal REFRAG.

Phase A — visual alignment:
    Reconstruction loss: CLIP CLS → project → decoder predicts caption tokens.
    model.phase_a_forward() already returns this loss directly.

Phase B — REINFORCE end-to-end:
    total_loss = gen_loss + policy_loss
    model.phase_b_forward() already returns both.

This file provides contrastive_loss as an optional auxiliary signal.
It can be added to Phase B's total_loss with a small weight (e.g. 0.1)
to push pos chunk CLS embeddings closer to the query and neg farther away.

NOTE: contrastive_loss operates in the PROJECTED space (after VisualProjector
/ TextProjector), so gradients flow back into the projectors — not into the
frozen encoders.
"""
import torch
import torch.nn.functional as F
from typing import List


def contrastive_loss(
    query_emb: torch.Tensor,       # [D_dec]  — projected Q CLS (mean of Q tokens)
    chunk_embs: torch.Tensor,      # [N, D_dec] — projected chunk CLS vectors
    is_pos: List[bool],            # [N]
    temperature: float = 0.07,
) -> torch.Tensor:
    """
    InfoNCE-style contrastive loss in the decoder embedding space.

    For each positive chunk, treat all negatives as negatives in InfoNCE.
    Returns 0 if there are no positives or no negatives.

    Gradients flow through chunk_embs → projectors.
    query_emb is detached (Q token embeddings are from frozen decoder embed table).

    Args:
        query_emb  : [D_dec] — mean of projected Q token embeddings (detached)
        chunk_embs : [N, D_dec] — projected CLS for all chunks
        is_pos     : [N] — True for ground-truth positive chunks
        temperature: InfoNCE temperature (default 0.07, CLIP convention)

    Returns:
        scalar loss tensor
    """
    pos_mask = torch.tensor(is_pos, dtype=torch.bool, device=chunk_embs.device)
    neg_mask = ~pos_mask

    n_pos = pos_mask.sum().item()
    n_neg = neg_mask.sum().item()

    if n_pos == 0 or n_neg == 0:
        return torch.tensor(0.0, device=chunk_embs.device)

    q = F.normalize(query_emb.detach(), dim=-1)          # [D_dec]
    c = F.normalize(chunk_embs, dim=-1)                  # [N, D_dec]

    # Similarity of query to every chunk
    sims = (c @ q) / temperature                         # [N]

    pos_sims = sims[pos_mask]                            # [n_pos]
    neg_sims = sims[neg_mask]                            # [n_neg]

    # For each positive, compute InfoNCE: log(exp(pos) / (exp(pos) + sum(exp(neg))))
    loss = torch.tensor(0.0, device=chunk_embs.device)
    for p_sim in pos_sims:
        denom = torch.cat([p_sim.unsqueeze(0), neg_sims])
        loss = loss + (-p_sim + torch.logsumexp(denom, dim=0))

    return loss / n_pos
