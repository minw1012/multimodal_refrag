#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMREFRAGConfig — all hyperparameters in one place.
"""
from dataclasses import dataclass, field


@dataclass
class MMREFRAGConfig:
    # ------------------------------------------------------------------ #
    # Visual encoder  (CLIP ViT-H-14, frozen during training)
    # ------------------------------------------------------------------ #
    clip_model_name: str = "ViT-H-14"
    clip_pretrained: str = "laion2b_s32b_b79k"   # open_clip pretrained tag
    clip_image_size: int = 224                    # CLIP default input resolution
    # ViT-H-14: patch_size=14 → (224/14)^2 = 256 patch tokens per image
    # hidden dim = 1280  (set automatically from model, stored here for clarity)
    clip_hidden_dim: int = 1280

    # ------------------------------------------------------------------ #
    # Text encoder  (frozen during training)
    # ------------------------------------------------------------------ #
    text_encoder_name: str = "roberta-base"
    text_encoder_dim: int = 768                   # RoBERTa-base hidden dim

    # ------------------------------------------------------------------ #
    # Multimodal decoder
    # ------------------------------------------------------------------ #
    decoder_name: str = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    decoder_embed_dim: int = 4096                 # overridden at runtime from model.get_input_embeddings()
    # ^ will be overridden at runtime from model.get_input_embeddings()

    # ------------------------------------------------------------------ #
    # Projectors  (clip_hidden_dim → decoder_embed_dim)
    # ------------------------------------------------------------------ #
    projector_hidden_dim: int = 2048              # intermediate MLP width

    # ------------------------------------------------------------------ #
    # Chunking / context
    # ------------------------------------------------------------------ #
    max_q_tokens: int = 128                       # max question tokens
    max_text_chunk_tokens: int = 128              # max tokens per text fact
    # images: always 256 patch tokens (compressed → 1, expanded → 256)

    # ------------------------------------------------------------------ #
    # SelectPolicy
    # ------------------------------------------------------------------ #
    policy_hidden_dim: int = 512
    # chunk is "expanded" (full patches/tokens) or "compressed" (1 CLS vector)
    # policy inputs: CLS embedding (1280 or 768) + modality_flag (1) + pos01 (1)
    # → in_dim = clip_hidden_dim + 2  for images
    #            text_encoder_dim + 2  for text  (handled in policy.py)

    # ------------------------------------------------------------------ #
    # Expansion policy sampling
    # ------------------------------------------------------------------ #
    max_expand_fraction: float = 0.5             # cap: at most 50% of chunks expanded

    # ------------------------------------------------------------------ #
    # Phase A (projector alignment via reconstruction)
    # ------------------------------------------------------------------ #
    phase_a_lr: float = 1e-4
    phase_a_epochs: int = 3
    phase_a_batch_size: int = 8

    # ------------------------------------------------------------------ #
    # Phase CPT (multimodal continual pre-training)
    # Unfreezes decoder LoRA; trains on:
    #   - text chunks : next-chunk prediction (CE)
    #   - image chunks: caption prediction (CE)
    #   - mixed seqs  : teacher-forced answer generation with random expand mask
    # ------------------------------------------------------------------ #
    phase_cpt_lr: float = 5e-5
    phase_cpt_epochs: int = 3
    phase_cpt_batch_size: int = 4
    phase_cpt_expand_frac: float = 0.1          # fraction of chunks randomly expanded during CPT

    # ------------------------------------------------------------------ #
    # Phase B — GRPO end-to-end
    # reward = -CE_loss(answer | Q, context)  (teacher-forced cross-entropy)
    # expansion cost controlled by max_expand_fraction hard constraint
    # advantage = (r - mean) / std  (GRPO group-relative)
    # ------------------------------------------------------------------ #
    phase_b_lr: float = 2e-5
    phase_b_epochs: int = 5
    phase_b_batch_size: int = 4
    phase_b_policy_lr: float = 1e-4              # policy usually needs higher lr
    decoder_lora_r: int = 16
    decoder_lora_alpha: int = 32
    decoder_lora_dropout: float = 0.05

    # GRPO group size: number of trajectories sampled per question
    grpo_group_size: int = 4

    # ------------------------------------------------------------------ #
    # General
    # ------------------------------------------------------------------ #
    seed: int = 1337
    grad_clip: float = 1.0
    warmup_ratio: float = 0.06
    weight_decay: float = 0.0

    # ------------------------------------------------------------------ #
    # Data
    # ------------------------------------------------------------------ #
    webqa_json: str = "data/WebQA_train_val.json"
    imgs_tsv: str = "data/imgs.tsv"
    imgs_lineidx: str = "data/imgs.lineidx"
    max_neg_imgs: int = 4    # sample up to N neg images per example (memory)
    max_neg_txts: int = 4    # sample up to N neg text facts per example

    # ------------------------------------------------------------------ #
    # Paths
    # ------------------------------------------------------------------ #
    output_dir: str = "runs/mm_refrag"

