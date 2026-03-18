#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py — Three-phase training CLI for MultimodalREFRAG.

Follows the REFRAG paper (Lin et al., 2025) training recipe adapted for
multimodal (image + text) chunks from the WebQA dataset.

Design notes & tuning knobs
----------------------------
- Decoder model: Default is Qwen/Qwen3-30B-A3B-Instruct-2507 (MoE, 3B active
  params).  Consider upgrading to a larger dense model (e.g. Qwen2.5-7B) if
  hardware allows — larger decoders learn projected embeddings faster and
  improve YesNo accuracy.  Change via --decoder flag.
- GRPO group size G: Default G=4 (--grpo_G).  Larger G (8 or 16) gives lower
  variance advantage estimates but costs proportionally more memory.  If
  max_expand_fraction caps many masks to the same top-k, increase G so
  trajectories remain diverse.
- Multi-GPU: Launch with torchrun for DDP (select GPUs via CUDA_VISIBLE_DEVICES):
      CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 -m multimodal_refrag.train <phase> [args...]
      CUDA_VISIBLE_DEVICES=2,5 torchrun --nproc_per_node=2 -m multimodal_refrag.train <phase> [args...]

═════════════════════════════════════════════════════════════════════════════
Phase A — Reconstruction Curriculum (Projector Alignment, Decoder FROZEN)
═════════════════════════════════════════════════════════════════════════════
Goal:
  Train VisualProjector and TextProjector to map encoder CLS tokens into
  decoder embedding space via a reconstruction curriculum.  Decoder is FROZEN.

  For each chunk:
    Image: CLIP CLS [1280] → VisualProjector → [D_dec]
           repeated T times → decoder reconstructs caption
    Text:  RoBERTa CLS [768] → TextProjector → [D_dec]
           repeated T times → decoder reconstructs original text

  Loss: CE reconstruction loss.  Best ckpt = lowest train loss.

Trained:   VisualProjector, TextProjector
Frozen:    encoders, decoder, policy

═════════════════════════════════════════════════════════════════════════════
Phase CPT — Multimodal Continual Pre-training (Encoder–Decoder Alignment)
═════════════════════════════════════════════════════════════════════════════
Goal:
  After Phase A the projectors can map CLS vectors into decoder embedding
  space, but the decoder has never seen those compressed embeddings as context.
  Phase CPT closes this gap by unfreezing decoder LoRA and training on three
  complementary tasks simultaneously:

  Task 1 — Text next-chunk prediction (mirrors REFRAG paper CPT):
    compressed_text_chunk_emb  →  decoder predicts next chunk tokens

  Task 2 — Image caption prediction (multimodal adaptation of CPT):
    compressed_image_emb  →  decoder predicts image caption tokens
    (images have no natural "next paragraph"; caption is the closest proxy)

  Task 3 — Mixed-context answer generation:
    Randomly expand cfg.phase_cpt_expand_frac of chunks, build a mixed
    compressed/expanded context, teacher-force the answer:
    [Q_emb | mixed_ctx_emb]  →  decoder predicts answer tokens

  Task 3 is the critical bridge to Phase B: it forces the decoder to extract
  answer-relevant information from projected embeddings under the same
  compress/expand mixing that the expansion policy will later control.

  Loss: CE over target token positions (sum of all three tasks).
  Best ckpt = lowest val answer-generation loss (Task 3 only).

Trained:   VisualProjector, TextProjector, Decoder (LoRA)
Frozen:    encoders, policy

═════════════════════════════════════════════════════════════════════════════
Phase B — GRPO End-to-End
═════════════════════════════════════════════════════════════════════════════
Goal:
  Train the expansion policy end-to-end with Group Relative Policy
  Optimisation (GRPO).  For each question, G expand masks are sampled;
  rewards are computed for each trajectory and the advantage is the
  reward relative to the group mean — no EMA baseline required.

  R = -CE_loss(answer | Q, context)  = -log(perplexity)
  where CE_loss is the mean per-token cross-entropy (teacher-forced) on
  the ground-truth answer.  This is monotonically equivalent to
  -perplexity (since PPL = exp(CE)), matching the REFRAG paper's reward
  design (Appendix A.1), but numerically more stable (PPL can explode).
  Expansion cost is controlled by max_expand_fraction hard constraint
  (not a soft penalty).

  advantage_i = (R_i − mean(R)) / std(R)      (GRPO group-relative)
  policy_loss = −mean_i(advantage_i · log π(z_i | Q, C))

Models:
  - Image encoder     : CLIP ViT-H-14                            — FROZEN
  - Text encoder      : RoBERTa-base                             — FROZEN
  - VisualProjector   : Linear(1280→hidden→D_dec)                — FROZEN
  - TextProjector     : Linear(768→hidden→D_dec)                 — FROZEN
  - SelectPolicy      : MLP(common_dim+2→hidden→1) per chunk     — TRAINED
  - Decoder           : Qwen/Qwen3-30B-A3B-Instruct-2507 + LoRA           — FROZEN

  Note: In Phase B the generator is frozen; only the policy is updated.
  Projectors were already aligned in Phase A and CPT.

Compress / Expand design:
  ┌─────────────┬─────────────────────────────────┬────────────────────────────┐
  │ Chunk Type  │ Compress Mode                   │ Expand Mode                │
  ├─────────────┼─────────────────────────────────┼────────────────────────────┤
  │ Text        │ RoBERTa CLS → TextProjector     │ original text              │
  │             │ → [1, D_dec]                    │ → decoder embedding layer  │
  │             │                                 │ → [T, D_dec]               │
  ├─────────────┼─────────────────────────────────┼────────────────────────────┤
  │ Image       │ CLIP CLS → VisualProjector      │ CLIP 256 patch tokens      │
  │             │ → [1, D_dec]                    │ → VisualProjector          │
  │             │                                 │ → [256, D_dec]             │
  └─────────────┴─────────────────────────────────┴────────────────────────────┘

Losses:
  Phase A / CPT: CE reconstruction / answer-generation loss
  Phase B:       GRPO policy loss = −mean_i(A_i · log π(z_i))
                 A_i = (R_i − mean(R)) / std(R),  R = −CE_loss

Validation metrics:
  - primary      : EM for YesNo / token-F1 for all other Qcate  (best-ckpt selector)
  - F1 / EM      : answer quality
  - expand_ratio : mean fraction of chunks expanded

═════════════════════════════════════════════════════════════════════════════
Usage
═════════════════════════════════════════════════════════════════════════════
    # Optional for all training phases:
    #   --max_samples N  limits how many samples are loaded for that phase

    # Use CUDA_VISIBLE_DEVICES to select GPUs

    # Phase A: Train projectors (reconstruction curriculum, decoder frozen)
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
        -m multimodal_refrag.train phase_a \
        --data_root multimodal_refrag \
        --output_dir runs/mm_refrag \
        --decoder Qwen/Qwen3-30B-A3B-Instruct-2507 \
        --max_samples 1000 \
        --epochs 3 --batch_size 8

    # Phase CPT: Align encoder-decoder with multimodal CPT (load Phase A ckpt)
    CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
        -m multimodal_refrag.train phase_cpt \
        --data_root multimodal_refrag \
        --output_dir runs/mm_refrag \
        --decoder Qwen/Qwen3-30B-A3B-Instruct-2507 \
        --phase_a_ckpt runs/mm_refrag/phase_a_best.pt \
        --max_samples 1000 \
        --epochs 3 --batch_size 4 --lora_r 16

    # Phase B: Train expansion policy via GRPO (load Phase CPT ckpt)
    CUDA_VISIBLE_DEVICES=2,5 torchrun --nproc_per_node=2 \
        -m multimodal_refrag.train phase_b \
        --output_dir runs/mm_refrag \
        --decoder Qwen/Qwen3-30B-A3B-Instruct-2507 \
        --phase_cpt_ckpt runs/mm_refrag/phase_cpt_best.pt \
        --max_samples 1000 \
        --epochs 5 --batch_size 4 \
        --grpo_G 8 \
        --policy_lr 1e-4 --lora_r 16

"""
import os
import json
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import get_linear_schedule_with_warmup

from .config import MMREFRAGConfig
from .dataset import WebQADataset, webqa_collate_fn
from .model import MultimodalREFRAG


# --------------------------------------------------------------------------- #
# Distributed utilities
# --------------------------------------------------------------------------- #

def setup_distributed():
    """Initialize DDP if launched via torchrun / torch.distributed.launch."""
    if "RANK" not in os.environ:
        return 0, 1, False          # rank, world_size, is_distributed
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world_size, True


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = 0) -> bool:
    return rank == 0


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #

def auto_device() -> torch.device:
    """Auto-detect the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Evaluation metrics
# --------------------------------------------------------------------------- #

def compute_f1(pred: str, ref: str) -> float:
    """Token-level F1 between prediction and reference strings."""
    pred_tokens = pred.lower().split()
    ref_tokens  = ref.lower().split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    from collections import Counter
    pred_count = Counter(pred_tokens)
    ref_count  = Counter(ref_tokens)
    common = sum((pred_count & ref_count).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall    = common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def compute_em(pred: str, ref: str) -> float:
    """Exact match (case-insensitive, stripped)."""
    return float(pred.strip().lower() == ref.strip().lower())


def score_sample(pred: str, ref: str, qcate: str) -> dict:
    """
    Return the appropriate metric for a sample.
    YesNo → EM;  all others → token F1.
    Always returns both for logging.
    """
    f1 = compute_f1(pred, ref)
    em = compute_em(pred, ref)
    primary = em if qcate.lower() == "yesno" else f1
    return {"f1": f1, "em": em, "primary": primary}


def evaluate_val(model, val_dataset, max_samples: int = None) -> dict:
    """
    Run model.generate() on val set, compute F1/EM per sample.

    Primary metric: EM for YesNo, F1 for all other Qcate.

    Returns dict with:
        primary   : mean primary metric (used for best-ckpt selection)
        f1        : mean F1 across all samples (answer quality)
        em        : mean EM across all samples (answer quality)
        by_qcate  : {qcate: {primary, f1, em, n}}
        expand_ratio: mean fraction of chunks expanded
        n_samples : total samples evaluated
    """
    model.eval()
    primaries   = []
    f1_scores   = []
    em_scores   = []
    expand_rats = []
    by_qcate    = {}

    indices = list(range(len(val_dataset)))
    if max_samples is not None:
        indices = indices[:max_samples]

    with torch.no_grad():
        for idx in indices:
            sample = val_dataset[idx]
            if not sample["chunks"]:
                continue
            result = model.generate(sample, max_new_tokens=64)
            pred   = result["answer"]
            ref    = sample["answer"]
            qcate  = sample.get("Qcate", "unknown")

            scores = score_sample(pred, ref, qcate)
            primaries.append(scores["primary"])
            f1_scores.append(scores["f1"])
            em_scores.append(scores["em"])

            meta = result.get("meta", {})
            n_exp   = meta.get("n_expanded", 0)
            n_total = meta.get("n_total", 1)
            expand_rats.append(n_exp / max(n_total, 1))

            cat = by_qcate.setdefault(qcate, {"primary": [], "f1": [], "em": []})
            cat["primary"].append(scores["primary"])
            cat["f1"].append(scores["f1"])
            cat["em"].append(scores["em"])

    def _mean(lst):
        return float(np.mean(lst)) if lst else 0.0

    by_qcate_summary = {
        k: {
            "primary": _mean(v["primary"]),
            "f1":      _mean(v["f1"]),
            "em":      _mean(v["em"]),
            "n":       len(v["primary"]),
            "metric":  "EM" if k.lower() == "yesno" else "F1",
        }
        for k, v in by_qcate.items()
    }

    model.train()
    return {
        "primary":      _mean(primaries),
        "f1":           _mean(f1_scores),
        "em":           _mean(em_scores),
        "by_qcate":     by_qcate_summary,
        "expand_ratio": _mean(expand_rats),
        "n_samples":    len(primaries),
    }


def save_checkpoint(model: MultimodalREFRAG, path: str, extra: dict = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        "visual_proj": model.visual_proj.state_dict(),
        "text_proj":   model.text_proj.state_dict(),
        "policy":      model.policy.state_dict(),
    }
    # Save LoRA decoder weights if peft is available
    try:
        state["decoder_lora"] = {
            k: v for k, v in model.decoder.state_dict().items()
            if "lora_" in k
        }
    except Exception:
        pass
    if extra:
        state.update(extra)
    torch.save(state, path)
    print(f"[ckpt] saved → {path}")


def load_checkpoint(model: MultimodalREFRAG, path: str, strict_decoder: bool = False):
    state = torch.load(path, map_location=model.device, weights_only=True)
    if "visual_proj" in state:
        model.visual_proj.load_state_dict(state["visual_proj"])
    if "text_proj" in state:
        model.text_proj.load_state_dict(state["text_proj"])
    if "policy" in state:
        model.policy.load_state_dict(state["policy"])
    if "decoder_lora" in state and state["decoder_lora"]:
        missing, _ = model.decoder.load_state_dict(
            state["decoder_lora"], strict=False
        )
        if strict_decoder and missing:
            print(f"[ckpt] missing decoder keys: {missing[:5]}")
    print(f"[ckpt] loaded ← {path}")


def get_trainable_params(model: MultimodalREFRAG, phase: str):
    """Return parameter groups for optimizer."""
    if phase == "a":
        return [
            {"params": list(model.visual_proj.parameters()) +
                       list(model.text_proj.parameters()),
             "lr": model.cfg.phase_a_lr},
        ]
    elif phase == "b":
        # Phase B (GRPO): only policy is trained
        return [
            {"params": list(model.policy.parameters()),
             "lr": model.cfg.phase_b_policy_lr},
        ]
    raise ValueError(f"Unknown phase: {phase}")


def freeze_for_phase(model: MultimodalREFRAG, phase: str):
    """Freeze everything, then unfreeze what phase needs."""
    # Encoders always frozen (already set in __init__)
    # Freeze all trainable modules first
    for p in model.visual_proj.parameters():
        p.requires_grad_(False)
    for p in model.text_proj.parameters():
        p.requires_grad_(False)
    for p in model.policy.parameters():
        p.requires_grad_(False)
    for p in model.decoder.parameters():
        p.requires_grad_(False)

    if phase == "a":
        # Phase A: train both projectors (compress mode alignment)
        for p in model.visual_proj.parameters():
            p.requires_grad_(True)
        for p in model.text_proj.parameters():
            p.requires_grad_(True)

    elif phase == "b":
        # Phase B (GRPO): only the expansion policy is updated;
        # projectors and decoder are frozen (already aligned in Phase A/CPT)
        for p in model.policy.parameters():
            p.requires_grad_(True)


# --------------------------------------------------------------------------- #
# Phase A training
# --------------------------------------------------------------------------- #

def train_phase_a(cfg: MMREFRAGConfig, args):
    rank, world_size, distributed = setup_distributed()
    seed_everything(cfg.seed + rank)

    device = torch.device(f"cuda:{rank}") if distributed else auto_device()

    model = MultimodalREFRAG(cfg).to(device)
    freeze_for_phase(model, "a")

    # Dataset: need both image and text chunks for Phase A (compress mode training)
    import open_clip
    _, _, preprocess = open_clip.create_model_and_transforms(
        cfg.clip_model_name, pretrained=cfg.clip_pretrained
    )
    dataset = WebQADataset(cfg, split="train", clip_preprocess=preprocess,
                           data_root=args.data_root, img_only=False,
                           max_samples=args.max_samples)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True) if distributed else None
    loader  = DataLoader(dataset, batch_size=cfg.phase_a_batch_size,
                         shuffle=(sampler is None),
                         sampler=sampler,
                         collate_fn=webqa_collate_fn, num_workers=0)

    # Wrap trainable modules with DDP
    if distributed:
        model.visual_proj = DDP(model.visual_proj, device_ids=[rank])
        model.text_proj   = DDP(model.text_proj, device_ids=[rank])

    param_groups = get_trainable_params(model, "a")
    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    total_steps = len(loader) * cfg.phase_a_epochs
    sch = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=int(cfg.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    best_loss = float("inf")
    output_dir = Path(args.output_dir)
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(cfg.phase_a_epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        total_loss = 0.0
        count = 0

        for step, batch in enumerate(loader):
            chunks = []
            for sample in batch:
                chunks.extend(sample["chunks"])

            if not chunks:
                continue

            opt.zero_grad()
            loss = model.phase_a_forward(chunks)

            if loss.item() == 0.0:
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.visual_proj.parameters()) + list(model.text_proj.parameters()),
                cfg.grad_clip
            )
            opt.step()
            sch.step()

            total_loss += loss.item()
            count += 1

            if step % 100 == 0 and is_main_process(rank):
                avg = total_loss / max(count, 1)
                print(f"[Phase A] epoch={epoch+1} step={step} loss={avg:.4f}")

        epoch_loss = total_loss / max(count, 1)
        if is_main_process(rank):
            print(f"[Phase A] epoch={epoch+1} avg_loss={epoch_loss:.4f}")
            ckpt_path = str(output_dir / f"phase_a_epoch{epoch+1}.pt")
            save_checkpoint(model, ckpt_path, extra={"epoch": epoch + 1, "loss": epoch_loss})
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                save_checkpoint(model, str(output_dir / "phase_a_best.pt"))

    if is_main_process(rank):
        print(f"[Phase A] Done. Best loss={best_loss:.4f}")
    cleanup_distributed()


# --------------------------------------------------------------------------- #
# Loss curve plotting (Phase CPT)
# --------------------------------------------------------------------------- #

def _plot_cpt_loss(output_dir, train_step_losses, epoch_train_losses, epoch_val_losses):
    """Save Phase CPT loss curves as PNG. Requires matplotlib (optional dep)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Phase CPT] matplotlib not installed — skipping loss plot. "
              "Install with: pip install matplotlib")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: per-step training loss (smoothed)
    ax = axes[0]
    steps  = [s for s, _ in train_step_losses]
    losses = [l for _, l in train_step_losses]
    ax.plot(steps, losses, alpha=0.2, color="C0", linewidth=0.5, label="raw")
    # Smoothed (exponential moving average)
    if len(losses) > 1:
        alpha = 0.01
        smoothed = [losses[0]]
        for l in losses[1:]:
            smoothed.append(alpha * l + (1 - alpha) * smoothed[-1])
        ax.plot(steps, smoothed, color="C0", linewidth=1.5, label="smoothed")
    ax.set_xlabel("Global Step")
    ax.set_ylabel("Train Loss (CE)")
    ax.set_title("Phase CPT — Per-Step Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: epoch-level train vs val loss
    ax = axes[1]
    if epoch_train_losses:
        ep_t = [e for e, _ in epoch_train_losses]
        lo_t = [l for _, l in epoch_train_losses]
        ax.plot(ep_t, lo_t, "o-", color="C0", label="train (avg)")
    if epoch_val_losses:
        ep_v = [e for e, _ in epoch_val_losses]
        lo_v = [l for _, l in epoch_val_losses]
        ax.plot(ep_v, lo_v, "s-", color="C3", label="val (answer gen)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (CE)")
    ax.set_title("Phase CPT — Epoch Train vs Val Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(1, max(len(epoch_train_losses), len(epoch_val_losses)) + 1))

    plt.tight_layout()
    plot_path = Path(output_dir) / "phase_cpt_loss.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[Phase CPT] loss curve saved → {plot_path}")


# --------------------------------------------------------------------------- #
# Phase CPT training
# --------------------------------------------------------------------------- #

def train_phase_cpt(cfg: MMREFRAGConfig, args):
    """
    Multimodal Continual Pre-training.

    Three interleaved tasks per sample:
      1. Text next-chunk prediction  (CE on next chunk tokens)
      2. Image caption prediction    (CE on caption tokens)
      3. Mixed-context answer gen    (CE on answer tokens, random expand mask)

    Only Task 3 loss is used for val/best-ckpt selection (mirrors Phase B).
    """
    rank, world_size, distributed = setup_distributed()
    seed_everything(cfg.seed + rank)

    device = torch.device(f"cuda:{rank}") if distributed else auto_device()

    model = MultimodalREFRAG(cfg).to(device)

    if args.phase_a_ckpt and Path(args.phase_a_ckpt).exists():
        load_checkpoint(model, args.phase_a_ckpt)
        if is_main_process(rank):
            print(f"[Phase CPT] loaded Phase A weights from {args.phase_a_ckpt}")

    # Unfreeze: projectors + decoder LoRA; encoders and policy stay frozen
    for p in model.visual_proj.parameters():
        p.requires_grad_(True)
    for p in model.text_proj.parameters():
        p.requires_grad_(True)
    for p in model.policy.parameters():
        p.requires_grad_(False)
    for p in model.decoder.parameters():
        p.requires_grad_(False)
    for name, p in model.decoder.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)

    # Wrap with DDP (only trainable modules need wrapping, but we wrap the
    # whole decoder since LoRA params are scattered inside it)
    if distributed:
        model.visual_proj = DDP(model.visual_proj, device_ids=[rank])
        model.text_proj   = DDP(model.text_proj, device_ids=[rank])
        model.decoder     = DDP(model.decoder, device_ids=[rank],
                                find_unused_parameters=True)

    import open_clip
    _, _, preprocess = open_clip.create_model_and_transforms(
        cfg.clip_model_name, pretrained=cfg.clip_pretrained
    )
    dataset = WebQADataset(cfg, split="train", clip_preprocess=preprocess,
                           data_root=args.data_root, img_only=False,
                           max_samples=args.max_samples)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True) if distributed else None
    loader  = DataLoader(dataset, batch_size=1, shuffle=(sampler is None),
                         sampler=sampler,
                         collate_fn=webqa_collate_fn, num_workers=0)
    val_dataset = WebQADataset(cfg, split="val", clip_preprocess=preprocess,
                               data_root=args.data_root, img_only=True,
                               max_samples=args.max_samples)

    proj_params    = list(model.visual_proj.parameters()) + list(model.text_proj.parameters())
    decoder_params = [p for p in model.decoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": proj_params,    "lr": cfg.phase_cpt_lr},
         {"params": decoder_params, "lr": cfg.phase_cpt_lr}],
        weight_decay=cfg.weight_decay,
    )
    total_steps = len(loader) * cfg.phase_cpt_epochs
    sch = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=int(cfg.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    best_val_loss = float("inf")
    output_dir = Path(args.output_dir)
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)

    # Loss tracking for plotting
    plot_loss = getattr(args, "plot_loss", False)
    train_step_losses = []   # (global_step, loss)
    epoch_train_losses = []  # (epoch, avg_loss)
    epoch_val_losses   = []  # (epoch, val_loss)
    global_step = 0

    for epoch in range(cfg.phase_cpt_epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        total_loss = 0.0
        count = 0

        for step, batch in enumerate(loader):
            sample = batch[0]
            if not sample["chunks"]:
                continue

            opt.zero_grad()
            loss = _phase_cpt_forward(model, sample, cfg)

            if loss is None or not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj_params + decoder_params, cfg.grad_clip)
            opt.step()
            sch.step()

            loss_val = loss.item()
            total_loss += loss_val
            count += 1
            global_step += 1
            train_step_losses.append((global_step, loss_val))

            if step % 100 == 0 and is_main_process(rank):
                avg = total_loss / max(count, 1)
                print(f"[Phase CPT] epoch={epoch+1} step={step} loss={avg:.4f}")

        epoch_loss = total_loss / max(count, 1)
        epoch_train_losses.append((epoch + 1, epoch_loss))

        if is_main_process(rank):
            print(f"[Phase CPT] epoch={epoch+1} avg_loss={epoch_loss:.4f}")

            val_loss = _phase_cpt_val(model, val_dataset, cfg, max_samples=500)
            epoch_val_losses.append((epoch + 1, val_loss))
            print(f"[Phase CPT] val answer_loss={val_loss:.4f}")

            ckpt_path = str(output_dir / f"phase_cpt_epoch{epoch+1}.pt")
            save_checkpoint(model, ckpt_path, extra={"epoch": epoch + 1, "val_loss": val_loss})
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, str(output_dir / "phase_cpt_best.pt"),
                                extra={"val_loss": best_val_loss})
                print(f"[Phase CPT] ** new best val loss={best_val_loss:.4f} → saved phase_cpt_best.pt")

        if distributed:
            dist.barrier()

    if is_main_process(rank):
        print(f"[Phase CPT] Done. Best val loss={best_val_loss:.4f}")

        loss_history = {
            "train_steps": train_step_losses,
            "train_epochs": epoch_train_losses,
            "val_epochs": epoch_val_losses,
        }
        loss_json_path = output_dir / "phase_cpt_loss.json"
        with open(loss_json_path, "w") as f:
            json.dump(loss_history, f, indent=2)
        print(f"[Phase CPT] loss history saved → {loss_json_path}")

        if plot_loss:
            _plot_cpt_loss(output_dir, train_step_losses, epoch_train_losses, epoch_val_losses)

    cleanup_distributed()


def _phase_cpt_forward(model, sample: dict, cfg):
    """
    CPT loss for one sample: mean of (Task1 + Task2 + Task3) CE losses.

    Task 1 — text next-chunk prediction:
      compress chunk_i → predict chunk_{i+1} tokens
    Task 2 — image caption prediction:
      compress image → predict caption tokens
    Task 3 — mixed-context answer generation:
      random expand mask at phase_cpt_expand_frac → teacher-force answer
    """
    device   = model.device
    chunks   = sample["chunks"]
    question = sample["question"]
    answer   = sample["answer"]

    total_loss = torch.tensor(0.0, device=device)
    count = 0

    # --- Task 1: text next-chunk prediction ---
    txt_chunks = [(i, c) for i, c in enumerate(chunks) if c["type"] == "text"]
    for k in range(len(txt_chunks) - 1):
        _, c_cur = txt_chunks[k]
        _, c_nxt = txt_chunks[k + 1]
        text_cur = c_cur.get("text", "").strip()
        text_nxt = c_nxt.get("text", "").strip()
        if not text_cur or not text_nxt:
            continue
        with torch.no_grad():
            cls_batch, _, _ = model.txt_encoder([text_cur],
                                                max_len=cfg.max_text_chunk_tokens)
        proj = model.text_proj(cls_batch[0].to(device)).unsqueeze(0).unsqueeze(0)  # [1,1,D]
        nxt_ids = model.dec_tokenizer(
            text_nxt, truncation=True, max_length=cfg.max_text_chunk_tokens,
            return_tensors="pt"
        ).input_ids.to(device)                                                     # [1,T]
        T = nxt_ids.size(1)
        if T == 0:
            continue
        nxt_emb = model.decoder.get_input_embeddings()(nxt_ids)                   # [1,T,D]
        inputs  = torch.cat([proj, nxt_emb], dim=1)                               # [1,1+T,D]
        labels  = torch.full((1, 1 + T), -100, dtype=torch.long, device=device)
        labels[0, 1:] = nxt_ids[0]
        attn = torch.ones(1, 1 + T, dtype=torch.long, device=device)
        out  = model.decoder(inputs_embeds=inputs, attention_mask=attn, labels=labels)
        total_loss = total_loss + out.loss
        count += 1

    # --- Task 2: image caption prediction ---
    img_chunks = [c for c in chunks if c["type"] == "image"]
    if img_chunks:
        img_tensors, captions = [], []
        for c in img_chunks:
            cap = c.get("text", "").strip()
            if isinstance(c["image"], torch.Tensor) and cap:
                img_tensors.append(c["image"])
                captions.append(cap)
        if img_tensors:
            img_batch = torch.stack(img_tensors).to(device)
            with torch.no_grad():
                cls_batch, _ = model.img_encoder(img_batch)
            proj_cls = model.visual_proj(cls_batch)                                # [B,D]
            for b, cap in enumerate(captions):
                cap_ids = model.dec_tokenizer(
                    cap, truncation=True, max_length=128, return_tensors="pt"
                ).input_ids.to(device)
                T = cap_ids.size(1)
                if T == 0:
                    continue
                inp_emb = proj_cls[b].unsqueeze(0).unsqueeze(1).expand(1, T, -1).contiguous()
                attn    = torch.ones(1, T, dtype=torch.long, device=device)
                out = model.decoder(inputs_embeds=inp_emb, attention_mask=attn,
                                    labels=cap_ids)
                total_loss = total_loss + out.loss
                count += 1

    # --- Task 3: mixed-context answer generation ---
    if answer.strip():
        N = len(chunks)
        n_expand   = max(1, int(round(cfg.phase_cpt_expand_frac * N)))
        expand_idx = torch.randperm(N)[:n_expand]
        mask       = torch.zeros(N, dtype=torch.bool, device=device)
        mask[expand_idx] = True

        cls_embs, full_embs, modality_flags = model._encode_chunks(chunks)
        q_emb   = model._q_embeddings(question)
        ctx_emb = model._build_context_embeddings(
            chunks, cls_embs, full_embs, modality_flags, mask
        )
        ans_ids  = model._answer_ids(answer)
        T_ans    = ans_ids.size(1)
        if T_ans > 0:
            ans_emb  = model.decoder.get_input_embeddings()(ans_ids)
            T_prefix = q_emb.size(1) + ctx_emb.size(1)
            inputs   = torch.cat([q_emb, ctx_emb, ans_emb], dim=1)
            attn     = torch.ones(1, inputs.size(1), dtype=torch.long, device=device)
            labels   = torch.full((1, inputs.size(1)), -100,
                                  dtype=torch.long, device=device)
            labels[0, T_prefix: T_prefix + T_ans] = ans_ids[0]
            out = model.decoder(inputs_embeds=inputs, attention_mask=attn, labels=labels)
            total_loss = total_loss + out.loss
            count += 1

    if count == 0:
        return None
    return total_loss / count


def _phase_cpt_val(model, val_dataset, cfg, max_samples: int = 500) -> float:
    """Task-3 answer-generation loss on val set (used for best-ckpt selection)."""
    model.eval()
    losses = []
    device = model.device

    with torch.no_grad():
        for idx in range(min(max_samples, len(val_dataset))):
            sample = val_dataset[idx]
            if not sample["chunks"] or not sample["answer"].strip():
                continue
            chunks = sample["chunks"]
            N      = len(chunks)
            n_expand   = max(1, int(round(cfg.phase_cpt_expand_frac * N)))
            expand_idx = torch.randperm(N)[:n_expand]
            mask       = torch.zeros(N, dtype=torch.bool, device=device)
            mask[expand_idx] = True

            cls_embs, full_embs, modality_flags = model._encode_chunks(chunks)
            q_emb   = model._q_embeddings(sample["question"])
            ctx_emb = model._build_context_embeddings(
                chunks, cls_embs, full_embs, modality_flags, mask
            )
            ans_ids  = model._answer_ids(sample["answer"])
            T_ans    = ans_ids.size(1)
            if T_ans == 0:
                continue
            ans_emb  = model.decoder.get_input_embeddings()(ans_ids)
            T_prefix = q_emb.size(1) + ctx_emb.size(1)
            inputs   = torch.cat([q_emb, ctx_emb, ans_emb], dim=1)
            attn     = torch.ones(1, inputs.size(1), dtype=torch.long, device=device)
            labels   = torch.full((1, inputs.size(1)), -100,
                                  dtype=torch.long, device=device)
            labels[0, T_prefix: T_prefix + T_ans] = ans_ids[0]
            out = model.decoder(inputs_embeds=inputs, attention_mask=attn, labels=labels)
            if torch.isfinite(out.loss):
                losses.append(out.loss.item())

    model.train()
    return float(np.mean(losses)) if losses else float("inf")


# --------------------------------------------------------------------------- #
# Phase B training — GRPO
# --------------------------------------------------------------------------- #

def train_phase_b(cfg: MMREFRAGConfig, args):
    """
    Phase B: GRPO end-to-end training of the expansion policy.

    For each question, G trajectories (expand masks) are sampled.  Each is
    evaluated with reward R = -CE_loss(answer | Q, context).  The advantage
    is (R - mean) / std (GRPO group-relative) and used to update the policy.

    Only the SelectPolicy is trained; projectors and decoder are frozen.
    """
    rank, world_size, distributed = setup_distributed()
    seed_everything(cfg.seed + rank)

    device = torch.device(f"cuda:{rank}") if distributed else auto_device()

    model = MultimodalREFRAG(cfg).to(device)

    # Load Phase CPT ckpt (preferred) → Phase A
    if args.phase_cpt_ckpt and Path(args.phase_cpt_ckpt).exists():
        load_checkpoint(model, args.phase_cpt_ckpt)
        if is_main_process(rank):
            print(f"[Phase B] loaded Phase CPT weights from {args.phase_cpt_ckpt}")
    elif args.phase_a_ckpt and Path(args.phase_a_ckpt).exists():
        load_checkpoint(model, args.phase_a_ckpt)
        if is_main_process(rank):
            print(f"[Phase B] loaded Phase A weights from {args.phase_a_ckpt}")

    freeze_for_phase(model, "b")

    # Wrap policy with DDP
    if distributed:
        model.policy = DDP(model.policy, device_ids=[rank])

    import open_clip
    _, _, preprocess = open_clip.create_model_and_transforms(
        cfg.clip_model_name, pretrained=cfg.clip_pretrained
    )
    dataset = WebQADataset(cfg, split="train", clip_preprocess=preprocess,
                           data_root=args.data_root, img_only=True,
                           max_samples=args.max_samples)

    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True) if distributed else None
    loader  = DataLoader(dataset, batch_size=1, shuffle=(sampler is None),
                         sampler=sampler,
                         collate_fn=webqa_collate_fn, num_workers=0)
    val_dataset = WebQADataset(cfg, split="val", clip_preprocess=preprocess,
                               data_root=args.data_root, img_only=True,
                               max_samples=args.max_samples)

    param_groups = get_trainable_params(model, "b")
    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    total_steps = len(loader) * cfg.phase_b_epochs
    sch = get_linear_schedule_with_warmup(
        opt,
        num_warmup_steps=int(cfg.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )

    G = cfg.grpo_group_size
    best_primary = -1.0
    output_dir = Path(args.output_dir)
    log_fh = None
    if is_main_process(rank):
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "phase_b_log.jsonl"
        log_fh   = open(log_path, "a")

    for epoch in range(cfg.phase_b_epochs):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)
        total_pol  = 0.0
        total_rew  = 0.0
        total_ce   = 0.0
        count = 0

        for step, batch in enumerate(loader):
            sample = batch[0]
            if not sample["chunks"] or not sample.get("answer", "").strip():
                continue

            opt.zero_grad()
            out = model.grpo_forward(sample, G=G)
            loss = out["policy_loss"]

            if not torch.isfinite(loss):
                if is_main_process(rank):
                    print(f"[Phase B] non-finite loss at step={step}, skipping.")
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.policy.parameters()), cfg.grad_clip
            )
            opt.step()
            sch.step()

            total_pol  += loss.item()
            total_rew  += out["mean_reward"]
            total_ce   += out["mean_ce"]
            count += 1

            if step % 50 == 0 and is_main_process(rank):
                n = max(count, 1)
                print(
                    f"[Phase B] epoch={epoch+1} step={step} "
                    f"pol_loss={total_pol/n:.4f} "
                    f"reward={total_rew/n:.4f} "
                    f"CE={total_ce/n:.4f}"
                )

        if is_main_process(rank):
            n = max(count, 1)
            print(f"[Phase B] epoch={epoch+1} avg_pol_loss={total_pol/n:.4f} "
                  f"avg_reward={total_rew/n:.4f} avg_CE={total_ce/n:.4f}")

            # Val evaluation (only on main process)
            print(f"[Phase B] running val evaluation ({len(val_dataset)} samples)...")
            val_metrics = evaluate_val(model, val_dataset)
            print(
                f"[Phase B] val  primary={val_metrics['primary']:.4f}  "
                f"F1={val_metrics['f1']:.4f}  EM={val_metrics['em']:.4f}  "
                f"expand={val_metrics['expand_ratio']:.2f}  n={val_metrics['n_samples']}"
            )
            for qcate, s in val_metrics["by_qcate"].items():
                print(
                    f"         [{qcate}({s['metric']})] primary={s['primary']:.4f}  "
                    f"F1={s['f1']:.4f}  EM={s['em']:.4f}  n={s['n']}"
                )

            ckpt_path = str(output_dir / f"phase_b_epoch{epoch+1}.pt")
            save_checkpoint(model, ckpt_path, extra={
                "epoch": epoch + 1,
                "val_primary": val_metrics["primary"],
                "val_f1":      val_metrics["f1"],
                "val_em":      val_metrics["em"],
            })
            if val_metrics["primary"] > best_primary:
                best_primary = val_metrics["primary"]
                save_checkpoint(model, str(output_dir / "phase_b_best.pt"),
                                extra={"val_primary": best_primary})
                print(f"[Phase B] ** new best val primary={best_primary:.4f} → saved phase_b_best.pt")

            log_fh.write(json.dumps({
                "epoch":       epoch + 1,
                "val_primary": val_metrics["primary"],
                "val_f1":      val_metrics["f1"],
                "val_em":      val_metrics["em"],
                "val_expand":  val_metrics["expand_ratio"],
                "by_qcate":    val_metrics["by_qcate"],
            }) + "\n")
            log_fh.flush()

        if distributed:
            dist.barrier()

    if is_main_process(rank):
        log_fh.close()
        print(f"[Phase B] Done. Best val primary={best_primary:.4f}")
    cleanup_distributed()

# --------------------------------------------------------------------------- #
# Generate — inference on val/test set
# --------------------------------------------------------------------------- #

def run_generate(cfg: MMREFRAGConfig, args):
    """Generate answers on a dataset split and save results to JSON."""
    seed_everything(cfg.seed)
    device = auto_device()

    model = MultimodalREFRAG(cfg).to(device)
    load_checkpoint(model, args.ckpt)

    import open_clip
    _, _, preprocess = open_clip.create_model_and_transforms(
        cfg.clip_model_name, pretrained=cfg.clip_pretrained
    )
    dataset = WebQADataset(cfg, split=args.split, clip_preprocess=preprocess,
                           data_root=args.data_root, img_only=True,
                           max_samples=args.max_samples)

    model.eval()
    results = []
    primaries, f1_scores, em_scores = [], [], []

    with torch.no_grad():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            if not sample["chunks"]:
                continue
            result = model.generate(
                sample,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            pred = result["answer"]
            ref  = sample["answer"]
            scores = score_sample(pred, ref, sample.get("Qcate", ""))
            primaries.append(scores["primary"])
            f1_scores.append(scores["f1"])
            em_scores.append(scores["em"])

            results.append({
                "guid":     sample["guid"],
                "question": sample["question"],
                "answer":   ref,
                "pred":     pred,
                "f1":       scores["f1"],
                "em":       scores["em"],
                "primary":  scores["primary"],
                "Qcate":    sample.get("Qcate", ""),
                "meta":     result.get("meta", {}),
            })

            if idx % 50 == 0:
                print(f"[Generate] {idx}/{len(dataset)}  "
                      f"primary={np.mean(primaries):.4f}  "
                      f"F1={np.mean(f1_scores):.4f}  "
                      f"EM={np.mean(em_scores):.4f}")

    print(f"\n[Generate] Done. {len(results)} samples.")
    print(f"  primary={np.mean(primaries):.4f}  "
          f"F1={np.mean(f1_scores):.4f}  "
          f"EM={np.mean(em_scores):.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"generate_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Results saved → {out_path}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser():
    parser = argparse.ArgumentParser(description="Multimodal REFRAG training")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- shared args ----
    def add_common(p):
        p.add_argument("--data_root",   default="multimodal_refrag", help="Project root; data files expected at data/WebQA_train_val.json, data/imgs.tsv, data/imgs.lineidx")
        p.add_argument("--output_dir",  default="runs/mm_refrag")
        p.add_argument("--decoder",     default="Qwen/Qwen3-30B-A3B-Instruct-2507")
        p.add_argument("--seed",        type=int, default=1337)
        p.add_argument("--max_neg_imgs",type=int, default=4)
        p.add_argument("--max_neg_txts",type=int, default=4)

    # ---- phase_a ----
    p_a = sub.add_parser("phase_a", help="Phase A: visual projector alignment")
    add_common(p_a)
    p_a.add_argument("--max_samples",      type=int,   default=None,
                     help="Limit loaded samples for this phase.")
    p_a.add_argument("--epochs",           type=int,   default=3)
    p_a.add_argument("--batch_size",       type=int,   default=8)
    p_a.add_argument("--lr",               type=float, default=1e-4)

    # ---- phase_cpt ----
    p_cpt = sub.add_parser("phase_cpt", help="Phase CPT: multimodal continual pre-training")
    add_common(p_cpt)
    p_cpt.add_argument("--max_samples",     type=int,   default=None,
                       help="Limit loaded samples for this phase.")
    p_cpt.add_argument("--phase_a_ckpt",    default=None)
    p_cpt.add_argument("--epochs",          type=int,   default=3)
    p_cpt.add_argument("--batch_size",      type=int,   default=4)
    p_cpt.add_argument("--lr",              type=float, default=5e-5)
    p_cpt.add_argument("--expand_frac",     type=float, default=0.1,
                       help="Fraction of chunks randomly expanded in Task 3")
    p_cpt.add_argument("--lora_r",          type=int,   default=16)
    p_cpt.add_argument("--plot_loss",       action="store_true",
                       help="Save train/val loss curve plot to output_dir")

    # ---- phase_b ----
    p_b = sub.add_parser("phase_b", help="Phase B: GRPO end-to-end")
    add_common(p_b)
    p_b.add_argument("--max_samples",   type=int,   default=None,
                     help="Limit loaded samples for this phase.")
    p_b.add_argument("--phase_cpt_ckpt", default=None,
                     help="Phase CPT checkpoint (preferred)")
    p_b.add_argument("--phase_a_ckpt",   default=None,
                     help="Phase A checkpoint (fallback)")
    p_b.add_argument("--epochs",         type=int,   default=5)
    p_b.add_argument("--batch_size",     type=int,   default=4)
    p_b.add_argument("--policy_lr",      type=float, default=1e-4)
    p_b.add_argument("--max_expand_frac",type=float, default=0.5)
    p_b.add_argument("--grpo_G",         type=int,   default=4,
                     help="GRPO group size: trajectories sampled per question")
    p_b.add_argument("--lora_r",         type=int,   default=16)

    # ---- generate ----
    p_gen = sub.add_parser("generate", help="Generate answers on val/test set")
    add_common(p_gen)
    p_gen.add_argument("--max_samples",    type=int,   default=None,
                       help="Limit loaded samples for generation.")
    p_gen.add_argument("--ckpt",           required=True,
                       help="Checkpoint to load (phase_b_best.pt or phase_cpt_best.pt)")
    p_gen.add_argument("--split",          default="val", choices=["val", "test", "train"],
                       help="Dataset split to generate on")
    p_gen.add_argument("--max_new_tokens", type=int,   default=128)
    p_gen.add_argument("--temperature",    type=float, default=0.0)
    p_gen.add_argument("--top_p",          type=float, default=1.0)
    p_gen.add_argument("--lora_r",         type=int,   default=16)

    return parser


def main():
    parser = build_parser()
    args   = parser.parse_args()

    cfg = MMREFRAGConfig()
    cfg.decoder_name  = args.decoder
    cfg.seed          = args.seed
    cfg.max_neg_imgs  = args.max_neg_imgs
    cfg.max_neg_txts  = args.max_neg_txts
    cfg.output_dir    = args.output_dir
    if args.command == "phase_a":
        cfg.phase_a_epochs     = args.epochs
        cfg.phase_a_batch_size = args.batch_size
        cfg.phase_a_lr         = args.lr
        train_phase_a(cfg, args)

    elif args.command == "phase_cpt":
        cfg.phase_cpt_epochs      = args.epochs
        cfg.phase_cpt_batch_size  = args.batch_size
        cfg.phase_cpt_lr          = args.lr
        cfg.phase_cpt_expand_frac = args.expand_frac
        cfg.decoder_lora_r        = args.lora_r
        train_phase_cpt(cfg, args)

    elif args.command == "phase_b":
        cfg.phase_b_epochs         = args.epochs
        cfg.phase_b_batch_size     = args.batch_size
        cfg.phase_b_policy_lr      = args.policy_lr
        cfg.max_expand_fraction    = args.max_expand_frac
        cfg.grpo_group_size        = args.grpo_G
        cfg.decoder_lora_r         = args.lora_r
        train_phase_b(cfg, args)

    elif args.command == "generate":
        cfg.decoder_lora_r = args.lora_r
        run_generate(cfg, args)

if __name__ == "__main__":
    main()
