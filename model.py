#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MultimodalREFRAG — core model.

Architecture:
  Frozen encoders  : ImageChunkEncoder (CLIP ViT-H-14) + TextChunkEncoder (RoBERTa)
  Trained modules  : VisualProjector + TextProjector + MultimodalSelectPolicy + Decoder (LoRA)

Forward pass (Phase B):
  1. Encode all chunks → CLS (for policy) + full tokens (for expansion)
  2. Policy scores each chunk → sample expand/compress mask (REINFORCE)
  3. Build decoder input sequence:
       [Q_tokens | chunk_1_repr | chunk_2_repr | ...]
     where chunk_i_repr is:
       expanded  → projected full patch/token embeddings  [P, D_dec] or [T, D_dec]
       compressed→ projected CLS embedding               [1, D_dec]
  4. Decoder forward → gen_loss (CE on answer tokens)
  5. REINFORCE loss on policy

Also supports:
  - phase_a_forward: visual alignment (no policy, CLS → project → reconstruct caption)
  - generate: inference (greedy / top-p, no grad)
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
import numpy as np

from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from transformers.cache_utils import DynamicCache, Cache
except ImportError:
    DynamicCache = None
    Cache = None

try:
    from peft import get_peft_model, LoraConfig, TaskType
    _PEFT_AVAILABLE = True
except ImportError:
    _PEFT_AVAILABLE = False

from .config import MMREFRAGConfig
from .encoders import ImageChunkEncoder, TextChunkEncoder
from .projectors import VisualProjector, TextProjector
from .policy import MultimodalSelectPolicy, GRPOSampler


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _now_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _new_cache():
    if DynamicCache is not None:
        return DynamicCache()
    return None


def _ensure_cache(pkv):
    if DynamicCache is None or pkv is None:
        return pkv
    if isinstance(pkv, Cache):
        return pkv
    try:
        return DynamicCache.from_legacy_cache(pkv)
    except Exception:
        return pkv


# --------------------------------------------------------------------------- #
# MultimodalREFRAG
# --------------------------------------------------------------------------- #

class MultimodalREFRAG(nn.Module):
    """
    Full multimodal REFRAG model.

    Args:
        cfg: MMREFRAGConfig
    """

    def __init__(self, cfg: MMREFRAGConfig):
        super().__init__()
        self.cfg    = cfg
        self.device = _now_device()

        # --- Frozen encoders ---
        self.img_encoder  = ImageChunkEncoder(
            model_name=cfg.clip_model_name,
            pretrained=cfg.clip_pretrained,
            device=self.device,
        )
        self.txt_encoder  = TextChunkEncoder(
            model_name=cfg.text_encoder_name,
            device=self.device,
        )

        # --- Decoder (multimodal LLM) ---
        self.dec_tokenizer = AutoTokenizer.from_pretrained(
            cfg.decoder_name, use_fast=True
        )
        if self.dec_tokenizer.pad_token is None:
            self.dec_tokenizer.pad_token = self.dec_tokenizer.eos_token

        self.decoder = AutoModelForCausalLM.from_pretrained(
            cfg.decoder_name,
            torch_dtype=torch.float32,
        ).to(self.device)

        # Read actual decoder embed dim from model
        dec_embed_dim = self.decoder.get_input_embeddings().weight.shape[1]
        cfg.decoder_embed_dim = dec_embed_dim  # update config in-place

        # Wrap decoder with LoRA for Phase B
        if _PEFT_AVAILABLE:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=cfg.decoder_lora_r,
                lora_alpha=cfg.decoder_lora_alpha,
                lora_dropout=cfg.decoder_lora_dropout,
                bias="none",
            )
            self.decoder = get_peft_model(self.decoder, lora_cfg)
        else:
            print("[MultimodalREFRAG] peft not available; decoder fully trainable (slow).")

        # --- Trained projectors ---
        self.visual_proj = VisualProjector(
            in_dim=cfg.clip_hidden_dim,
            out_dim=dec_embed_dim,
            hidden_dim=cfg.projector_hidden_dim,
        ).to(self.device)

        self.text_proj = TextProjector(
            in_dim=cfg.text_encoder_dim,
            out_dim=dec_embed_dim,
            hidden_dim=cfg.projector_hidden_dim,
        ).to(self.device)

        # --- Trained policy ---
        self.policy = MultimodalSelectPolicy(
            clip_dim=cfg.clip_hidden_dim,
            text_dim=cfg.text_encoder_dim,
            common_dim=cfg.policy_hidden_dim,
            hidden_dim=cfg.policy_hidden_dim,
        ).to(self.device)

        # --- GRPO sampler (stateless — baseline is group mean) ---
        self.grpo = GRPOSampler()

        self.eos_id = self.dec_tokenizer.eos_token_id
        self.pad_id = self.dec_tokenizer.pad_token_id or self.eos_id

    # ----------------------------------------------------------------------- #
    # Internal helpers
    # ----------------------------------------------------------------------- #

    def _q_embeddings(self, question: str) -> torch.Tensor:
        """Tokenize question → decoder token embeddings [1, Q, D_dec]."""
        toks = self.dec_tokenizer(
            question,
            truncation=True,
            max_length=self.cfg.max_q_tokens,
            return_tensors="pt",
        ).to(self.device)
        emb = self.decoder.get_input_embeddings()(toks.input_ids)  # [1, Q, D]
        return emb

    def _answer_ids(self, answer: str) -> torch.Tensor:
        """Tokenize answer → token ids [1, A]."""
        toks = self.dec_tokenizer(
            answer,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        return toks.input_ids  # [1, A]

    def _encode_chunks(self, chunks: List[dict]):
        """
        Encode all chunks (image + text).  No grad (encoders frozen).

        Returns parallel lists (same order as input chunks):
            cls_embs      : list of [D_enc] tensors  (on device)
            full_embs     : list of [P, D_enc] tensors
            modality_flags: list of ints (1=image, 0=text)
        """
        cls_embs       = []
        full_embs      = []
        modality_flags = []

        # Batch images together for efficiency
        img_indices  = [i for i, c in enumerate(chunks) if c["type"] == "image"]
        txt_indices  = [i for i, c in enumerate(chunks) if c["type"] == "text"]

        # --- Image batch ---
        if img_indices:
            import torch
            img_tensors = []
            for i in img_indices:
                img = chunks[i]["image"]
                if not isinstance(img, torch.Tensor):
                    # Fallback: raw PIL → skip (should be preprocessed in dataset)
                    img_tensors.append(torch.zeros(3, 224, 224))
                else:
                    img_tensors.append(img)
            img_batch = torch.stack(img_tensors).to(self.device)   # [B_img, 3, 224, 224]
            with torch.no_grad():
                cls_batch, patch_batch = self.img_encoder(img_batch)
                # cls_batch   : [B_img, 1280]
                # patch_batch : [B_img, 256, 1280]

            for k, i in enumerate(img_indices):
                cls_embs.append((i, cls_batch[k]))          # [1280]
                full_embs.append((i, patch_batch[k]))       # [256, 1280]
                modality_flags.append((i, 1))

        # --- Text batch ---
        if txt_indices:
            texts = [chunks[i]["text"] for i in txt_indices]
            with torch.no_grad():
                cls_batch, all_batch, attn_mask = self.txt_encoder(
                    texts, max_len=self.cfg.max_text_chunk_tokens
                )
                # cls_batch : [B_txt, 768]
                # all_batch : [B_txt, T, 768]

            for k, i in enumerate(txt_indices):
                cls_embs.append((i, cls_batch[k]))          # [768]
                # Keep only non-padding tokens for expansion
                real_len = attn_mask[k].sum().item()
                full_embs.append((i, all_batch[k, :real_len, :]))  # [T_real, 768]
                modality_flags.append((i, 0))

        # Sort back to original order
        cls_embs       = [v for _, v in sorted(cls_embs)]
        full_embs      = [v for _, v in sorted(full_embs)]
        modality_flags = [v for _, v in sorted(modality_flags)]

        return cls_embs, full_embs, modality_flags

    def _build_context_embeddings(
        self,
        chunks: List[dict],
        cls_embs: list,
        full_embs: list,
        modality_flags: list,
        expand_mask: torch.Tensor,   # [N] bool
    ) -> torch.Tensor:
        """
        Build the context embedding sequence for the decoder:
            Image expand   → CLIP 256 patch tokens → VisualProjector → [256, D_dec]
            Image compress → CLIP CLS token → VisualProjector → [1, D_dec]
            Text expand    → original text decoder tokens (no encoder, no projector) → [T, D_dec]
            Text compress  → RoBERTa CLS → TextProjector → [1, D_dec]

        Returns:
            ctx_emb: [1, T_ctx, D_dec]
        """
        seqs = []
        for i, (cls_e, full_e, mod_flag) in enumerate(
            zip(cls_embs, full_embs, modality_flags)
        ):
            if expand_mask[i]:
                # Expanded chunk
                if mod_flag == 1:  # image: use projected patch tokens
                    proj = self.visual_proj(full_e.to(self.device))   # [256, D_dec]
                else:              # text: use original decoder tokens (no encoder, no projector)
                    text = chunks[i]["text"]
                    text_ids = self.dec_tokenizer(
                        text, truncation=True, max_length=self.cfg.max_text_chunk_tokens,
                        return_tensors="pt"
                    ).input_ids.to(self.device)  # [1, T]
                    proj = self.decoder.get_input_embeddings()(text_ids).squeeze(0)  # [T, D_dec]
            else:
                # Compressed chunk: use projected CLS
                if mod_flag == 1:
                    proj = self.visual_proj(cls_e.to(self.device)).unsqueeze(0)
                else:
                    proj = self.text_proj(cls_e.to(self.device)).unsqueeze(0)
            seqs.append(proj)

        if not seqs:
            # Empty context (all chunks skipped) — return a zero token
            D = self.cfg.decoder_embed_dim
            return torch.zeros(1, 1, D, device=self.device)

        ctx_emb = torch.cat(seqs, dim=0).unsqueeze(0)  # [1, T_ctx, D_dec]
        return ctx_emb

    def _phase_a_recon_loss(
        self,
        projected_cls: torch.Tensor,
        texts: List[str],
        max_length: int,
    ) -> Tuple[torch.Tensor, int]:
        """
        Batch Phase A reconstruction for a set of projected CLS vectors.

        Returns:
            mean_loss: mean token-normalized loss across valid samples
            count: number of valid samples contributing to the loss
        """
        if projected_cls.numel() == 0 or not texts:
            return torch.tensor(0.0, device=self.device), 0

        enc = self.dec_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc.input_ids.to(self.device)
        attention_mask = enc.attention_mask.to(self.device)

        valid = attention_mask.sum(dim=1) > 1
        if not valid.any():
            return torch.tensor(0.0, device=self.device), 0

        projected_cls = projected_cls[valid]
        input_ids = input_ids[valid]
        attention_mask = attention_mask[valid]

        seq_len = input_ids.size(1)
        embed_dtype = self.decoder.get_input_embeddings().weight.dtype
        inputs_embeds = projected_cls.unsqueeze(1).expand(-1, seq_len, -1).contiguous()
        inputs_embeds = inputs_embeds.to(dtype=embed_dtype)

        logits = self.decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        ).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous()

        token_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view_as(shift_labels)
        token_loss = token_loss * shift_mask.to(token_loss.dtype)

        token_counts = shift_mask.sum(dim=1).clamp_min(1)
        sample_loss = token_loss.sum(dim=1) / token_counts

        return sample_loss.mean(), int(valid.sum().item())

    # ----------------------------------------------------------------------- #
    # Phase A forward — Reconstruction curriculum (compress mode alignment)
    # ----------------------------------------------------------------------- #

    def phase_a_forward(self, chunks: List[dict]) -> torch.Tensor:
        """
        Phase A: train projectors (VisualProjector + TextProjector) to map encoder CLS
        tokens to decoder space via reconstruction curriculum (compress mode alignment).

        Following refrag.py's cpt_recon:
          - Image: CLIP CLS [1280] → VisualProjector → [D_dec] → repeat T times → reconstruct caption
          - Text:  RoBERTa CLS [768] → TextProjector → [D_dec] → repeat T times → reconstruct text

        The decoder must reconstruct the original content from T identical projected CLS vectors,
        forcing the CLS to capture sufficient semantic information and the projector to map correctly.

        Args:
            chunks: list of chunk dicts (mixed image + text)

        Returns:
            loss: scalar tensor
        """
        if not chunks:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        total_loss = torch.tensor(0.0, device=self.device)
        count = 0

        # Separate image and text chunks
        img_chunks = [c for c in chunks if c["type"] == "image"]
        txt_chunks = [c for c in chunks if c["type"] == "text"]

        # --- Image reconstruction (compress mode) ---
        if img_chunks:
            img_tensors = []
            captions = []
            for c in img_chunks:
                img = c["image"]
                caption = c.get("text", "").strip()
                if isinstance(img, torch.Tensor) and caption:
                    img_tensors.append(img)
                    captions.append(caption)

            if img_tensors:
                img_batch = torch.stack(img_tensors).to(self.device)  # [B, 3, 224, 224]
                with torch.no_grad():
                    cls_batch, _ = self.img_encoder(img_batch)  # [B, 1280]

                # Project CLS to decoder space
                proj_cls = self.visual_proj(cls_batch)  # [B, D_dec]
                img_loss, img_count = self._phase_a_recon_loss(
                    proj_cls, captions, max_length=128
                )
                if img_count:
                    total_loss = total_loss + img_loss * img_count
                    count += img_count

        # --- Text reconstruction (compress mode) ---
        if txt_chunks:
            texts = [c["text"] for c in txt_chunks if c.get("text", "").strip()]
            if texts:
                with torch.no_grad():
                    cls_batch, _, _ = self.txt_encoder(texts, max_len=self.cfg.max_text_chunk_tokens)
                    # cls_batch: [B, 768]

                # Project CLS to decoder space
                proj_cls = self.text_proj(cls_batch)  # [B, D_dec]
                txt_loss, txt_count = self._phase_a_recon_loss(
                    proj_cls, texts, max_length=self.cfg.max_text_chunk_tokens
                )
                if txt_count:
                    total_loss = total_loss + txt_loss * txt_count
                    count += txt_count

        return total_loss / max(count, 1)

    # ----------------------------------------------------------------------- #
    # Phase B forward — GRPO end-to-end
    # ----------------------------------------------------------------------- #

    def grpo_forward(self, sample: dict, G: int = 4) -> Dict:
        """
        GRPO forward for one sample: sample G expand masks, evaluate each,
        compute group-relative advantage, return policy loss.

        Reward per trajectory (following REFRAG paper):
            R = -CE_loss(answer | Q, context)
        where CE_loss is the teacher-forced cross-entropy of the decoder on
        the ground-truth answer given the question + context built from the
        sampled expand mask.  Higher reward = lower CE loss = better context.

        Expansion cost is controlled via max_expand_fraction hard constraint,
        not a soft penalty term.

        Args:
            sample : dict from WebQADataset.__getitem__
            G      : number of trajectories to sample

        Returns dict with:
            policy_loss : scalar tensor (differentiable through policy)
            mean_reward : float (mean -CE_loss across G trajectories)
            mean_ce     : float (mean CE loss, for logging)
            n_total     : int
        """
        question = sample["question"]
        answer   = sample["answer"]
        chunks   = sample["chunks"]
        cfg      = self.cfg

        zero = torch.tensor(0.0, device=self.device, requires_grad=True)
        if not chunks or not answer.strip():
            return {"policy_loss": zero, "mean_reward": 0.0,
                    "mean_ce": 0.0, "n_total": 0}

        cls_embs, full_embs, modality_flags = self._encode_chunks(chunks)
        N      = len(chunks)
        device = self.device
        pos01  = torch.linspace(0, 1, steps=N, device=device)

        # Policy logits — computed once, shared across all G trajectories
        logits = self._policy_forward(cls_embs, modality_flags, pos01, device)  # [N]

        # Sample G masks
        masks, log_probs = self.grpo.sample_group(
            logits, G=G, max_expand_fraction=cfg.max_expand_fraction
        )

        # Pre-compute answer token ids (shared across trajectories)
        ans_ids = self._answer_ids(answer)   # [1, T_ans]
        T_ans   = ans_ids.size(1)
        if T_ans == 0:
            return {"policy_loss": zero, "mean_reward": 0.0,
                    "mean_ce": 0.0, "n_total": N}

        rewards = []
        ce_list = []

        for mask in masks:
            # Build context, teacher-force answer, compute CE loss (no grad)
            with torch.no_grad():
                q_emb   = self._q_embeddings(question)
                ctx_emb = self._build_context_embeddings(
                    chunks, cls_embs, full_embs, modality_flags, mask
                )
                ans_emb  = self.decoder.get_input_embeddings()(ans_ids)
                T_prefix = q_emb.size(1) + ctx_emb.size(1)
                inputs   = torch.cat([q_emb, ctx_emb, ans_emb], dim=1)
                attn     = torch.ones(1, inputs.size(1), dtype=torch.long,
                                      device=device)
                labels   = torch.full((1, inputs.size(1)), -100,
                                      dtype=torch.long, device=device)
                labels[0, T_prefix: T_prefix + T_ans] = ans_ids[0]

                out = self.decoder(inputs_embeds=inputs,
                                   attention_mask=attn,
                                   labels=labels,
                                   use_cache=False)
                ce_loss = out.loss.item()

            reward = -ce_loss
            rewards.append(reward)
            ce_list.append(ce_loss)

        policy_loss = GRPOSampler.grpo_loss(log_probs, rewards)

        return {
            "policy_loss": policy_loss,
            "mean_reward": float(np.mean(rewards)),
            "mean_ce":     float(np.mean(ce_list)),
            "n_total":     N,
        }

    # kept for backward compatibility (e.g. generate mode)
    def phase_b_forward(self, sample: dict) -> Dict:
        """Alias to grpo_forward with G=1 (single trajectory, no group advantage)."""
        return self.grpo_forward(sample, G=1)

    def _policy_forward(
        self,
        cls_embs: list,
        modality_flags: list,
        pos01: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Build the correctly-dimensioned input to policy.forward().
        Images → visual_proj inside policy; text → text_proj inside policy.
        We pass a single [N, max_dim] padded tensor and let policy split by mask.
        """
        N = len(cls_embs)
        if N == 0:
            return torch.zeros(0, device=device)

        clip_dim = self.cfg.clip_hidden_dim
        txt_dim  = self.cfg.text_encoder_dim
        max_dim  = max(clip_dim, txt_dim)

        dtype = cls_embs[0].dtype if cls_embs else torch.float32
        cls_padded = torch.zeros(N, max_dim, device=device, dtype=dtype)
        for i, (c, flag) in enumerate(zip(cls_embs, modality_flags)):
            d = c.shape[0]
            cls_padded[i, :d] = c.to(device)

        # For policy we need the correct dims passed:
        # images: policy.visual_proj(clip_emb)  → expects clip_dim=1280
        # texts:  policy.text_proj(text_emb)    → expects txt_dim=768
        # The policy.forward receives cls_padded[:,0:clip_dim] for images
        # and cls_padded[:,0:txt_dim] for texts — which is correct since
        # text vectors were stored in the first 768 dims.

        flags_tensor = torch.tensor(modality_flags, dtype=torch.float32, device=device)

        # Policy expects: image chunks from first clip_dim dims, text from first txt_dim dims
        # Build correctly-sliced inputs
        cls_for_policy = torch.zeros(N, clip_dim, device=device, dtype=dtype)
        for i, (c, flag) in enumerate(zip(cls_embs, modality_flags)):
            if flag == 1:  # image
                cls_for_policy[i] = c.to(device)           # full 1280
            else:          # text — pad 768 → 1280
                cls_for_policy[i, :txt_dim] = c.to(device)

        # Now need to route image→visual_proj and text→text_proj inside policy
        # Policy.forward handles this via img_mask/txt_mask on its own projections
        # But both projections have different in_dim.
        # We pass separate tensors for clarity:
        img_mask_bool = flags_tensor.bool()
        txt_mask_bool = ~img_mask_bool

        common_dim = self.policy.visual_proj.out_features
        common = torch.zeros(N, common_dim, device=device, dtype=dtype)
        if img_mask_bool.any():
            img_cls = torch.stack([cls_embs[i].to(device)
                                   for i in range(N) if modality_flags[i] == 1])
            common[img_mask_bool] = self.policy.visual_proj(img_cls)
        if txt_mask_bool.any():
            txt_cls = torch.stack([cls_embs[i].to(device)
                                   for i in range(N) if modality_flags[i] == 0])
            common[txt_mask_bool] = self.policy.text_proj(txt_cls)

        flags_t = flags_tensor.unsqueeze(-1)
        pos_t   = pos01.unsqueeze(-1)
        x = torch.cat([common, flags_t, pos_t], dim=-1)
        logits = self.policy.mlp(x).squeeze(-1)
        return logits

    # ----------------------------------------------------------------------- #
    # Inference — generate answer
    # ----------------------------------------------------------------------- #

    @torch.no_grad()
    def generate(
        self,
        sample: dict,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> Dict:
        """
        Inference: policy selects chunks (greedy, no sampling), then generate.

        Returns dict with: answer, meta (expand_mask, n_expanded, n_total)
        """
        self.decoder.eval()
        question = sample["question"]
        chunks   = sample["chunks"]
        device   = self.device

        # No retrieved chunks: fall back to text-only QA prompting.
        if not chunks:
            N = 0
            mask = torch.zeros(0, dtype=torch.bool, device=device)
            prompt = f"Question: {question}\nAnswer:"
            inputs = self._q_embeddings(prompt)
        else:
            cls_embs, full_embs, modality_flags = self._encode_chunks(chunks)
            N = len(chunks)
            pos01  = torch.linspace(0, 1, steps=N, device=device)

            # Greedy policy: take top-p fraction by logit (no sampling)
            logits = self._policy_forward(cls_embs, modality_flags, pos01, device)
            max_expand = max(1, int(round(self.cfg.max_expand_fraction * N)))
            topk_idx   = torch.topk(logits, k=min(max_expand, N)).indices
            mask = torch.zeros(N, dtype=torch.bool, device=device)
            mask[topk_idx] = True

            q_emb   = self._q_embeddings(question)
            ctx_emb = self._build_context_embeddings(
                chunks, cls_embs, full_embs, modality_flags, mask
            )
            inputs  = torch.cat([q_emb, ctx_emb], dim=1)   # [1, T_prefix, D_dec]

        # Prefill
        cache = _new_cache()
        t0  = time.time()
        out = self.decoder(inputs_embeds=inputs, use_cache=True, past_key_values=cache)
        pkv = _ensure_cache(out.past_key_values)
        ttft = time.time() - t0

        # Decode — seed with BOS (or EOS when BOS is absent) so the model
        # starts generating rather than immediately ending the sequence.
        bos_id = getattr(self.dec_tokenizer, "bos_token_id", None) or self.eos_id
        generated = []
        last = torch.tensor([[bos_id]], device=device)
        for _ in range(max_new_tokens):
            step_emb = self.decoder.get_input_embeddings()(last)
            out2 = self.decoder(inputs_embeds=step_emb, use_cache=True, past_key_values=pkv)
            logits_step = out2.logits[:, -1, :]
            pkv = _ensure_cache(out2.past_key_values)

            if temperature > 0.0:
                probs = F.softmax(logits_step / max(temperature, 1e-6), dim=-1)
                if top_p < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cum = torch.cumsum(sorted_p, dim=-1)
                    cut = cum > top_p
                    cut[..., 1:] = cut[..., :-1].clone()
                    cut[..., 0]  = False
                    sorted_p[cut] = 0.0
                    sorted_p /= sorted_p.sum(dim=-1, keepdim=True)
                    nid = torch.multinomial(sorted_p, 1)
                    nid = sorted_idx.gather(-1, nid)
                else:
                    nid = torch.multinomial(probs, 1)
            else:
                nid = torch.argmax(logits_step, dim=-1, keepdim=True)

            if nid.item() == self.eos_id:
                if generated:
                    break
                topk = torch.topk(logits_step, k=2, dim=-1).indices
                nid = topk[:, 1:2]
            generated.append(nid.item())
            last = nid

        text = self.dec_tokenizer.decode(generated, skip_special_tokens=True)
        return {
            "answer":    text.strip(),
            "TTFT_sec":  ttft,
            "meta": {
                "expand_mask": mask.cpu().tolist(),
                "n_expanded":  int(mask.sum()),
                "n_total":     N,
            },
        }
