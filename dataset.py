#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WebQADataset — loads WebQA_train_val.json and resolves images from imgs.tsv.

Each sample contains:
  - question (str)
  - answer   (str)
  - chunks   (list of dicts, mixed image + text, shuffled)
      each chunk: {
          "type":     "image" | "text",
          "is_pos":   bool,          # raw WebQA metadata, unused by current training/validation
          "image":    PIL.Image,     # only if type=="image"
          "text":     str,           # caption/title for images; fact for text
          "image_id": int,           # only if type=="image"
      }

The pos/neg label is retained as dataset metadata only.
The current training and validation pipeline does not use it.
"""
import json
import base64
import random
import io
from pathlib import Path
from typing import List, Dict, Optional

from PIL import Image
from torch.utils.data import Dataset

from .config import MMREFRAGConfig


# --------------------------------------------------------------------------- #
# Low-level TSV image reader
# --------------------------------------------------------------------------- #

class ImgsTSVReader:
    """
    Reads images from WebQA's imgs.tsv / imgs.lineidx format.

    imgs.lineidx: one integer byte-offset per line (line i → byte offset of row i in tsv)
    imgs.tsv:     tab-separated, columns: image_id \\t base64_encoded_image_data
    """

    def __init__(self, tsv_path: str, lineidx_path: str):
        self.tsv_path = tsv_path
        # Load all byte offsets into memory (small file, ~few MB)
        with open(lineidx_path, "r") as f:
            self.offsets = [int(x.strip()) for x in f if x.strip()]
        # Build image_id → row_index mapping by scanning id column only
        self._id2row: Dict[int, int] = {}
        self._tsv_file = open(tsv_path, "r", encoding="utf-8")
        self._build_index()

    def _build_index(self):
        for row_idx, offset in enumerate(self.offsets):
            self._tsv_file.seek(offset)
            line = self._tsv_file.readline()
            img_id_str = line.split("\t", 1)[0].strip()
            try:
                self._id2row[int(img_id_str)] = row_idx
            except ValueError:
                pass  # skip malformed rows

    def read(self, image_id: int) -> Optional[Image.Image]:
        """Return PIL Image for the given image_id, or None if not found."""
        row_idx = self._id2row.get(image_id)
        if row_idx is None:
            return None
        self._tsv_file.seek(self.offsets[row_idx])
        line = self._tsv_file.readline()
        parts = line.split("\t", 1)
        if len(parts) < 2:
            return None
        b64_data = parts[1].strip()
        try:
            img_bytes = base64.b64decode(b64_data)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            return img
        except Exception:
            return None

    def __del__(self):
        try:
            self._tsv_file.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# WebQADataset
# --------------------------------------------------------------------------- #

class WebQADataset(Dataset):
    """
    Loads WebQA JSON and serves mixed image+text chunk samples.

    Args:
        cfg:        MMREFRAGConfig
        split:      "train" | "val" | "test" | "all"
        clip_preprocess:  torchvision transform from open_clip (applied to PIL images)
    """

    def __init__(
        self,
        cfg: MMREFRAGConfig,
        split: str = "train",
        clip_preprocess=None,
        data_root: str = ".",
        img_only: bool = False,
        max_samples: int = None,
    ):
        self.cfg = cfg
        self.split = split
        self.clip_preprocess = clip_preprocess
        self.img_only = img_only
        data_root = Path(data_root)

        # Load image reader
        tsv_path = data_root / cfg.imgs_tsv
        lineidx_path = data_root / cfg.imgs_lineidx
        if tsv_path.exists() and lineidx_path.exists():
            self.img_reader = ImgsTSVReader(str(tsv_path), str(lineidx_path))
        else:
            print(f"[WebQADataset] WARNING: imgs.tsv not found at {tsv_path}, images will be None.")
            self.img_reader = None

        # Load JSON
        json_path = data_root / cfg.webqa_json
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        # Filter by split, and optionally by presence of image facts
        self.samples = []
        for guid, item in raw.items():
            item_split = item.get("split", "train")
            if split != "all" and item_split != split:
                continue
            if img_only and not item.get("img_posFacts"):
                continue
            parsed = self._parse_item(item)
            if parsed is not None:
                self.samples.append(parsed)

        if max_samples is not None and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

        suffix = " (img_only)" if img_only else ""
        print(f"[WebQADataset] split={split}{suffix}, loaded {len(self.samples)} samples.")

    def _parse_item(self, item: dict) -> Optional[dict]:
        question = item.get("Q", "").strip().strip('"')
        answers = item.get("A", [])
        if not question or not answers:
            return None
        # Use the first answer string
        answer = answers[0].strip().strip('"') if answers else ""

        img_pos  = item.get("img_posFacts", [])
        img_neg  = item.get("img_negFacts", [])
        txt_pos  = item.get("txt_posFacts", [])
        txt_neg  = item.get("txt_negFacts", [])

        return {
            "guid":     item.get("Guid", ""),
            "question": question,
            "answer":   answer,
            "Qcate":    item.get("Qcate", ""),
            "img_pos":  img_pos,
            "img_neg":  img_neg,
            "txt_pos":  txt_pos,
            "txt_neg":  txt_neg,
        }

    def _load_image_chunk(self, fact: dict, is_pos: bool) -> Optional[dict]:
        image_id = fact.get("image_id")
        caption  = fact.get("caption", fact.get("title", ""))
        pil_img  = None
        if self.img_reader and image_id is not None:
            pil_img = self.img_reader.read(image_id)
        if pil_img is None:
            return None  # skip missing images
        # Apply CLIP preprocessing if available
        if self.clip_preprocess is not None:
            image_tensor = self.clip_preprocess(pil_img)
        else:
            image_tensor = pil_img  # raw PIL, collate will handle
        return {
            "type":     "image",
            "is_pos":   is_pos,
            "image":    image_tensor,
            "text":     caption,
            "image_id": image_id,
        }

    def _load_text_chunk(self, fact: dict, is_pos: bool) -> dict:
        fact_text = fact.get("fact", fact.get("caption", fact.get("title", "")))
        title = fact.get("title", "")
        text = f"{title}: {fact_text}".strip(": ") if title else fact_text
        return {
            "type":   "text",
            "is_pos": is_pos,
            "text":   text,
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]

        chunks: List[dict] = []

        # --- positive image chunks (all of them, usually 1-2) ---
        for fact in s["img_pos"]:
            c = self._load_image_chunk(fact, is_pos=True)
            if c is not None:
                chunks.append(c)

        # --- negative image chunks (sample up to max_neg_imgs) ---
        neg_imgs = s["img_neg"]
        if len(neg_imgs) > self.cfg.max_neg_imgs:
            neg_imgs = random.sample(neg_imgs, self.cfg.max_neg_imgs)
        for fact in neg_imgs:
            c = self._load_image_chunk(fact, is_pos=False)
            if c is not None:
                chunks.append(c)

        # --- positive text chunks ---
        for fact in s["txt_pos"]:
            chunks.append(self._load_text_chunk(fact, is_pos=True))

        # --- negative text chunks (sample up to max_neg_txts) ---
        neg_txts = s["txt_neg"]
        if len(neg_txts) > self.cfg.max_neg_txts:
            neg_txts = random.sample(neg_txts, self.cfg.max_neg_txts)
        for fact in neg_txts:
            chunks.append(self._load_text_chunk(fact, is_pos=False))

        # Shuffle: policy must NOT rely on positional order
        random.shuffle(chunks)

        return {
            "guid":     s["guid"],
            "question": s["question"],
            "answer":   s["answer"],
            "Qcate":    s["Qcate"],
            "chunks":   chunks,   # list of chunk dicts, shuffled
        }


# --------------------------------------------------------------------------- #
# Collate helper (used with DataLoader)
# --------------------------------------------------------------------------- #

def webqa_collate_fn(batch: List[dict]) -> List[dict]:
    """
    Returns the batch as-is (list of dicts).
    We do NOT stack tensors here because chunk counts differ per sample.
    The model's forward() handles variable-length chunk lists directly.
    """
    return batch
