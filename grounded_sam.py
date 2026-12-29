"""RGB-only Grounding DINO + SAM, adapted from GeoVerify D81 v3 instance_backend.py."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Mapping

import numpy as np


def prompts_from_instruction(instruction: str) -> dict[str, str]:
    """Extract target and destination phrases from the frozen task command.

    This parser has no scene names or object-specific coordinates.  It accepts
    the LIBERO command family used by the current tasks and fails loudly when
    a new instruction does not match the contract.
    """
    text = " ".join(str(instruction).strip().lower().split()).rstrip(".")
    match = re.fullmatch(
        r"pick up the (?P<target>.+?) and place(?: it| the object)?(?: upright)? (?:in|on) the (?P<destination>.+)",
        text)
    if match is None:
        raise ValueError(f"cannot extract instance prompts from instruction: {instruction!r}")
    return {"target": match.group("target"), "destination": match.group("destination")}


def unpack_dino(source):
    """Port legacy HF parameter names to the split-QKV Transformers layout."""
    out = {}
    for key, value in source.items():
        if key in ("model.text_backbone.pooler.dense.bias", "model.text_backbone.pooler.dense.weight"):
            continue  # BERT is built with add_pooling_layer=False.
        key = (key.replace(".fusion_layer.gamma_v", ".fusion_layer.vision_param")
               .replace(".fusion_layer.gamma_l", ".fusion_layer.text_param")
               .replace("model.input_proj_text.", "model.text_projection."))
        if key.endswith((".in_proj_weight", ".in_proj_bias")):
            stem, suffix = key.rsplit(".in_proj_", 1)
            parts = value.chunk(3, dim=0)
            if len(parts) != 3 or len({tuple(x.shape) for x in parts}) != 1:
                raise ValueError(f"unexpected packed QKV dimensions in {key}")
            entries = [(f"{stem}.{proj}.{suffix}", t) for proj, t in
                       zip(("query", "key", "value"), parts)]
        else:
            entries = [(key, value)]
        for name, tensor in entries:
            if name in out:
                raise ValueError(f"duplicate key {name}")
            out[name] = tensor
    return out


@dataclass
class Instance:
    role: str
    prompt: str
    score: float
    box: tuple[float, float, float, float]  # original pixels, xyxy
    mask: np.ndarray | None = None  # original H x W, boolean
    sam_pred_iou: float | None = None
    sam_box_overlap: float | None = None
    mask_quality: float | None = None


def select_mask(item: Instance, masks, predicted_iou):
    """Keep D81's combined mask score. A failed mask leaves a visible box."""
    masks = np.asarray(masks, dtype=bool)
    scores = np.asarray(predicted_iou, dtype=np.float32).reshape(-1)
    if masks.ndim != 3 or len(masks) != len(scores) or not len(scores):
        raise ValueError("Unexpected number or shape of SAM masks")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite SAM quality")
    x0, y0, x1, y1 = item.box
    region = np.zeros(masks.shape[1:], dtype=bool)
    region[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = True
    overlap = np.array([np.logical_and(mask, region).sum() /
                        max(1, np.logical_or(mask, region).sum()) for mask in masks])
    quality = 0.65 * scores + 0.35 * overlap
    best = int(quality.argmax())
    if masks[best].any() and quality[best] > 0:
        item.mask = masks[best].copy()
        item.sam_pred_iou = float(scores[best])
        item.sam_box_overlap = float(overlap[best])
        item.mask_quality = float(quality[best])


class GroundedSAM:
    """Load local models once. Pass RGB uint8 images and role -> English phrase."""

    def __init__(self, models="models", *, device="auto", box_threshold=0.25,
                 text_threshold=0.20, max_per_prompt=3):
        if not (0 < box_threshold < 1 and 0 < text_threshold < 1):
            raise ValueError("Thresholds must be between 0 and 1")
        if max_per_prompt < 1:
            raise ValueError("max_per_prompt must be positive")
        root = Path(models)
        dino_dir, sam_dir = root / "grounding_dino", root / "sam"
        weights = dino_dir / "pytorch_model.bin"
        if not weights.is_file() or not any((sam_dir / name).is_file() for name in
                                             ("model.safetensors", "pytorch_model.bin")):
            raise FileNotFoundError(f"Missing model weights under {root}. "
                                    f'Run python prepare_models.py --models "{root}" first.')
        import torch
        from transformers import (AutoProcessor, GroundingDinoConfig,
                                  GroundingDinoForObjectDetection, SamModel, SamProcessor)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check PyTorch or pass --device cpu.")
        self.device = device
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.max_per_prompt = max_per_prompt
        self.dino_processor = AutoProcessor.from_pretrained(
            dino_dir, local_files_only=True, use_fast=False)
        config = GroundingDinoConfig.from_pretrained(dino_dir, local_files_only=True)
        dino = GroundingDinoForObjectDetection(config)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        dino.load_state_dict(unpack_dino(state), strict=True)
        del state
        self.dino = dino.to(device).eval()
        self.sam_processor = SamProcessor.from_pretrained(sam_dir, local_files_only=True)
        self.sam = SamModel.from_pretrained(sam_dir, local_files_only=True).to(device).eval()

    def _detect(self, rgb, role, phrase):
        # Separate queries retain D81's role assignment even for multi-word labels.
        inputs = self.dino_processor(images=rgb, text=phrase + ".", return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.dino(**inputs)
        result = self.dino_processor.post_process_grounded_object_detection(
            outputs, inputs["input_ids"], threshold=self.box_threshold,
            text_threshold=self.text_threshold, target_sizes=[rgb.shape[:2]])[0]
        height, width = rgb.shape[:2]
        found = []
        for box, score in zip(result["boxes"].cpu().numpy(), result["scores"].cpu().numpy()):
            if not np.isfinite(box).all() or not np.isfinite(score):
                raise ValueError("Non-finite detector output")
            x0, y0, x1, y1 = np.clip(box, 0, [width, height, width, height])
            if x0 < x1 and y0 < y1:
                found.append(Instance(role, phrase, float(score), tuple(map(float, (x0, y0, x1, y1)))))
        return sorted(found, key=lambda item: item.score, reverse=True)[:self.max_per_prompt]

    def _refine(self, rgb, items):
        boxes = [[list(i.box) for i in items]]
        inputs = self.sam_processor(images=rgb, input_boxes=boxes, return_tensors="pt")
        outputs = self.sam(pixel_values=inputs["pixel_values"].to(self.device),
                           input_boxes=inputs["input_boxes"].to(self.device))
        masks = self.sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"], inputs["reshaped_input_sizes"])[0]
        if len(masks) != len(items) or tuple(masks.shape[-2:]) != rgb.shape[:2]:
            raise ValueError("SAM masks do not match the input boxes and image dimensions")
        for item, candidates, scores in zip(items, masks.numpy(), outputs.iou_scores[0].cpu().numpy(),
                                            strict=True):
            select_mask(item, candidates, scores)

    def predict(self, rgb: np.ndarray, prompts: Mapping[str, str]) -> list[Instance]:
        import torch

        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
            raise ValueError("Expected nonempty H x W x 3 RGB uint8 image")
        if not prompts:
            raise ValueError("Provide at least one prompt")
        rgb = np.ascontiguousarray(rgb)
        found = []
        with torch.inference_mode():
            for role, value in prompts.items():
                phrase = " ".join(value.lower().split()).rstrip(".").strip()
                if not phrase:
                    raise ValueError(f"Empty prompt for {role}")
                found.extend(self._detect(rgb, role, phrase))
            if found:
                self._refine(rgb, found)
        return found
