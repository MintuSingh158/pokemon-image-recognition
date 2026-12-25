"""Singleton DINOv2-small visual encoder with RGBA compositing and 3-view multi-crop augmentation."""

from __future__ import annotations

import os
import threading
from typing import List, Optional, Tuple

# Guard against macOS duplicate libomp.dylib conflicts between PyTorch and faiss-cpu.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from PIL import Image, ImageOps
import torch
import faiss
from transformers import AutoImageProcessor, AutoModel

if hasattr(faiss, "omp_set_num_threads"):
    faiss.omp_set_num_threads(1)
if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(1)

MODEL_NAME = "facebook/dinov2-small"
EMBEDDING_DIM = 384
NEUTRAL_BG_RGB: Tuple[int, int, int] = (245, 245, 245)  # #F5F5F5
VIEW_LABELS: List[str] = ["full_crop", "mirror_flip", "upper_focus"]


def detect_hardware_profile() -> Tuple[str, str]:
    """Detect best available PyTorch device and display label without loading model weights."""
    if torch.cuda.is_available():
        return "cuda", "CUDA (FP16)"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", "Apple MPS (FP16)"
    return "cpu", "CPU (inference_mode)"


def composite_onto_neutral_bg(pil_image: Image.Image) -> Tuple[Image.Image, Optional[np.ndarray]]:
    """Apply EXIF rotation and composite transparent images onto a neutral #F5F5F5 RGB canvas.

    Returns:
        (rgb_image, alpha_mask_or_None)
    """
    img = ImageOps.exif_transpose(pil_image)
    alpha_mask: Optional[np.ndarray] = None

    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        alpha_arr = np.asarray(rgba, dtype=np.uint8)[:, :, 3]
        if int((alpha_arr < 250).sum()) > 0:
            alpha_mask = alpha_arr > 16
        background = Image.new("RGBA", rgba.size, (*NEUTRAL_BG_RGB, 255))
        composited = Image.alpha_composite(background, rgba)
        return composited.convert("RGB"), alpha_mask

    return img.convert("RGB"), None


def _compute_tight_bbox(
    rgb_image: Image.Image,
    alpha_mask: Optional[np.ndarray],
    padding_ratio: float = 0.05,
) -> Tuple[int, int, int, int]:
    """Find a tight bounding box around the subject with configurable padding."""
    width, height = rgb_image.size
    if width <= 4 or height <= 4:
        return (0, 0, width, height)

    mask: Optional[np.ndarray] = None

    if alpha_mask is not None and alpha_mask.any():
        mask = alpha_mask
    else:
        arr = np.asarray(rgb_image, dtype=np.float32)
        # Sample corners to estimate solid/light background color
        k = max(2, min(8, width // 20, height // 20))
        corners = np.concatenate(
            [
                arr[:k, :k].reshape(-1, 3),
                arr[:k, -k:].reshape(-1, 3),
                arr[-k:, :k].reshape(-1, 3),
                arr[-k:, -k:].reshape(-1, 3),
            ],
            axis=0,
        )
        # Only attempt background trimming if corners are reasonably uniform
        corner_std = float(np.mean(np.std(corners, axis=0)))
        if corner_std < 18.0:
            bg_color = np.median(corners, axis=0)
            dist = np.linalg.norm(arr - bg_color, axis=2)
            candidate_mask = dist > 20.0
            fg_ratio = float(candidate_mask.mean())
            # Ignore degenerate masks (nearly empty or almost entire frame)
            if 0.02 <= fg_ratio <= 0.96:
                mask = candidate_mask

    if mask is None:
        return (0, 0, width, height)

    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return (0, 0, width, height)

    x_min, x_max = int(xs.min()), int(xs.max()) + 1
    y_min, y_max = int(ys.min()), int(ys.max()) + 1
    box_w = x_max - x_min
    box_h = y_max - y_min

    # If detected foreground is tiny noise, keep full frame
    if box_w < max(8, int(width * 0.05)) or box_h < max(8, int(height * 0.05)):
        return (0, 0, width, height)

    pad_x = int(round(box_w * padding_ratio))
    pad_y = int(round(box_h * padding_ratio))

    left = max(0, x_min - pad_x)
    top = max(0, y_min - pad_y)
    right = min(width, x_max + pad_x)
    bottom = min(height, y_max + pad_y)
    return (left, top, right, bottom)


def crop_subject(pil_image: Image.Image, padding_ratio: float = 0.05) -> Image.Image:
    """Composite onto #F5F5F5 and return a tight bounding-box crop with 5% padding."""
    rgb, alpha_mask = composite_onto_neutral_bg(pil_image)
    bbox = _compute_tight_bbox(rgb, alpha_mask, padding_ratio=padding_ratio)
    return rgb.crop(bbox)


def generate_multi_views(pil_image: Image.Image) -> Tuple[List[Image.Image], List[str]]:
    """Generate 3 smart views: full_crop, mirror_flip, and upper_focus (top 65%)."""
    full_crop = crop_subject(pil_image, padding_ratio=0.05)
    mirror_flip = ImageOps.mirror(full_crop)

    w, h = full_crop.size
    upper_height = max(1, int(round(h * 0.65)))
    upper_focus = full_crop.crop((0, 0, w, upper_height))

    return [full_crop, mirror_flip, upper_focus], list(VIEW_LABELS)


class DINOv2Encoder:
    """Thread-safe singleton wrapper around facebook/dinov2-small."""

    _instance: Optional["DINOv2Encoder"] = None
    _init_lock = threading.Lock()

    def __new__(cls, *args, **kwargs) -> "DINOv2Encoder":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        if getattr(self, "_initialized", False):
            return
        with self._init_lock:
            if getattr(self, "_initialized", False):
                return
            self.model_name = model_name
            self.device_str, self.device_label = detect_hardware_profile()
            self.device = torch.device(self.device_str)
            self.dtype = (
                torch.float16 if self.device_str in ("cuda", "mps") else torch.float32
            )
            self._infer_lock = threading.Lock()

            # facebook/dinov2-small is public; passing token=False avoids 401 errors
            # caused by an expired local Hugging Face OAuth token or HF_TOKEN env var.
            load_kwargs = {"token": False} if self.model_name == MODEL_NAME else {}
            try:
                self.processor = AutoImageProcessor.from_pretrained(self.model_name, **load_kwargs)
                self.model = AutoModel.from_pretrained(self.model_name, **load_kwargs)
            except Exception as exc:
                err_msg = str(exc)
                if "401" in err_msg or "expired" in err_msg.lower() or "unauthorized" in err_msg.lower():
                    self.processor = AutoImageProcessor.from_pretrained(self.model_name, token=False)
                    self.model = AutoModel.from_pretrained(self.model_name, token=False)
                else:
                    raise

            try:
                self.model = self.model.to(device=self.device, dtype=self.dtype)
            except Exception:
                # Safe fallback to float32 on devices/builds with incomplete FP16 ops
                self.dtype = torch.float32
                self.device_label = f"{self.device_str.upper()} (FP32 fallback)"
                self.model = self.model.to(device=self.device, dtype=self.dtype)

            self.model.eval()
            self._initialized = True

    def _encode_batch(self, images: List[Image.Image]) -> np.ndarray:
        """Run a single batched forward pass and return L2-normalized float32 [CLS] vectors."""
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        with self._infer_lock, torch.inference_mode():
            try:
                outputs = self.model(pixel_values=pixel_values)
            except RuntimeError:
                # If MPS/CUDA hits an FP16 kernel error, seamlessly promote to float32 once
                if self.dtype != torch.float32:
                    self.dtype = torch.float32
                    self.device_label = f"{self.device_str.upper()} (FP32)"
                    self.model = self.model.to(dtype=torch.float32)
                    outputs = self.model(pixel_values=pixel_values.to(dtype=torch.float32))
                else:
                    raise

            cls_tokens = outputs.last_hidden_state[:, 0, :]
            vectors = cls_tokens.detach().to(device="cpu", dtype=torch.float32).numpy()

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape[1] != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dim DINOv2 embeddings, got {vectors.shape[1]}"
            )
        faiss.normalize_L2(vectors)
        return vectors

    def encode_multi_view(self, pil_image: Image.Image) -> Tuple[np.ndarray, List[str]]:
        """Generate 3 views and return L2-normalized (3, 384) float32 array + view labels."""
        views, labels = generate_multi_views(pil_image)
        vectors = self._encode_batch(views)
        return vectors, labels

    def encode_query(self, pil_image: Image.Image) -> np.ndarray:
        """Encode a single cropped query image into an L2-normalized (1, 384) float32 array."""
        cropped = crop_subject(pil_image, padding_ratio=0.05)
        return self._encode_batch([cropped])


def get_encoder() -> DINOv2Encoder:
    """Return the singleton DINOv2Encoder instance."""
    return DINOv2Encoder()
