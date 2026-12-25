"""Hybrid SigLIP (vision-language semantic) + DINOv2 (fine-grained visual) recognition engine."""

from __future__ import annotations

import os

# Guard against macOS duplicate libomp.dylib conflicts between PyTorch and faiss-cpu.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import faiss
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

from database import DATA_DIR, PokedexDatabase
from vision_encoder import DINOv2Encoder, crop_subject, detect_hardware_profile

if hasattr(faiss, "omp_set_num_threads"):
    faiss.omp_set_num_threads(1)
if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(1)

SIGLIP_MODEL_NAME = "google/siglip-base-patch16-224"
SIGLIP_DIM = 768

SIGLIP_IMG_INDEX_PATH = DATA_DIR / "pokedex_siglip_img.index"
SIGLIP_IMG_IDS_PATH = DATA_DIR / "pokedex_siglip_img_ids.json"
SIGLIP_TXT_INDEX_PATH = DATA_DIR / "pokedex_siglip_txt.index"
SIGLIP_TXT_IDS_PATH = DATA_DIR / "pokedex_siglip_txt_ids.json"
SIGLIP_META_PATH = DATA_DIR / "pokedex_siglip_meta.json"


def _pretty_form_prompt_name(form_name: str) -> str:
    """Turn API slugs like 'raichu-alola' into natural English phrases like 'Alolan Raichu'."""
    parts = form_name.lower().split("-")
    regional_map = {
        "alola": "Alolan",
        "galar": "Galarian",
        "hisui": "Hisuian",
        "paldea": "Paldean",
        "gmax": "Gigantamax",
        "mega": "Mega",
    }
    if len(parts) >= 2 and parts[-1] in regional_map:
        return f"{regional_map[parts[-1]]} {' '.join(p.title() for p in parts[:-1])}"
    if len(parts) >= 3 and parts[-2] == "mega" and parts[-1] in ("x", "y"):
        return f"Mega {' '.join(p.title() for p in parts[:-2])} {parts[-1].upper()}"
    return form_name.replace("-", " ").title()


def build_form_prompts(form: Dict[str, Any]) -> List[str]:
    """Create a domain-diverse prompt ensemble for a Pokémon form."""
    pretty = _pretty_form_prompt_name(str(form["form_name"]))
    types = " and ".join(t for t in (form.get("type_1"), form.get("type_2")) if t)
    type_clause = f", a {types}-type Pokémon" if types else " Pokémon"
    return [
        f"a photo of {pretty}{type_clause}",
        f"a plush toy or figurine of {pretty} Pokémon",
        f"official artwork or trading card of {pretty} Pokémon",
        f"{pretty} Pokémon",
    ]


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    """Safely extract embedding tensor across transformers 4.x and 5.x return types."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0, :]
    raise TypeError(f"Unsupported feature output type: {type(out)}")


def _atomic_write_index(index: faiss.Index, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".index.tmp")
    faiss.write_index(index, str(tmp_path))
    os.replace(str(tmp_path), str(path))


def _atomic_write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(obj), encoding="utf-8")
    os.replace(str(tmp_path), str(path))


class SigLIPEncoder:
    """Thread-safe singleton loader for google/siglip-base-patch16-224."""

    _instance: Optional["SigLIPEncoder"] = None
    _init_lock = threading.Lock()

    def __new__(cls, *args, **kwargs) -> "SigLIPEncoder":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = SIGLIP_MODEL_NAME) -> None:
        if getattr(self, "_initialized", False):
            return
        with self._init_lock:
            if getattr(self, "_initialized", False):
                return
            self.model_name = model_name
            self.device_str, self.device_label = detect_hardware_profile()
            self.device = torch.device(self.device_str)
            self.dtype = torch.float16 if self.device_str in ("cuda", "mps") else torch.float32
            self._infer_lock = threading.Lock()

            self._load_kwargs = {"token": False} if self.model_name == SIGLIP_MODEL_NAME else {}
            try:
                # Load image processor directly so image search works without touching the tokenizer
                # (text prompt embeddings are already precomputed in pokedex_siglip_txt.index).
                self.image_processor = AutoImageProcessor.from_pretrained(self.model_name, **self._load_kwargs)
                self.model = AutoModel.from_pretrained(self.model_name, **self._load_kwargs)
            except Exception as exc:
                err_msg = str(exc).lower()
                if "401" in err_msg or "expired" in err_msg or "unauthorized" in err_msg:
                    self._load_kwargs = {"token": False}
                    self.image_processor = AutoImageProcessor.from_pretrained(self.model_name, token=False)
                    self.model = AutoModel.from_pretrained(self.model_name, token=False)
                else:
                    raise
            self._tokenizer = None

            try:
                self.model = self.model.to(device=self.device, dtype=self.dtype)
            except Exception:
                self.dtype = torch.float32
                self.device_label = f"{self.device_str.upper()} (FP32 fallback)"
                self.model = self.model.to(device=self.device, dtype=self.dtype)

            self.model.eval()

            # Read trained SigLIP sigmoid temperature & bias for calibrated probability scoring
            raw_scale = getattr(self.model, "logit_scale", None)
            raw_bias = getattr(self.model, "logit_bias", None)
            self.logit_scale = float(raw_scale.exp().detach().cpu().item()) if raw_scale is not None else 117.0
            self.logit_bias = float(raw_bias.detach().cpu().item()) if raw_bias is not None else -12.9
            self._initialized = True

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **self._load_kwargs)
        return self._tokenizer

    def encode_images_batch(self, pil_images: List[Image.Image]) -> np.ndarray:
        """Encode a batch of PIL images into L2-normalized float32 (N, 768) vectors."""
        cropped = [crop_subject(img, padding_ratio=0.05) for img in pil_images]
        inputs = self.image_processor(images=cropped, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        with self._infer_lock, torch.inference_mode():
            try:
                feats = _extract_feature_tensor(self.model.get_image_features(pixel_values=pixel_values))
            except RuntimeError:
                if self.dtype != torch.float32:
                    self.dtype = torch.float32
                    self.model = self.model.to(dtype=torch.float32)
                    feats = _extract_feature_tensor(
                        self.model.get_image_features(pixel_values=pixel_values.to(dtype=torch.float32))
                    )
                else:
                    raise
            vecs = feats.detach().to(device="cpu", dtype=torch.float32).numpy()

        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        faiss.normalize_L2(vecs)
        return vecs

    def encode_image(self, pil_image: Image.Image) -> np.ndarray:
        """Encode a single query image into an L2-normalized float32 (1, 768) vector."""
        return self.encode_images_batch([pil_image])

    def encode_texts_batch(self, texts: List[str]) -> np.ndarray:
        """Encode a batch of text prompts into L2-normalized float32 (N, 768) vectors."""
        tokenizer = self._get_tokenizer()
        inputs = tokenizer(
            text=texts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device=self.device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}

        with self._infer_lock, torch.inference_mode():
            try:
                feats = _extract_feature_tensor(self.model.get_text_features(**inputs))
            except RuntimeError:
                if self.dtype != torch.float32:
                    self.dtype = torch.float32
                    self.model = self.model.to(dtype=torch.float32)
                    feats = _extract_feature_tensor(self.model.get_text_features(**inputs))
                else:
                    raise
            vecs = feats.detach().to(device="cpu", dtype=torch.float32).numpy()

        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        faiss.normalize_L2(vecs)
        return vecs


def get_siglip_encoder() -> SigLIPEncoder:
    """Return the singleton SigLIPEncoder instance."""
    return SigLIPEncoder()


def siglip_indices_ready() -> bool:
    """Return True if both SigLIP image and text FAISS indices exist on disk."""
    return (
        SIGLIP_IMG_INDEX_PATH.exists()
        and SIGLIP_IMG_IDS_PATH.exists()
        and SIGLIP_TXT_INDEX_PATH.exists()
        and SIGLIP_TXT_IDS_PATH.exists()
    )


class HybridIndexStore:
    """Read-optimized wrapper over SigLIP image & text indices with auto-reload."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sig: Optional[Tuple[int, int, int, int]] = None
        self.img_index: Optional[faiss.IndexFlatIP] = None
        self.img_ids: List[int] = []
        self.txt_index: Optional[faiss.IndexFlatIP] = None
        self.txt_ids: List[int] = []
        self.logit_scale: float = 117.0
        self.logit_bias: float = -12.9
        self.refresh_if_changed()

    def _current_sig(self) -> Optional[Tuple[int, int, int, int]]:
        if not siglip_indices_ready():
            return None
        try:
            s1 = SIGLIP_IMG_INDEX_PATH.stat()
            s2 = SIGLIP_TXT_INDEX_PATH.stat()
            return (s1.st_mtime_ns, s1.st_size, s2.st_mtime_ns, s2.st_size)
        except OSError:
            return None

    def refresh_if_changed(self) -> bool:
        with self._lock:
            sig = self._current_sig()
            if sig is None:
                return False
            if sig == self._sig and self.img_index is not None and self.txt_index is not None:
                return True
            try:
                self.img_index = faiss.read_index(str(SIGLIP_IMG_INDEX_PATH))
                self.img_ids = [int(x) for x in json.loads(SIGLIP_IMG_IDS_PATH.read_text(encoding="utf-8"))]
                self.txt_index = faiss.read_index(str(SIGLIP_TXT_INDEX_PATH))
                self.txt_ids = [int(x) for x in json.loads(SIGLIP_TXT_IDS_PATH.read_text(encoding="utf-8"))]
                if SIGLIP_META_PATH.exists():
                    meta = json.loads(SIGLIP_META_PATH.read_text(encoding="utf-8"))
                    self.logit_scale = float(meta.get("logit_scale", self.logit_scale))
                    self.logit_bias = float(meta.get("logit_bias", self.logit_bias))
                self._sig = sig
                return True
            except Exception:
                return False

    def search_hybrid(
        self,
        pil_image: Image.Image,
        db: PokedexDatabase,
        siglip_encoder: SigLIPEncoder,
        dino_encoder: Optional[DINOv2Encoder] = None,
        mode: str = "hybrid",
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Rank Pokémon forms using Hybrid (SigLIP text + SigLIP image + DINOv2 image) fusion.

        Args:
            mode: "hybrid" | "semantic" | "dino"
        """
        if mode == "dino":
            if dino_encoder is None:
                raise ValueError("DINOv2 encoder is required for dino mode.")
            q_dino = dino_encoder.encode_query(pil_image)
            hits = db.search_similar(q_dino, top_k=top_k)
            for h in hits:
                h["hybrid_score"] = h["match_percent"]
                h["dino_percent"] = h["match_percent"]
                h["siglip_img_percent"] = None
                h["siglip_txt_percent"] = None
                h["mode_used"] = "dino"
            return hits

        if not self.refresh_if_changed() or self.img_index is None or self.txt_index is None:
            # Graceful fallback to DINOv2 if SigLIP index hasn't been built yet
            if dino_encoder is None:
                return []
            return self.search_hybrid(pil_image, db, siglip_encoder, dino_encoder, mode="dino", top_k=top_k)

        q_siglip = siglip_encoder.encode_image(pil_image)
        q_siglip = np.ascontiguousarray(q_siglip, dtype=np.float32)

        # 1. SigLIP Image ↔ Image cosine similarities (all forms)
        img_scores, img_idxs = self.img_index.search(q_siglip, min(self.img_index.ntotal, 1351))
        sig_img_by_form: Dict[int, float] = {}
        for idx, sc in zip(img_idxs[0], img_scores[0]):
            if 0 <= int(idx) < len(self.img_ids):
                fid = self.img_ids[int(idx)]
                if fid not in sig_img_by_form or float(sc) > sig_img_by_form[fid]:
                    sig_img_by_form[fid] = float(sc)

        # 2. SigLIP Image ↔ Text calibrated probabilities across ALL forms
        txt_scores, txt_idxs = self.txt_index.search(q_siglip, self.txt_index.ntotal)
        raw_logits = self.logit_scale * txt_scores[0] + self.logit_bias
        # Numerically stable sigmoid probability (independent per form — shows true match strength!)
        sig_txt_sigmoid = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -30.0, 30.0)))
        # Relative softmax share over all forms (sharp ranking signal)
        shifted = raw_logits - float(np.max(raw_logits))
        exp_scores = np.exp(np.clip(shifted, -40.0, 0.0))
        sig_txt_softmax = exp_scores / float(np.sum(exp_scores))

        sig_txt_cos_by_form: Dict[int, float] = {}
        sig_txt_sig_by_form: Dict[int, float] = {}
        sig_txt_smx_by_form: Dict[int, float] = {}
        for idx, cos_v, sig_v, smx_v in zip(txt_idxs[0], txt_scores[0], sig_txt_sigmoid, sig_txt_softmax):
            if 0 <= int(idx) < len(self.txt_ids):
                fid = self.txt_ids[int(idx)]
                sig_txt_cos_by_form[fid] = float(cos_v)
                sig_txt_sig_by_form[fid] = float(sig_v)
                sig_txt_smx_by_form[fid] = float(smx_v)

        # 3. DINOv2 fine-grained visual similarity (optional in semantic-only mode)
        dino_by_form: Dict[int, float] = {}
        dino_view_by_form: Dict[int, str] = {}
        if mode == "hybrid" and dino_encoder is not None and db.index.ntotal > 0:
            q_dino = dino_encoder.encode_query(pil_image)
            dino_hits = db.search_similar(q_dino, top_k=60)
            for h in dino_hits:
                fid = int(h["form_id"])
                dino_by_form[fid] = float(h["cosine_score"])
                dino_view_by_form[fid] = str(h.get("matched_view") or "full_crop")

        # Gather candidate pool from top hits across all signals
        top_sig_img = sorted(sig_img_by_form.items(), key=lambda kv: kv[1], reverse=True)[:40]
        top_sig_txt = sorted(sig_txt_smx_by_form.items(), key=lambda kv: kv[1], reverse=True)[:40]
        top_dino = sorted(dino_by_form.items(), key=lambda kv: kv[1], reverse=True)[:40]

        candidate_ids: set[int] = set()
        candidate_ids.update(fid for fid, _ in top_sig_img)
        candidate_ids.update(fid for fid, _ in top_sig_txt)
        candidate_ids.update(fid for fid, _ in top_dino)

        # Detect whether the query strongly resembles an exact 2D indexed artwork (high DINOv2 peak)
        best_dino_cos = max(dino_by_form.values(), default=0.0)
        is_exact_art_query = best_dino_cos >= 0.89

        ranked_raw: List[Tuple[float, int]] = []
        for fid in candidate_ids:
            s_img = max(0.0, sig_img_by_form.get(fid, 0.0))
            s_txt_sig = sig_txt_sig_by_form.get(fid, 0.0)
            s_txt_smx = sig_txt_smx_by_form.get(fid, 0.0)
            s_dino = max(0.0, dino_by_form.get(fid, 0.0))

            # Blend sigmoid + softmax so real-world photos cleanly separate the true Pokémon
            s_txt = 0.55 * s_txt_sig + 0.45 * s_txt_smx

            if mode == "semantic":
                combined = 0.55 * s_img + 0.45 * s_txt
            elif is_exact_art_query:
                # For exact official art / card crops / sprites, lean on DINOv2 + SigLIP visual precision
                combined = 0.45 * s_dino + 0.35 * s_img + 0.20 * s_txt
            else:
                # For real-world photos (plushies, figurines, hand-held cards, fan art),
                # SigLIP semantic + cross-domain visual dominate over DINOv2's texture bias!
                combined = 0.42 * s_img + 0.48 * s_txt + 0.10 * s_dino

            ranked_raw.append((combined, fid))

        ranked_raw.sort(key=lambda pair: pair[0], reverse=True)

        # Build rich result dicts for top_k forms
        results: List[Dict[str, Any]] = []
        for combined, fid in ranked_raw[:top_k]:
            form = db.get_form_by_id(fid)
            if not form:
                continue
            entry = dict(form)
            s_dino = dino_by_form.get(fid, 0.0)
            s_img = sig_img_by_form.get(fid, 0.0)
            s_txt_sig = sig_txt_sig_by_form.get(fid, 0.0)
            s_txt_smx = sig_txt_smx_by_form.get(fid, 0.0)

            display_pct = round(max(0.0, min(100.0, combined * 100.0)), 1)
            entry["cosine_score"] = round(float(combined), 4)
            entry["match_percent"] = display_pct
            entry["hybrid_score"] = display_pct
            entry["dino_percent"] = round(max(0.0, min(100.0, s_dino * 100.0)), 1) if fid in dino_by_form else None
            entry["siglip_img_percent"] = round(max(0.0, min(100.0, s_img * 100.0)), 1)
            entry["siglip_txt_percent"] = round(max(0.0, min(100.0, s_txt_sig * 100.0)), 1)
            entry["siglip_txt_share"] = round(max(0.0, min(100.0, s_txt_smx * 100.0)), 1)
            entry["matched_view"] = (
                dino_view_by_form.get(fid)
                if is_exact_art_query and fid in dino_view_by_form
                else "siglip_semantic"
            )
            entry["mode_used"] = mode
            entry["query_style_hint"] = "Exact / 2D Art" if is_exact_art_query else "Real Photo / Cross-Domain"
            results.append(entry)

        return results


_hybrid_store_singleton: Optional[HybridIndexStore] = None


def get_hybrid_store() -> HybridIndexStore:
    global _hybrid_store_singleton
    if _hybrid_store_singleton is None:
        _hybrid_store_singleton = HybridIndexStore()
    return _hybrid_store_singleton
