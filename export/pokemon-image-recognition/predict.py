"""Drop-in ONNX Runtime SDK for mintucode/pokemon-image-recognition.

Install:
    pip install onnxruntime pillow numpy huggingface_hub

Quickstart (auto-downloads from Hugging Face on first run):
    from predict import PokemonDetector

    detector = PokemonDetector()
    result = detector.identify("photo.jpg")
    if result["recognized"]:
        top = result["match"]
        print(top["display_name"], top["confidence_percent"])
    else:
        print(result["message"])  # "Not recognized as a Pokémon"

Local folder mode:
    detector = PokemonDetector("./pokemon-image-recognition")
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

DEFAULT_REPO_ID = "mintucode/pokemon-image-recognition"
REQUIRED_FILES = ("pokemon_detector.onnx", "config.json", "labels.json")

# Default calibrated threshold for the baked-in cross-universe IsPokemonGate (v2.0.0+).
DEFAULT_MIN_IS_POKEMON_PROB = 0.5
# Fallback thresholds if loading an older v1.x 2-output ONNX file.
DEFAULT_MIN_LOGIT = 62.0
DEFAULT_MIN_CONFIDENCE = 50.0
DEFAULT_HIGH_CONF_LOGIT = 72.0
NOT_RECOGNIZED_MESSAGE = "Not recognized as a Pokémon"

ImageInput = Union[str, Path, bytes, Image.Image]


def _resolve_model_dir(model_dir: Optional[Union[str, Path]], repo_id: str) -> Path:
    """Use a local folder if it contains the ONNX bundle, else download from Hugging Face."""
    if model_dir is not None:
        local = Path(model_dir).expanduser().resolve()
        if all((local / fn).exists() for fn in REQUIRED_FILES):
            return local

    here = Path(__file__).resolve().parent
    if model_dir is None and all((here / fn).exists() for fn in REQUIRED_FILES):
        return here

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Local model files not found. Either pass a local folder containing "
            "pokemon_detector.onnx, config.json, and labels.json, or install "
            "huggingface_hub: pip install huggingface_hub"
        ) from exc

    downloaded_paths = [
        Path(hf_hub_download(repo_id=repo_id, filename=fn))
        for fn in REQUIRED_FILES
    ]
    return downloaded_paths[0].parent


def _load_pil(image: ImageInput) -> Image.Image:
    """Load a PIL Image from a file path, URL, base64 data URI, raw bytes, or PIL Image."""
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, (bytes, bytearray)):
        img = Image.open(BytesIO(image))
        img.load()
        return img

    text = str(image).strip()
    if text.startswith("data:image/") and "," in text:
        b64 = text.split(",", 1)[1]
        img = Image.open(BytesIO(base64.b64decode(b64)))
        img.load()
        return img
    if text.startswith(("http://", "https://")):
        with urlopen(text, timeout=15) as resp:
            img = Image.open(BytesIO(resp.read()))
            img.load()
            return img

    img = Image.open(text)
    img.load()
    return img


class PokemonDetector:
    """Fast ONNX Runtime detector for all 1,025 Pokémon species and 1,351 forms."""

    def __init__(
        self,
        model_dir: Optional[Union[str, Path]] = None,
        repo_id: str = DEFAULT_REPO_ID,
        providers: Optional[Sequence[str]] = None,
        min_logit: Optional[float] = None,
        min_confidence: Optional[float] = None,
    ) -> None:
        self.model_dir = _resolve_model_dir(model_dir, repo_id)
        self.config: Dict[str, Any] = json.loads(
            (self.model_dir / "config.json").read_text(encoding="utf-8")
        )
        self.labels: List[Dict[str, Any]] = json.loads(
            (self.model_dir / "labels.json").read_text(encoding="utf-8")
        )
        self._by_name: Dict[str, Dict[str, Any]] = {
            item["form_name"].lower(): item for item in self.labels
        }
        self._by_chain: Dict[int, List[Dict[str, Any]]] = {}
        for item in self.labels:
            self._by_chain.setdefault(int(item["chain_id"]), []).append(item)

        thresholds = self.config.get("rejection_thresholds") or {}
        self.min_is_pokemon_prob = float(
            thresholds.get("min_is_pokemon_prob", DEFAULT_MIN_IS_POKEMON_PROB)
        )
        self.min_logit = float(
            min_logit if min_logit is not None else thresholds.get("min_logit", DEFAULT_MIN_LOGIT)
        )
        self.min_confidence = float(
            min_confidence
            if min_confidence is not None
            else thresholds.get("min_confidence_percent", DEFAULT_MIN_CONFIDENCE)
        )
        self.high_confidence_logit = float(
            thresholds.get("high_confidence_logit", DEFAULT_HIGH_CONF_LOGIT)
        )

        self.image_size = int(self.config["image_size"])
        self.mean = np.array(self.config["normalize_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(self.config["normalize_std"], dtype=np.float32).reshape(1, 3, 1, 1)

        chosen_providers = list(providers) if providers else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(
            str(self.model_dir / "pokemon_detector.onnx"),
            providers=chosen_providers,
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image: ImageInput) -> np.ndarray:
        """Convert any supported image input into a normalized (1, 3, 224, 224) float32 tensor."""
        img = ImageOps.exif_transpose(_load_pil(image))
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (245, 245, 245, 255))
            img = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            img = img.convert("RGB")

        img = img.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, H, W)
        return (arr - self.mean) / self.std

    def _decode_top_k(
        self,
        logits_1d: np.ndarray,
        probs_1d: np.ndarray,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        k = max(1, min(top_k, len(self.labels)))
        top_idxs = np.argsort(-probs_1d)[:k]
        top_margin = (
            float(probs_1d[top_idxs[0]] - probs_1d[top_idxs[1]]) * 100.0
            if len(top_idxs) > 1
            else 100.0
        )

        results: List[Dict[str, Any]] = []
        top_species_id = int(self.labels[int(top_idxs[0])]["species_id"])
        species_prob = float(
            sum(
                probs_1d[i]
                for i, lbl in enumerate(self.labels)
                if int(lbl["species_id"]) == top_species_id
            )
        )
        for rank, idx in enumerate(top_idxs, start=1):
            item = dict(self.labels[int(idx)])
            prob_val = float(probs_1d[int(idx)])
            logit_val = float(logits_1d[int(idx)])
            item["rank"] = rank
            item["confidence_percent"] = round(prob_val * 100.0, 2)
            item["probability"] = round(prob_val, 6)
            item["logit"] = round(logit_val, 4)
            if rank == 1:
                item["margin_percent"] = round(top_margin, 2)
                item["species_confidence_percent"] = round(species_prob * 100.0, 2)
            results.append(item)
        return results

    def _run_session(self, pixel_values: np.ndarray):
        outs = self.session.run(None, {self.input_name: pixel_values})
        logits = outs[0]
        probs = outs[1]
        is_poke = outs[2] if len(outs) >= 3 else None
        return logits, probs, is_poke

    def _is_recognized(
        self,
        top_logit: float,
        top_confidence: float,
        logit_gate: float,
        conf_gate: float,
        is_pokemon_prob: Optional[float] = None,
        min_is_pokemon: Optional[float] = None,
    ) -> bool:
        """Use the baked-in cross-universe IsPokemonGate when present (v2.0+); else logit rule."""
        if is_pokemon_prob is not None:
            gate = self.min_is_pokemon_prob if min_is_pokemon is None else float(min_is_pokemon)
            return is_pokemon_prob >= gate
        return (top_logit >= self.high_confidence_logit) or (
            top_logit >= logit_gate and top_confidence >= conf_gate
        )

    def identify(
        self,
        image: ImageInput,
        top_k: int = 5,
        min_logit: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_is_pokemon_prob: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Identify a Pokémon or cleanly reject non-Pokémon creatures/objects with zero suggestions."""
        logit_gate = self.min_logit if min_logit is None else float(min_logit)
        conf_gate = self.min_confidence if min_confidence is None else float(min_confidence)

        pixel_values = self.preprocess(image)
        logits, probs, is_poke = self._run_session(pixel_values)
        raw_preds = self._decode_top_k(logits[0], probs[0], top_k=top_k)
        top = raw_preds[0]
        p_is_poke = float(is_poke[0][0]) if is_poke is not None else None

        is_pokemon = self._is_recognized(
            top["logit"],
            top["confidence_percent"],
            logit_gate,
            conf_gate,
            is_pokemon_prob=p_is_poke,
            min_is_pokemon=min_is_pokemon_prob,
        )
        if not is_pokemon:
            return {
                "recognized": False,
                "message": NOT_RECOGNIZED_MESSAGE,
                "is_pokemon_prob": round(p_is_poke * 100.0, 2) if p_is_poke is not None else None,
                "match": None,
                "predictions": [],
            }

        if p_is_poke is not None:
            top["is_pokemon_prob"] = round(p_is_poke * 100.0, 2)

        return {
            "recognized": True,
            "message": f"Recognized as {top['display_name']}",
            "is_pokemon_prob": round(p_is_poke * 100.0, 2) if p_is_poke is not None else None,
            "match": top,
            "predictions": raw_preds,
        }

    def predict(
        self,
        image: ImageInput,
        top_k: int = 5,
        min_logit: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_is_pokemon_prob: Optional[float] = None,
        allow_unrecognized: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return top_k Pokémon predictions, or an empty list if not recognized as a Pokémon."""
        if allow_unrecognized:
            pixel_values = self.preprocess(image)
            logits, probs, _ = self._run_session(pixel_values)
            return self._decode_top_k(logits[0], probs[0], top_k=top_k)
        result = self.identify(
            image,
            top_k=top_k,
            min_logit=min_logit,
            min_confidence=min_confidence,
            min_is_pokemon_prob=min_is_pokemon_prob,
        )
        return result["predictions"]

    def predict_batch(
        self,
        images: Sequence[ImageInput],
        top_k: int = 3,
        min_logit: Optional[float] = None,
        min_confidence: Optional[float] = None,
        min_is_pokemon_prob: Optional[float] = None,
        allow_unrecognized: bool = False,
    ) -> List[List[Dict[str, Any]]]:
        """Run batched inference over multiple images with built-in non-Pokémon rejection."""
        if not images:
            return []
        logit_gate = self.min_logit if min_logit is None else float(min_logit)
        conf_gate = self.min_confidence if min_confidence is None else float(min_confidence)

        batch = np.concatenate([self.preprocess(img) for img in images], axis=0)
        logits, probs, is_poke = self._run_session(batch)
        all_results: List[List[Dict[str, Any]]] = []
        for b_idx in range(len(images)):
            preds = self._decode_top_k(logits[b_idx], probs[b_idx], top_k=top_k)
            top = preds[0]
            p_is_poke = float(is_poke[b_idx][0]) if is_poke is not None else None
            if (not allow_unrecognized) and (
                not self._is_recognized(
                    top["logit"],
                    top["confidence_percent"],
                    logit_gate,
                    conf_gate,
                    is_pokemon_prob=p_is_poke,
                    min_is_pokemon=min_is_pokemon_prob,
                )
            ):
                all_results.append([])
            else:
                all_results.append(preds)
        return all_results

    def get_by_name(self, form_name: str) -> Optional[Dict[str, Any]]:
        """Look up metadata for any form slug (e.g., 'raichu-alola')."""
        return self._by_name.get(form_name.strip().lower())

    def get_family(self, chain_id: int) -> List[Dict[str, Any]]:
        """Return all forms belonging to an evolution chain ID."""
        return list(self._by_chain.get(int(chain_id), []))


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path_or_url>")
        raise SystemExit(1)

    detector = PokemonDetector()
    res = detector.identify(sys.argv[1], top_k=5)
    if not res["recognized"]:
        print(f"\n{res['message']}")
        raise SystemExit(0)

    top = res["match"]
    cat = f" · {top['category']}" if top.get("category") else ""
    sp_conf = top.get("species_confidence_percent", top["confidence_percent"])
    if sp_conf - top["confidence_percent"] >= 1.0:
        conf_str = f"{sp_conf:.2f}% species ({top['confidence_percent']:.2f}% exact form)"
    else:
        conf_str = f"{top['confidence_percent']:.2f}%"
    print(f"\nTop Match: {top['display_name']} (#{top['form_id']}){cat} — {conf_str}")
    if top.get("description"):
        print(f"\n{top['description']}\n")
    print(f"Types: {' / '.join(top['types'])}  |  Region: {top['region']}  |  BST: {top['bst']}")
    print(f"Family: {top['family_label']}  |  Trigger: {' / '.join(top['triggers'])}")
    print("\nTop 5:")
    for pred in res["predictions"]:
        print(f"  #{pred['rank']} {pred['display_name']:24s} (#{pred['form_id']:<5}) {pred['confidence_percent']:6.2f}%")
