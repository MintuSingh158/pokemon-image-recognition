"""Export a standalone, downloadable Pokémon Vision-Language Classifier Model Bundle.

Produces `export/pokemon-image-recognition/` containing:
  - pokemon_detector.onnx    : End-to-end model (pixel_values -> logits & probabilities for 1,351 forms)
  - pokemon_head.safetensors : Compact multi-modal prototype classifier head (~4 MB)
  - pokemon_head.pt          : PyTorch checkpoint of the prototype head (~4 MB)
  - config.json              : Preprocessing & architecture metadata
  - labels.json              : Complete Pokédex metadata for all 1,351 classes
  - predict.py               : Zero-dependency ONNX Runtime inference SDK (no torch/transformers/FAISS/SQLite!)
  - README.md                : Ready-to-upload Hugging Face Model Card (Python, JS/Web, Mobile)
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
import faiss

from database import BASE_DIR, PokedexDatabase
from hybrid_encoder import (
    SIGLIP_DIM,
    SIGLIP_IMG_IDS_PATH,
    SIGLIP_IMG_INDEX_PATH,
    SIGLIP_META_PATH,
    SIGLIP_MODEL_NAME,
    SIGLIP_TXT_IDS_PATH,
    SIGLIP_TXT_INDEX_PATH,
    get_siglip_encoder,
)

EXPORT_DIR = BASE_DIR / "export" / "pokemon-image-recognition"
DEFAULT_IMG_WEIGHT = 0.55
DEFAULT_TXT_WEIGHT = 0.45


def _pretty_name(slug: str) -> str:
    return slug.replace("-", " ").title()


def _collect_triggers_by_species(tree_root: Dict[str, Any]) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}

    def _walk(node: Dict[str, Any]) -> None:
        out[int(node["species_id"])] = node.get("triggers") or ["Base Stage"]
        for child in node.get("children") or []:
            _walk(child)

    _walk(tree_root)
    return out


class PokemonPrototypeHead(nn.Module):
    """Multi-modal cosine prototype classifier head over 768-d SigLIP embeddings."""

    def __init__(self, weights: torch.Tensor, scale: float, bias: float) -> None:
        super().__init__()
        # weights: (num_classes, 768), L2-normalized rows
        self.register_buffer("weight", weights.float())
        self.register_buffer("logit_scale", torch.tensor(float(scale), dtype=torch.float32))
        self.register_buffer("logit_bias", torch.tensor(float(bias), dtype=torch.float32))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        normed = F.normalize(embeddings, p=2, dim=-1)
        return self.logit_scale * torch.matmul(normed, self.weight.t()) + self.logit_bias


class PokemonEndToEndONNX(nn.Module):
    """Single-graph model: normalized RGB image tensor (N,3,224,224) -> (logits, probabilities)."""

    def __init__(self, vision_model: nn.Module, head: PokemonPrototypeHead) -> None:
        super().__init__()
        self.vision_model = vision_model
        self.head = head

    def forward(self, pixel_values: torch.Tensor):
        outputs = self.vision_model(pixel_values=pixel_values)
        pooled = outputs.pooler_output
        logits = self.head(pooled)
        probs = F.softmax(logits, dim=-1)
        return logits, probs


def _load_index_vectors(index_path: Path, ids_path: Path) -> Dict[int, np.ndarray]:
    ix = faiss.read_index(str(index_path))
    ids = [int(x) for x in json.loads(ids_path.read_text(encoding="utf-8"))]
    mat = ix.reconstruct_n(0, ix.ntotal)
    return {fid: np.asarray(mat[i], dtype=np.float32) for i, fid in enumerate(ids)}


def build_labels_and_weights(
    db: PokedexDatabase,
    w_img: float = DEFAULT_IMG_WEIGHT,
    w_txt: float = DEFAULT_TXT_WEIGHT,
):
    img_vecs = _load_index_vectors(SIGLIP_IMG_INDEX_PATH, SIGLIP_IMG_IDS_PATH)
    txt_vecs = _load_index_vectors(SIGLIP_TXT_INDEX_PATH, SIGLIP_TXT_IDS_PATH)
    meta = json.loads(SIGLIP_META_PATH.read_text(encoding="utf-8"))
    logit_scale = float(meta["logit_scale"])
    logit_bias = float(meta["logit_bias"])

    # Gather family labels & triggers cleanly
    family_info_by_chain: Dict[int, Dict[str, Any]] = {}
    triggers_by_species: Dict[int, List[str]] = {}
    for fam in db.get_all_families():
        cid = int(fam["chain_id"])
        details = db.get_family_details(cid)
        if not details:
            continue
        family_info_by_chain[cid] = {
            "family_label": details["family_label"],
            "total_forms": len(details["forms"]),
        }
        triggers_by_species.update(_collect_triggers_by_species(details["tree"]["root"]))

    forms = db.get_all_forms()
    labels: List[Dict[str, Any]] = []
    weight_rows: List[np.ndarray] = []

    for form in forms:
        fid = int(form["form_id"])
        if fid not in txt_vecs and fid not in img_vecs:
            continue

        vi = img_vecs.get(fid)
        vt = txt_vecs.get(fid)
        if vi is not None and vt is not None:
            blended = w_img * vi + w_txt * vt
        elif vi is not None:
            blended = vi.copy()
        else:
            blended = vt.copy()

        norm = float(np.linalg.norm(blended))
        if norm > 0:
            blended = blended / norm
        weight_rows.append(blended.astype(np.float32))

        cid = int(form["chain_id"])
        sp_id = int(form["species_id"])
        fam_meta = family_info_by_chain.get(cid, {})
        types = [t for t in (form.get("type_1"), form.get("type_2")) if t]
        stats = {
            "hp": int(form.get("hp", 0)),
            "attack": int(form.get("attack", 0)),
            "defense": int(form.get("defense", 0)),
            "sp_atk": int(form.get("sp_atk", 0)),
            "sp_def": int(form.get("sp_def", 0)),
            "speed": int(form.get("speed", 0)),
        }
        labels.append(
            {
                "class_id": len(labels),
                "form_id": fid,
                "species_id": sp_id,
                "form_name": str(form["form_name"]),
                "display_name": _pretty_name(str(form["form_name"])),
                "is_default": bool(form.get("is_default", 1)),
                "chain_id": cid,
                "family_label": fam_meta.get("family_label", ""),
                "stage_order": int(form.get("stage_order", 1)),
                "triggers": triggers_by_species.get(sp_id, ["Base Stage"]),
                "region": form.get("region") or "Unknown",
                "types": types,
                "stats": stats,
                "bst": sum(stats.values()),
                "height_m": float(form.get("height_m", 0.0)),
                "weight_kg": float(form.get("weight_kg", 0.0)),
                "abilities": form.get("abilities") or "",
                "official_sprite_url": form.get("official_sprite_url"),
                "has_image_prototype": vi is not None,
            }
        )

    weights_np = np.ascontiguousarray(np.vstack(weight_rows), dtype=np.float32)
    return labels, weights_np, logit_scale, logit_bias


STANDALONE_PREDICT_PY = '''"""Zero-dependency ONNX Runtime SDK for Pokemon Vision 1351 Classifier.

Install only:
    pip install onnxruntime pillow numpy

Usage:
    from predict import PokemonDetector

    detector = PokemonDetector(".")
    results = detector.predict("pikachu.jpg", top_k=5)
    print(results[0]["display_name"], results[0]["confidence_percent"])
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


class PokemonDetector:
    """Drop-in Pokemon form detector powered by ONNX Runtime."""

    def __init__(self, model_dir: Union[str, Path] = ".") -> None:
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.labels = json.loads((self.model_dir / "labels.json").read_text(encoding="utf-8"))
        self.image_size = int(self.config["image_size"])
        self.mean = np.array(self.config["normalize_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(self.config["normalize_std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.session = ort.InferenceSession(
            str(self.model_dir / "pokemon_detector.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        img = Image.open(image) if not isinstance(image, Image.Image) else image
        img = ImageOps.exif_transpose(img)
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

    def predict(self, image: Union[str, Path, Image.Image], top_k: int = 5) -> List[Dict[str, Any]]:
        pixel_values = self.preprocess(image)
        logits, probs = self.session.run(None, {self.input_name: pixel_values})
        probs_1d = probs[0]
        logits_1d = logits[0]

        k = min(top_k, len(self.labels))
        top_idxs = np.argsort(-probs_1d)[:k]
        results: List[Dict[str, Any]] = []
        for idx in top_idxs:
            item = dict(self.labels[int(idx)])
            prob_val = float(probs_1d[int(idx)])
            logit_val = float(logits_1d[int(idx)])
            item["confidence_percent"] = round(prob_val * 100.0, 2)
            item["probability"] = round(prob_val, 6)
            item["logit"] = round(logit_val, 4)
            results.append(item)
        return results


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        raise SystemExit(1)
    detector = PokemonDetector(Path(__file__).resolve().parent)
    preds = detector.predict(sys.argv[1], top_k=5)
    for rank, pred in enumerate(preds, start=1):
        print(f"#{rank} {pred['display_name']} (#{pred['form_id']}) — {pred['confidence_percent']:.2f}%")
'''


MODEL_CARD_MD = '''---
license: mit
tags:
  - image-classification
  - onnx
  - siglip
  - pokemon
  - computer-vision
  - zero-shot-classification
pipeline_tag: image-classification
library_name: onnxruntime
---

# Pokémon Vision 1351 (`pokemon-image-recognition`)

A **downloadable, end-to-end ONNX & PyTorch/safetensors model** that classifies **all 1,025 Pokémon species and 1,351 forms** (default, regional, Mega, Gigantamax, Cap, Cosplay, and alternate forms) — built to drop directly into **web apps, mobile apps, and Python backends**.

## Highlights
- **End-to-end ONNX (`pokemon_detector.onnx`)**: Feed a `224×224` RGB image tensor in, get **1,351 logits & probabilities** out. Works anywhere via `onnxruntime`, `onnxruntime-web` (browser), iOS, Android, Flutter, and React Native.
- **Works across domains**: Handles official 2D artwork, anime screenshots, TCG card crops, **real-world photos, plush toys, and figurines** thanks to its multi-modal **SigLIP image + text prototype head** (`google/siglip-base-patch16-224` backbone).
- **Rich metadata included (`labels.json`)**: Every predicted class index maps straight to types, base stats, BST, abilities, height/weight, region, evolution chain, triggers, and PokéAPI artwork URL.
- **No copyrighted image assets bundled**: Weights are numerical feature prototypes only; metadata sourced from [PokéAPI v2](https://pokeapi.co/).

## Files
| File | Purpose |
|---|---|
| `pokemon_detector.onnx` | Full end-to-end ONNX model (`pixel_values → logits, probs`) |
| `pokemon_head.safetensors` | Compact `(1351, 768)` prototype classifier head |
| `pokemon_head.pt` | PyTorch state dict for the prototype head |
| `config.json` | Preprocessing constants (`224×224`, mean/std `[0.5, 0.5, 0.5]`) |
| `labels.json` | Full metadata for all 1,351 output classes |
| `predict.py` | Minimal Python SDK (`onnxruntime + pillow + numpy` only) |

## Quickstart (Python — Zero PyTorch/Transformers Needed)
```bash
pip install onnxruntime pillow numpy
```

```python
from predict import PokemonDetector

detector = PokemonDetector(".")
top5 = detector.predict("pikachu.jpg", top_k=5)
print(top5[0]["display_name"], top5[0]["confidence_percent"], top5[0]["types"])
```

## Quickstart (Web / JavaScript with `onnxruntime-web`)
1. Load `pokemon_detector.onnx` and `labels.json` in the browser.
2. Resize image to `224×224`, convert RGB bytes to `float32` normalized with `(pixel / 255 - 0.5) / 0.5` in `NCHW` layout `[1, 3, 224, 224]`.
3. Run `session.run({ pixel_values: tensor })`, pick `argmax(probs)`, and look up `labels[idx]`.

## Attribution & Disclaimer
- Vision-language backbone: `google/siglip-base-patch16-224`
- Metadata: [PokéAPI v2](https://pokeapi.co/)
- Pokémon is a trademark of Nintendo / Creatures Inc. / GAME FREAK inc. This project is non-commercial / educational and does not distribute copyrighted artwork images.
'''


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    db = PokedexDatabase()

    print("[export] Building multi-modal prototype head (1,351 classes x 768-d)...", flush=True)
    labels, weights_np, logit_scale, logit_bias = build_labels_and_weights(db)
    num_classes = len(labels)
    print(f"[export] Classes: {num_classes} (with image prototype: {sum(1 for x in labels if x['has_image_prototype'])})", flush=True)

    weights_t = torch.from_numpy(weights_np)
    head = PokemonPrototypeHead(weights_t, scale=logit_scale, bias=logit_bias).eval()

    # 1. Save compact head in safetensors & PyTorch formats (~4 MB each)
    save_file(
        {
            "weight": weights_t,
            "logit_scale": torch.tensor(logit_scale, dtype=torch.float32),
            "logit_bias": torch.tensor(logit_bias, dtype=torch.float32),
        },
        str(EXPORT_DIR / "pokemon_head.safetensors"),
    )
    torch.save(head.state_dict(), str(EXPORT_DIR / "pokemon_head.pt"))
    print("[export] Saved pokemon_head.safetensors and pokemon_head.pt", flush=True)

    # 2. Export full end-to-end ONNX model on CPU FP32 for universal compatibility
    print("[export] Loading SigLIP vision backbone on CPU FP32 for ONNX export...", flush=True)
    sig_enc = get_siglip_encoder()
    vision_cpu = sig_enc.model.vision_model.to(device="cpu", dtype=torch.float32).eval()
    e2e = PokemonEndToEndONNX(vision_cpu, head).eval()

    # Move original SigLIP model back to its device untouched? Script exits after export anyway.
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    onnx_path = EXPORT_DIR / "pokemon_detector.onnx"
    print(f"[export] Exporting end-to-end ONNX graph to {onnx_path}...", flush=True)

    with torch.inference_mode():
        torch.onnx.export(
            e2e,
            dummy,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["logits", "probs"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "probs": {0: "batch_size"},
            },
            dynamo=False,
        )

    # Verify ONNX graph integrity & size
    import onnx
    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[export] ONNX check PASSED! Single-file size: {size_mb:.1f} MB", flush=True)

    # 3. Write config.json, labels.json, predict.py, README.md
    config = {
        "model_name": "pokemon-image-recognition",
        "backbone": SIGLIP_MODEL_NAME,
        "embedding_dim": SIGLIP_DIM,
        "num_classes": num_classes,
        "image_size": 224,
        "normalize_mean": [0.5, 0.5, 0.5],
        "normalize_std": [0.5, 0.5, 0.5],
        "prototype_blend": {"image_weight": DEFAULT_IMG_WEIGHT, "text_weight": DEFAULT_TXT_WEIGHT},
        "logit_scale": round(logit_scale, 4),
        "logit_bias": round(logit_bias, 4),
        "outputs": ["logits", "probs"],
    }
    (EXPORT_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (EXPORT_DIR / "labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    (EXPORT_DIR / "predict.py").write_text(STANDALONE_PREDICT_PY, encoding="utf-8")
    (EXPORT_DIR / "README.md").write_text(MODEL_CARD_MD, encoding="utf-8")
    print(f"[export] ALL DONE! Model bundle ready at {EXPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
