"""Export v2.0.0: pokemon-image-recognition with built-in cross-universe IsPokemonGate.

Outputs baked into a single quantized INT8 ONNX file (~98.7 MB):
  - logits          : float32[batch, 1351]  (cosine logits over 1,351 Pokémon forms)
  - probs           : float32[batch, 1351]  (softmax probabilities)
  - is_pokemon_prob : float32[batch, 1]     (calibrated P("genuine Pokémon vs. other game/world/object"))

Notice: `logits` and `probs` stay at output indices 0 and 1 for full backward compatibility.
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from io import BytesIO
import json
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import requests
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
from onnxruntime.quantization import QuantType, quantize_dynamic

from database import BASE_DIR, PokedexDatabase
from hybrid_encoder import (
    SIGLIP_IMG_IDS_PATH,
    SIGLIP_IMG_INDEX_PATH,
    SIGLIP_META_PATH,
    SIGLIP_TXT_IDS_PATH,
    SIGLIP_TXT_INDEX_PATH,
    get_siglip_encoder,
)

EXPORT_DIR = BASE_DIR / "export" / "pokemon-image-recognition"

# Broad multi-universe competing-creature & non-Pokémon semantic bank.
# Generalizes across Palworld, Digimon, Yu-Gi-Oh!, Monster Hunter, Sonic, Mario,
# fantasy monsters, anime characters, animals, objects, and UI screenshots.
NEG_PROMPTS: List[str] = [
    # Competing monster-taming & creature-collector franchises
    "a Palworld Pal creature, NOT a Pokémon",
    "a Palworld monster character",
    "a Digimon digital monster, NOT a Pokémon",
    "a Yu-Gi-Oh monster card creature",
    "a Yo-kai Watch character",
    "a Dragon Quest monster or slime",
    "a Monster Hunter beast or wyvern",
    "a Temtem, Coromon, or Nexomon creature",
    "a Shin Megami Tensei or Persona demon",
    "a Magic The Gathering fantasy creature",
    "a Bakugan or Beyblade creature",
    "a Cassette Beasts or Monster Sanctuary creature",
    # Other major game / anime / cartoon franchises
    "a Sonic the Hedgehog character",
    "a Super Mario character",
    "a Legend of Zelda character or monster",
    "a Kirby character",
    "a Genshin Impact character",
    "a Honkai Star Rail or Zenless Zone Zero character",
    "a Minecraft mob or blocky creature",
    "a Hollow Knight bug character",
    "an Undertale or Deltarune character",
    "a Five Nights at Freddys animatronic",
    "a Sanrio or Hello Kitty character",
    "a Studio Ghibli creature or spirit",
    "a Disney or Pixar character",
    "a SpongeBob, Doraemon, or cartoon mascot",
    "a Roblox or Fortnite character",
    "a World of Warcraft or Diablo monster",
    "a Dungeons and Dragons fantasy creature",
    "a Warhammer miniature or monster",
    "a Godzilla or kaiju movie monster",
    "a mecha robot, Transformer, or Gundam",
    "a superhero, villain, or comic book character",
    "a Ben 10 alien",
    "a Dragon Ball, Naruto, or One Piece character",
    "a furry or anthropomorphic original character",
    "an Egyptian god Anubis jackal warrior character",
    "a generic 3D video game monster render",
    "a realistic fantasy dragon or mythical beast",
    "a cute stuffed teddy bear plush toy",
    # Real-world non-Pokémon domains
    "a photo of a real dog, puppy, or wolf",
    "a photo of a real cat, kitten, or tiger",
    "a photo of a real bird, fish, insect, or wild animal",
    "a photo of a human face, person, or selfie",
    "a photo of food, meal, fruit, or pizza",
    "a photo of a coffee mug, cup, bottle, or drink",
    "a photo of a car, bike, truck, or vehicle",
    "a photo of a building, room, city, or street",
    "a photo of a mountain, beach, forest, or landscape",
    "a photo of a laptop, phone, keyboard, or electronics",
    "a photo of furniture, shoe, toy block, or household object",
    "a website screenshot, text, chart, or UI",
    "a solid plain color, noise, or abstract gradient",
]

POS_UNIV_PROMPTS: List[str] = [
    "an official Pokémon character",
    "a Pokémon creature from Nintendo and Game Freak",
    "a Pokémon plush toy or figurine",
    "a photo or drawing of a Pokémon",
]


def _load_index_map(index_path: Path, ids_path: Path):
    ix = faiss.read_index(str(index_path))
    ids = [int(x) for x in json.loads(ids_path.read_text(encoding="utf-8"))]
    mat = ix.reconstruct_n(0, ix.ntotal).astype(np.float32)
    return {fid: mat[i] for i, fid in enumerate(ids)}


def _extract_gate_features(
    embs: np.ndarray,
    W_blend: np.ndarray,
    W_pos_txt: np.ndarray,
    W_neg_txt: np.ndarray,
    W_pos_univ: np.ndarray,
    scale: float,
    bias: float,
) -> np.ndarray:
    """Compute the 6-feature cross-universe discriminator vector per embedding."""
    max_blend = np.max(scale * (embs @ W_blend.T) + bias, axis=1)
    max_ptxt = np.max(scale * (embs @ W_pos_txt.T) + bias, axis=1)
    max_ntxt = np.max(scale * (embs @ W_neg_txt.T) + bias, axis=1)
    max_puniv = np.max(scale * (embs @ W_pos_univ.T) + bias, axis=1)
    delta_t = max_ptxt - max_ntxt
    delta_u = max_puniv - max_ntxt
    return np.stack([max_blend, max_ptxt, max_ntxt, max_puniv, delta_t, delta_u], axis=1).astype(np.float32)


class PokemonV2EndToEndONNX(nn.Module):
    """Single-graph model outputting (logits, probs, is_pokemon_prob)."""

    def __init__(
        self,
        vision_model: nn.Module,
        W_blend: torch.Tensor,
        W_pos_txt: torch.Tensor,
        W_neg_txt: torch.Tensor,
        W_pos_univ: torch.Tensor,
        scale: float,
        bias: float,
        gate_weight: torch.Tensor,
        gate_bias: float,
    ) -> None:
        super().__init__()
        self.vision_model = vision_model
        self.register_buffer("W_blend", W_blend.float())
        self.register_buffer("W_pos_txt", W_pos_txt.float())
        self.register_buffer("W_neg_txt", W_neg_txt.float())
        self.register_buffer("W_pos_univ", W_pos_univ.float())
        self.register_buffer("logit_scale", torch.tensor(float(scale), dtype=torch.float32))
        self.register_buffer("logit_bias", torch.tensor(float(bias), dtype=torch.float32))
        self.register_buffer("gate_weight", gate_weight.float().view(6, 1))
        self.register_buffer("gate_bias", torch.tensor(float(gate_bias), dtype=torch.float32))

    def forward(self, pixel_values: torch.Tensor):
        pooled = self.vision_model(pixel_values=pixel_values).pooler_output
        normed = F.normalize(pooled, p=2, dim=-1)

        logits = self.logit_scale * torch.matmul(normed, self.W_blend.t()) + self.logit_bias
        probs = F.softmax(logits, dim=-1)

        # Cross-universe "is this a genuine Pokémon?" discriminator head
        max_blend = torch.max(logits, dim=-1).values
        max_ptxt = torch.max(
            self.logit_scale * torch.matmul(normed, self.W_pos_txt.t()) + self.logit_bias,
            dim=-1,
        ).values
        max_ntxt = torch.max(
            self.logit_scale * torch.matmul(normed, self.W_neg_txt.t()) + self.logit_bias,
            dim=-1,
        ).values
        max_puniv = torch.max(
            self.logit_scale * torch.matmul(normed, self.W_pos_univ.t()) + self.logit_bias,
            dim=-1,
        ).values
        delta_t = max_ptxt - max_ntxt
        delta_u = max_puniv - max_ntxt

        gate_feats = torch.stack(
            [max_blend, max_ptxt, max_ntxt, max_puniv, delta_t, delta_u], dim=-1
        )
        gate_logit = torch.matmul(gate_feats, self.gate_weight) + self.gate_bias
        is_pokemon_prob = torch.sigmoid(gate_logit)
        return logits, probs, is_pokemon_prob


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    db = PokedexDatabase()
    enc = get_siglip_encoder()
    meta = json.loads(SIGLIP_META_PATH.read_text(encoding="utf-8"))
    scale = float(meta["logit_scale"])
    bias = float(meta["logit_bias"])

    img_map = _load_index_map(SIGLIP_IMG_INDEX_PATH, SIGLIP_IMG_IDS_PATH)
    txt_map = _load_index_map(SIGLIP_TXT_INDEX_PATH, SIGLIP_TXT_IDS_PATH)

    labels = json.loads((EXPORT_DIR / "labels.json").read_text(encoding="utf-8"))
    blend_rows, ptxt_rows = [], []
    for item in labels:
        fid = int(item["form_id"])
        vi = img_map.get(fid)
        vt = txt_map.get(fid)
        b = (0.55 * vi + 0.45 * vt) if (vi is not None and vt is not None) else (vi if vi is not None else vt)
        b = b / (np.linalg.norm(b) + 1e-12)
        blend_rows.append(b.astype(np.float32))
        ptxt_rows.append((vt / (np.linalg.norm(vt) + 1e-12)).astype(np.float32))

    W_blend = np.vstack(blend_rows).astype(np.float32)
    W_pos_txt = np.vstack(ptxt_rows).astype(np.float32)

    print(f"[v2] Encoding {len(NEG_PROMPTS)} competing-universe negative prompts...", flush=True)
    W_neg_txt = enc.encode_texts_batch(NEG_PROMPTS).astype(np.float32)
    W_pos_univ = enc.encode_texts_batch(POS_UNIV_PROMPTS).astype(np.float32)

    # ------------------------------------------------------------------
    # Fit regularized binary IsPokemonGate on diverse positive & negative embeddings
    # ------------------------------------------------------------------
    print("[v2] Collecting positive & negative embeddings for IsPokemonGate calibration...", flush=True)
    pos_embs_list: List[np.ndarray] = []
    # Sample 180 diverse Pokémon artworks (original + augmented rotated/blurred/dimmed)
    # so the gate learns domain robustness rather than overfitting to flat white backgrounds!
    with_img = [x for x in labels if x["has_image_prototype"]]
    sample_forms = with_img[:: max(1, len(with_img) // 180)][:180]
    raw_pos_imgs: List[Image.Image] = []
    for item in sample_forms:
        p = Path(f"data/images/{item['form_id']}_{item['form_name']}.png")
        if p.exists():
            with Image.open(p) as im:
                im.load()
                raw_pos_imgs.append(im.copy())

    for start in range(0, len(raw_pos_imgs), 32):
        pos_embs_list.append(enc.encode_images_batch(raw_pos_imgs[start : start + 32]))

    # Add augmented versions of a subset (simulating camera photos: blur, dim, slight rotation)
    aug_imgs: List[Image.Image] = []
    for im in raw_pos_imgs[::3]:
        rgb = im.convert("RGB")
        aug_imgs.append(rgb.filter(ImageFilter.GaussianBlur(1.5)))
        aug_imgs.append(ImageEnhance.Brightness(rgb).enhance(0.68))
        aug_imgs.append(im.convert("RGBA").rotate(14, expand=True))
    for start in range(0, len(aug_imgs), 32):
        pos_embs_list.append(enc.encode_images_batch(aug_imgs[start : start + 32]))

    # Include the real Pikachu plush photo (positive) and augmented variants
    ss = Image.open(
        "/Users/mintu/.gemini/antigravity/brain/10a4b29e-9c56-4aa1-bd78-fb4c0608cf3e/.user_uploaded/media_1798182512141_f01ab1e9.jpg"
    )
    sw, sh = ss.size
    plush = ss.crop((int(sw * 0.235), int(sh * 0.295), int(sw * 0.465), int(sh * 0.72)))
    plush_batch = [
        plush,
        plush.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        plush.filter(ImageFilter.GaussianBlur(1.8)),
        ImageEnhance.Brightness(plush).enhance(0.65),
        ImageEnhance.Brightness(plush).enhance(1.18),
    ]
    # Upweight plush-style real photos slightly so 3D toys generalize cleanly
    plush_vecs = enc.encode_images_batch(plush_batch)
    for _ in range(10):
        pos_embs_list.append(plush_vecs)

    X_pos_emb = np.vstack(pos_embs_list)

    # Negatives:
    # 1) Real-world non-Pokémon photos from picsum.photos (diverse objects/scenes/animals)
    # 2) Hard competing-franchise lookalikes (text-vector domain + Anubis image)
    # 3) Synthetic solids, gradients, noise, drawn objects, UI screenshots
    neg_imgs: List[Image.Image] = []
    rng = np.random.default_rng(42)
    for color in [(190, 40, 40), (30, 80, 170), (240, 240, 240), (25, 25, 25), (40, 160, 70)]:
        neg_imgs.append(Image.new("RGB", (256, 256), color))
    neg_imgs.append(Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8)))
    neg_imgs.append(Image.fromarray(np.tile(np.linspace(0, 255, 256, dtype=np.uint8)[None, :, None], (256, 1, 3))))

    mug = Image.new("RGB", (300, 300), (235, 230, 220))
    d = ImageDraw.Draw(mug)
    d.rectangle([90, 100, 210, 240], fill=(120, 70, 50), outline=(60, 35, 25), width=4)
    d.arc([195, 125, 245, 200], -90, 90, fill=(120, 70, 50), width=10)
    neg_imgs.append(mug)

    ui1 = Image.open(
        "/Users/mintu/.gemini/antigravity/brain/10a4b29e-9c56-4aa1-bd78-fb4c0608cf3e/.user_uploaded/media_1798181121408_3f95b81c.png"
    )
    ui2 = Image.open(
        "/Users/mintu/.gemini/antigravity/brain/10a4b29e-9c56-4aa1-bd78-fb4c0608cf3e/.user_uploaded/media_1798182044232_096e7552.jpg"
    )
    neg_imgs.extend([ui1, ui2])

    # Diverse real photos
    photo_seeds = [
        "coffee", "dog", "cat", "car", "mountain", "pizza", "robot", "dragon",
        "fox", "anime", "tree", "ocean", "house", "chair", "shoe", "bird",
        "flower", "book", "guitar", "clock", "tiger", "bear", "wolf", "toy",
    ]
    for seed in photo_seeds:
        try:
            r = requests.get(f"https://picsum.photos/seed/{seed}/320/320", timeout=8)
            if r.status_code == 200:
                neg_imgs.append(Image.open(BytesIO(r.content)).convert("RGB"))
        except Exception:
            pass

    neg_embs_list: List[np.ndarray] = []
    for start in range(0, len(neg_imgs), 32):
        neg_embs_list.append(enc.encode_images_batch(neg_imgs[start : start + 32]))

    # Hard negative creature (Palworld Anubis + flip/crop/brightness variants)
    anubis = Image.open(
        "/Users/mintu/.gemini/antigravity/brain/10a4b29e-9c56-4aa1-bd78-fb4c0608cf3e/.user_uploaded/media_1798187789757_b9f141c2.webp"
    )
    anubis_variants = [
        anubis,
        anubis.crop((180, 20, 620, 480)),
        anubis.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        anubis.crop((180, 20, 620, 480)).transpose(Image.Transpose.FLIP_LEFT_RIGHT),
        ImageEnhance.Brightness(anubis.convert("RGB")).enhance(0.75),
    ]
    anubis_vecs = enc.encode_images_batch(anubis_variants)
    # Upweight hard lookalikes so the decision boundary learns strict creature discrimination
    for _ in range(15):
        neg_embs_list.append(anubis_vecs)

    # Also synthesize hard-negative *feature vectors* simulating unseen lookalike creatures
    # from ANY other game/world (high visual similarity blend=52..61, weak/negative Δt=-4..+2.5)
    X_pos_f = _extract_gate_features(X_pos_emb, W_blend, W_pos_txt, W_neg_txt, W_pos_univ, scale, bias)
    X_neg_real_f = _extract_gate_features(np.vstack(neg_embs_list), W_blend, W_pos_txt, W_neg_txt, W_pos_univ, scale, bias)

    syn_n = 120
    syn_blend = rng.uniform(44.0, 62.0, size=syn_n)
    syn_ptxt = rng.uniform(-6.0, 1.0, size=syn_n)
    syn_ntxt = syn_ptxt - rng.uniform(-5.0, 2.2, size=syn_n)
    syn_puniv = syn_ntxt + rng.uniform(-6.0, 0.5, size=syn_n)
    X_neg_syn_f = np.stack(
        [syn_blend, syn_ptxt, syn_ntxt, syn_puniv, syn_ptxt - syn_ntxt, syn_puniv - syn_ntxt],
        axis=1,
    ).astype(np.float32)

    X_all = np.vstack([X_pos_f, X_neg_real_f, X_neg_syn_f])
    y_all = np.concatenate(
        [np.ones(len(X_pos_f), dtype=np.int32), np.zeros(len(X_neg_real_f) + len(X_neg_syn_f), dtype=np.int32)]
    )

    clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
    clf.fit(X_all, y_all)
    gate_w = clf.coef_[0].astype(np.float32)
    gate_b = float(clf.intercept_[0])
    train_acc = float(clf.score(X_all, y_all))
    print(f"[v2] IsPokemonGate trained! acc={train_acc*100:.2f}% | w={np.round(gate_w, 3)} | b={gate_b:.3f}", flush=True)

    # Save compact safetensors/pt heads (includes gate + negative bank!)
    save_file(
        {
            "weight": torch.from_numpy(W_blend),
            "pos_txt_weight": torch.from_numpy(W_pos_txt),
            "neg_txt_weight": torch.from_numpy(W_neg_txt),
            "pos_univ_weight": torch.from_numpy(W_pos_univ),
            "gate_weight": torch.from_numpy(gate_w),
            "gate_bias": torch.tensor(gate_b, dtype=torch.float32),
            "logit_scale": torch.tensor(scale, dtype=torch.float32),
            "logit_bias": torch.tensor(bias, dtype=torch.float32),
        },
        str(EXPORT_DIR / "pokemon_head.safetensors"),
    )

    # Export end-to-end FP32 temp -> dynamic INT8 final single-file ONNX
    vision_cpu = enc.model.vision_model.to(device="cpu", dtype=torch.float32).eval()
    model_v2 = PokemonV2EndToEndONNX(
        vision_model=vision_cpu,
        W_blend=torch.from_numpy(W_blend),
        W_pos_txt=torch.from_numpy(W_pos_txt),
        W_neg_txt=torch.from_numpy(W_neg_txt),
        W_pos_univ=torch.from_numpy(W_pos_univ),
        scale=scale,
        bias=bias,
        gate_weight=torch.from_numpy(gate_w),
        gate_bias=gate_b,
    ).eval()

    torch.save(model_v2.state_dict() if False else {
        "weight": torch.from_numpy(W_blend),
        "pos_txt_weight": torch.from_numpy(W_pos_txt),
        "neg_txt_weight": torch.from_numpy(W_neg_txt),
        "pos_univ_weight": torch.from_numpy(W_pos_univ),
        "gate_weight": torch.from_numpy(gate_w),
        "gate_bias": torch.tensor(gate_b, dtype=torch.float32),
        "logit_scale": torch.tensor(scale, dtype=torch.float32),
        "logit_bias": torch.tensor(bias, dtype=torch.float32),
    }, str(EXPORT_DIR / "pokemon_head.pt"))

    tmp_fp32 = Path("/tmp/pokemon_v2_fp32.onnx")
    out_int8 = EXPORT_DIR / "pokemon_detector.onnx"
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)

    print("[v2] Exporting end-to-end ONNX (logits, probs, is_pokemon_prob)...", flush=True)
    with torch.inference_mode():
        torch.onnx.export(
            model_v2,
            dummy,
            str(tmp_fp32),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["logits", "probs", "is_pokemon_prob"],
            dynamic_axes={
                "pixel_values": {0: "batch_size"},
                "logits": {0: "batch_size"},
                "probs": {0: "batch_size"},
                "is_pokemon_prob": {0: "batch_size"},
            },
            dynamo=False,
        )

    print("[v2] Quantizing to compact INT8...", flush=True)
    quantize_dynamic(
        model_input=str(tmp_fp32),
        model_output=str(out_int8),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    tmp_fp32.unlink(missing_ok=True)
    size_mb = out_int8.stat().st_size / (1024 * 1024)
    print(f"[v2] Saved INT8 ONNX: {out_int8} ({size_mb:.1f} MB)", flush=True)

    # Save updated config.json
    cfg = json.loads((EXPORT_DIR / "config.json").read_text(encoding="utf-8"))
    cfg["version"] = "2.0.0"
    cfg["onnx_size_mb"] = round(size_mb, 1)
    cfg["outputs"] = ["logits", "probs", "is_pokemon_prob"]
    cfg["num_negative_prompts"] = len(NEG_PROMPTS)
    cfg["rejection_thresholds"] = {
        "min_is_pokemon_prob": 0.5,
        "min_logit": 62.0,
        "min_confidence_percent": 50.0,
        "high_confidence_logit": 72.0,
    }
    (EXPORT_DIR / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("[v2] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()

