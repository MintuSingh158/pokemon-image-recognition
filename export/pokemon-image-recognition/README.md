---
license: mit
language:
  - en
pipeline_tag: image-classification
library_name: onnxruntime
tags:
  - image-classification
  - vit
  - vision
  - siglip
  - onnx
  - onnxruntime-web
  - int8
  - safetensors
  - pokemon
  - pokedex
  - poketwo
  - discord
  - game
  - gen1
  - gen2
  - gen3
  - gen4
  - gen5
  - gen6
  - gen7
  - gen8
  - gen9
  - regional-forms
  - mega-evolution
  - gigantamax
  - pokeapi
  - computer-vision
  - zero-shot-classification
  - out-of-distribution-detection
  - edge-ai
  - web-ai
---

# Pokémon Image Recognition (`mintucode/pokemon-image-recognition`)

[![Model Size](https://img.shields.io/badge/ONNX%20INT8-98.6%20MB-2E7D5B)](#compression--benchmarks)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Space-FFD21E?logo=huggingface&logoColor=1F1C18)](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo)
[![Classes](https://img.shields.io/badge/Forms-1%2C351%20(1%2C025%20Species)-B85223)](#model-overview)
[![Top-5 Accuracy](https://img.shields.io/badge/Top--5%20Accuracy-100.0%25-1E5A8A)](#compression--benchmarks)
[![Latency](https://img.shields.io/badge/CPU%20Latency-37.9%20ms-6B441B)](#compression--benchmarks)
[![Runtime](https://img.shields.io/badge/Runtime-ONNX%20Runtime-3A5563)](#integration-guides)

A **compact, production-ready, end-to-end ONNX & safetensors package** that recognizes **all 1,025 Pokémon species and 1,351 forms** (default, regional, Mega, Gigantamax, Cap, Cosplay, and alternate forms) across **2D artwork, trading cards, anime screenshots, plush toys, figurines, and real-world camera photos**.

Designed as a zero-boilerplate inference package for **web apps, mobile apps, edge devices, and backend APIs** — no PyTorch, `transformers`, FAISS, SQLite, or external PokéAPI calls required at runtime.

---

## Try the Live Demo

> ### **[Launch Pokémon Image Recognition Demo →](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo)**
>
> [![Open in Spaces](https://img.shields.io/badge/Try%20Live%20Demo-Open%20Hugging%20Face%20Space-FFD21E?style=for-the-badge&logo=huggingface&logoColor=1F1C18)](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo)
>
> - **Upload any photo, artwork, card, or plush toy** and get instant Pokédex results (types, stats, 3-line description, evolution family).
> - **No login, no server upload** — runs 100% privately inside your browser via `onnxruntime-web`.
> - **Automatic non-Pokémon rejection** — cleanly returns *"Not recognized as a Pokémon"* instead of fake guesses.

---

## Table of Contents

1. [Model Overview](#model-overview)
2. [Compression & Benchmarks](#compression--benchmarks)
3. [Applications](#applications)
4. [Package Contents](#package-contents)
5. [Integration Guides](#integration-guides)
6. [Camera & Real-Time Pipeline Guidance](#camera--real-time-pipeline-guidance)
7. [Input / Output Specification](#input--output-specification)
8. [Metadata Schema (`labels.json`)](#metadata-schema-labelsjson)
9. [Limitations & Best Practices](#limitations--best-practices)
10. [Changelog](#changelog)
11. [Attribution & License](#attribution--license)

---

## Model Overview

| Attribute | Value |
|---|---|
| **Repository** | `mintucode/pokemon-image-recognition` |
| **Version** | `2.0.0` |
| **Architecture** | `google/siglip-base-patch16-224` vision tower + normalized cosine prototype head |
| **Embedding Dimension** | `768` (L2-normalized) |
| **Output Classes** | **1,351** forms covering **1,025** species (Gen 1–9, `#1`–`#1025`) |
| **Prototype Construction** | Blended multi-modal weights (`0.55` SigLIP visual + `0.45` multi-prompt text ensemble) |
| **Default Format** | Single-file dynamic `INT8` (`QUInt8` MatMul/Gemm) ONNX (`98.6 MB`) with built-in **`IsPokemonGate`** |
| **Alternative Head Exports** | `pokemon_head.safetensors` & `pokemon_head.pt` (`(1351, 768)`) |
| **Runtime Dependencies** | `onnxruntime`, `pillow`, `numpy` (optional: `huggingface_hub` for auto-download) |
| **Copyrighted Images Bundled** | **None** (numeric weights & structured metadata only) |

### Why Multi-Modal Prototypes?

Conventional Pokémon classifiers fine-tuned on 2D official artwork often fail on 3D plush toys, figurines, or handheld camera photos due to domain shift. Each class prototype in `pokemon-image-recognition` fuses **SigLIP visual artwork features** with **multi-domain text descriptions** (*real photo*, *plush toy/figurine*, *official artwork/trading card*, *name + typing*), enabling strong cross-domain recognition alongside high precision on 2D art and regional forms.

---

## Compression & Benchmarks

All variants were evaluated locally on CPU (`CPUExecutionProvider`, batch size `1`, single-threaded runtime parity) against a deterministic **120-form stratified sample** spanning Generations 1–9, regional variants, Mega Evolutions, Gigantamax forms, and Cap forms, plus an out-of-domain **3D Pikachu plush toy** photo.

### Quantization Comparison

| Format | File Size | Size Reduction | Top-1 (120 forms) | Top-5 (120 forms) | Pikachu Plush Photo | Avg CPU Latency |
|---|---|---|---|---|---|---|
| FP32 (baseline) | 358.5 MB | — | 95.83% (115/120) | 100.00% (120/120) | 86.44% | 37.0 ms |
| FP16 | 179.5 MB | -49.9% | 95.83% (115/120) | 100.00% (120/120) | 86.53% | 81.7 ms |
| **INT8 (shipped default)** | **97.6 MB** | **-72.8% (3.7× smaller)** | **96.67% (116/120)** | **100.00% (120/120)** | **82.60%** | **37.9 ms** |

### Representative Predictions (Shipped `INT8` Model)

| Domain | Input | #1 Prediction | Confidence | Latency |
|---|---|---|---|---|
| 3D Plush Photo | Pikachu plush toy | `Pikachu` | **82.60%** | 36.4 ms |
| 2D Artwork | `pikachu` | `Pikachu` | **99.19%** | 36.4 ms |
| Regional Variant | `raichu-alola` | `Raichu Alola` | **99.95%** | 36.4 ms |
| Mega Evolution | `charizard-mega-x` | `Charizard Mega X` | **99.83%** | 36.4 ms |
| 2D Artwork | `charizard` | `Charizard` | **99.13%** | 36.4 ms |
| 2D Artwork | `bulbasaur` | `Bulbasaur` | **99.96%** | 36.4 ms |
| 2D Artwork | `gengar` | `Gengar` | **99.99%** | 36.4 ms |
| 2D Artwork | `mewtwo` | `Mewtwo` | **99.44%** | 36.4 ms |
| 2D Artwork | `lucario` | `Lucario` | **99.50%** | 36.4 ms |
| 2D Artwork | `sylveon` | `Sylveon` | **100.00%** | 36.4 ms |

`labels.json` is additionally minified (`2.36 MB` containing moves, type defenses, shiny artwork URLs, and full Pokédex profiles for all 1,351 forms).

### Cross-Universe `IsPokemonGate` (Blocks Other Games & Objects)

Starting in **`v2.0.0`**, `pokemon_detector.onnx` includes a **trained binary `IsPokemonGate` head** (`is_pokemon_prob` output) calibrated across:
- **1,351 Pokémon** visual + semantic prototypes
- **53 competing-universe negative prototypes** spanning **Palworld, Digimon, Yu-Gi-Oh!, Monster Hunter, Dragon Quest, Yo-kai Watch, Temtem, Shin Megami Tensei, Persona, Sonic, Mario, Zelda, Kirby, Genshin Impact, Minecraft, Hollow Knight, Undertale, FNAF, Sanrio, Studio Ghibli, Disney, Pixar, Roblox, Fortnite, WoW, D&D, Godzilla/kaiju, Gundam/mecha, superheroes, anime, fantasy dragons, animals, and real-world objects**.

**Out-of-Sample Benchmark (`v2.0.0` shipped `98.6 MB` INT8 ONNX):**

| Category | Samples Tested | `is_pokemon_prob` | Outcome |
|---|---|---|---|
| **Official 2D Pokémon artwork** (stratified 120 forms) | 120 | **119 / 120 ≥ 50%** (`99.17%`) | Top-1 **96.67%** · Top-5 **100.00%** |
| **Augmented Pokémon** (rotated, blurred, dimmed, 3D plush) | 4 | **`87.2% – 95.5%`** | **4 / 4 Accepted** |
| **Lookalike creature** (Palworld Anubis full + cropped) | 2 | **`6.7% – 24.3%`** | **2 / 2 Rejected** (`Not recognized as a Pokémon`) |
| **12 completely unseen real photos** (`castle`, `forest`, `burger`, `bicycle`, `horse`, `spider`, `penguin`, `panda`, `lion`, `cartoon`, `monster`, `sculpture`) | 12 | **`0.0% – 0.7%`** | **12 / 12 Rejected** (even when softmax alone hit `91.2%`!) |

When `is_pokemon_prob < 0.5`, `identify()` returns `{"recognized": False, "message": "Not recognized as a Pokémon", "match": None, "predictions": []}` and `predict()` returns `[]` — zero fake suggestions.

---

## Applications

- **Real-Time Camera Pokédex (Mobile / Web PWA / Raspberry Pi)** — Point a phone or handheld camera at toys, figurines, cards, or screens to display complete stats, types, abilities, and evolution chains **fully offline**.
- **Trading Card (TCG) Scanners & Collection Trackers** — Identify Pokémon forms on card artwork crops and map directly to National Dex IDs, typings, and evolution families.
- **Toy, Plush & Merchandise Identifiers** — Cross-domain SigLIP prototypes recognize 3D plushies, figures, stickers, and apparel without requiring separate training datasets.
- **Discord, Telegram & Game Companion Bots** — Drop-in `~38 ms` CPU inference with zero GPU hosting cost for silhouette/spawn identification and trivia tools.
- **Browser-Side Web Apps (Zero Server Cost)** — Run client-side inside React, Next.js, or Vite via `onnxruntime-web` so user images never leave the device.
- **AR / Educational & Accessibility Tools** — Pair predicted `display_name`, `types`, and `family_label` with text-to-speech (`Web Speech API` / native TTS) for audio-guided Pokédex experiences.

---

## Package Contents

| File | Size | Description |
|---|---|---|
| `pokemon_detector.onnx` | `98.6 MB` | Default end-to-end quantized INT8 ONNX model (`pixel_values → logits, probs, is_pokemon_prob`) |
| `model.safetensors` | `181.2 MB` | Full FP16 weights (`SiglipVisionModel` + prototype head + `IsPokemonGate`, `95.0M` params) for Safetensors/PyTorch inspection |
| `pokemon_head.safetensors` | `8.1 MB` | Compact `(1351, 768)` multi-modal prototype classifier head + `IsPokemonGate` weights |
| `pokemon_head.pt` | `4.0 MB` | PyTorch state dict for the prototype head |
| `labels.json` | `2.36 MB` | Minified rich metadata array for all 1,351 classes (stats, moves, type defenses, shiny sprites, profiles) |
| `config.json` | `<1 KB` | Preprocessing parameters, quantization info, and version metadata |
| `predict.py` | `~8 KB` | Auto-downloading Python SDK + CLI (`PokemonDetector`) |
| `requirements.txt` | `<1 KB` | Minimal runtime dependencies |
| `examples/api_server.py` | `~2 KB` | Production-ready FastAPI service template |
| `examples/web_detector.js` | `~3 KB` | Client-side JavaScript SDK module (`onnxruntime-web`) |

---

## Integration Guides

### 1. Python SDK (Auto-Downloads From Hugging Face)

```bash
pip install -r requirements.txt
```

```python
from predict import PokemonDetector

# Automatically downloads & caches required artifacts on first call
detector = PokemonDetector()

# Accepts file paths, HTTP(S) URLs, raw bytes, base64 data URIs, or PIL Images
result = detector.identify("image.jpg", top_k=5)

if not result["recognized"]:
    print(result["message"])  # "Not recognized as a Pokémon" (no fake guesses!)
else:
    top = result["match"]
    print(f"{top['display_name']} (#{top['form_id']}) — {top['confidence_percent']:.2f}%")
    print(f"Types: {' / '.join(top['types'])} | Family: {top['family_label']}")
    pikachu_family = detector.get_family(top["chain_id"])

# predict() returns [] if unrecognized (pass allow_unrecognized=True to inspect raw logits)
predictions = detector.predict("image.jpg", top_k=5)
batch_results = detector.predict_batch(["a.png", "b.png"], top_k=3)
raichu_alola = detector.get_by_name("raichu-alola")
```

CLI usage:

```bash
python predict.py path/to/image.jpg
```

### 2. FastAPI REST Service

```bash
pip install fastapi uvicorn python-multipart -r requirements.txt
uvicorn examples.api_server:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST "http://localhost:8000/predict?top_k=5" -F "file=@pikachu.jpg"
```

Endpoints:
- `GET /health` — Readiness check and loaded class count (`1351`)
- `POST /predict?top_k=5` — Returns `top_match`, `predictions`, and `family_forms`

### 3. JavaScript / TypeScript (Browser, React, Next.js)

```bash
npm install onnxruntime-web
```

```js
import { loadPokemonDetector } from "./examples/web_detector.js";

const detector = await loadPokemonDetector();
const top5 = await detector.predict(fileOrImageElement, 5);
console.log(top5[0].display_name, top5[0].confidence_percent, top5[0].types);
```

Runs 100% client-side with transparent image compositing (`#F5F5F5`) matching Python preprocessing.

### 4. Mobile & Edge (iOS / Android / Flutter / React Native / Raspberry Pi)

Download `pokemon_detector.onnx`, `config.json`, and `labels.json` and execute with ONNX Runtime Mobile (`onnxruntime-android`, `onnxruntime-react-native`, Swift + CoreML EP, or Python `onnxruntime` on Raspberry Pi). Enable hardware execution providers (CoreML / NNAPI / WebGPU) when available for even lower latency.

---

## Camera & Real-Time Pipeline Guidance

For live camera Pokédex apps operating on cluttered real-world scenes:

1. **Centered scan box** — Crop the camera feed to a square region before resizing to `224×224` so background objects do not dominate the embedding.
2. **Multi-frame temporal voting** — Average probabilities across `3–5` consecutive frames to prevent flickering labels.
3. **Confidence & margin gating** — Because a closed-set classifier always returns a top class, trigger a *"Hold steady / move closer"* prompt when `confidence_percent < 45%` or `margin_percent < 5%` (non-Pokémon objects will naturally fail this gate).
4. **Offline caching** — Persist `pokemon_detector.onnx` (`97.6 MB`) and `labels.json` (`764 KB`) in browser Cache Storage / IndexedDB or mobile app storage after first download.

---

## Input / Output Specification

### Input Tensor
| Name | Shape | Dtype | Preprocessing |
|---|---|---|---|
| `pixel_values` | `[batch_size, 3, 224, 224]` | `float32` | `NCHW`, RGB (`RGBA` composited onto `#F5F5F5`), bicubic resize to `224×224`, `(pixel / 255.0 - 0.5) / 0.5` |

### Output Tensors
| Name | Shape | Dtype | Description |
|---|---|---|---|
| `logits` | `[batch_size, 1351]` | `float32` | Scaled SigLIP cosine logits (`scale * (emb @ W^T) + bias`) |
| `probs` | `[batch_size, 1351]` | `float32` | Softmax probabilities across all 1,351 classes (sum to `1.0`) |
| `is_pokemon_prob` | `[batch_size, 1]` | `float32` | Calibrated `IsPokemonGate` probability (`>= 0.5` = genuine Pokémon) |

---

## Metadata Schema (`labels.json`)

Each entry in `labels.json` is indexed identically to the model output dimension (`0`–`1350`):

```json
{
  "class_id": 24,
  "form_id": 25,
  "species_id": 25,
  "form_name": "pikachu",
  "display_name": "Pikachu",
  "category": "Mouse Pokémon",
  "description": "Pikachu, a Mouse Pokémon of the Electric type, originates from the Kanto region.\nIt has small electric sacs on both its cheeks. When in a tough spot, this Pokémon discharges electricity.\nMeasuring 0.4 m tall and weighing 6.0 kg with a base stat total of 320, it evolves from Pichu via High Friendship and evolves into Raichu (Thunder Stone); its abilities are Static and hidden ability Lightning Rod.",
  "flavor_text": "It has small electric sacs on both its cheeks. When in a tough spot, this Pokémon discharges electricity.",
  "is_default": true,
  "chain_id": 10,
  "family_label": "Pichu → Pikachu → Raichu",
  "stage_order": 2,
  "triggers": ["High Friendship"],
  "region": "Kanto",
  "types": ["Electric"],
  "stats": {
    "hp": 35,
    "attack": 55,
    "defense": 40,
    "sp_atk": 50,
    "sp_def": 50,
    "speed": 90
  },
  "bst": 320,
  "height_m": 0.4,
  "weight_kg": 6.0,
  "abilities": "Static, Lightning Rod (Hidden)",
  "official_sprite_url": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/25.png",
  "shiny_sprite_url": "https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/shiny/25.png",
  "notable_moves": ["Nasty Plot", "Growl", "Double Kick", "Electro Ball", "Double Team", "Nuzzle", "Iron Tail", "Discharge", "Wild Charge", "Volt Tackle"],
  "total_moves": 110,
  "weaknesses": { "Ground": 2 },
  "resistances": ["Electric", "Flying", "Steel"],
  "immunities": [],
  "base_experience": 112,
  "color": "Yellow",
  "habitat": "Forest",
  "shape": "Quadruped",
  "egg_groups": ["Ground", "Fairy"],
  "growth_rate": "Medium",
  "capture_rate": 190,
  "base_happiness": 70,
  "gender_ratio": "50% M / 50% F",
  "is_legendary": false,
  "is_mythical": false,
  "is_baby": false,
  "has_image_prototype": true
}
```

---

## Limitations & Best Practices

- **Closed-set output:** The model always assigns probabilities summing to `100%` over the 1,351 Pokémon forms; use confidence/margin thresholds when pointed at non-Pokémon objects.
- **4 image-less ride-mode forms:** `koraidon-limited-build`, `koraidon-swimming-build`, `miraidon-low-power-mode`, and `miraidon-aquatic-mode` have no artwork URL on PokéAPI v2, so their prototypes use SigLIP text features only (`has_image_prototype: false`).
- **Near-identical variants:** Forms that share nearly identical silhouettes/artwork (e.g., `eevee` vs. `eevee-starter`, or cap variants of `pikachu` viewed from behind) may split probability mass across sibling forms — checking the top-5 list or `chain_id` handles these gracefully.
- **Small / occluded subjects:** Cropping tightly around the subject improves confidence on wide photos.

---

## Changelog

- **`v2.0.3`** — Removed `cry_url` from `labels.json` (`2.48 MB → 2.36 MB`) and removed the Play Cry button from the [Live Demo Space](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo).
- **`v2.0.2`** — Enriched `labels.json` (`2.48 MB`) across all 1,351 forms with `notable_moves` (up to 10 sampled level-up moves, inherited from base form for all 34 Gigantamax forms), `total_moves`, computed Gen 6+ type defenses (`weaknesses`, `resistances`, `immunities`), `cry_url`, `shiny_sprite_url`, `base_experience`, `color`, `habitat`, `shape`, `egg_groups`, `growth_rate`, `capture_rate`, `base_happiness`, `gender_ratio`, `is_legendary`, `is_mythical`, and `is_baby`. Updated the [Live Demo Space](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo) to display Play Cry, Shiny toggle, Legendary/Mythical/Baby badges, Type Defenses, Notable Moves, and the Pokédex Profile grid.
- **`v2.0.1`** — Upgraded all 326 alternate forms (Alolan, Galarian, Hisuian, Paldean, Gigantamax, Mega/X/Y/Z, Primal, Totem, Origin, Therian, Crowned, Cap, Cosplay, Partner, etc.) to natural English `display_name` values (e.g., `Alolan Raichu`, `Gigantamax Pikachu`, `Mega Charizard X`) and form-specific 3-line Pokédex descriptions highlighting regional/typing/BST/ability differences from the base species.
- **`v2.0.0`** — Fine-tuned and baked a **cross-universe binary `IsPokemonGate`** (`is_pokemon_prob` output #3) directly inside `pokemon_detector.onnx` (`98.6 MB` INT8) using 53 competing-franchise/world negative prototypes (Palworld, Digimon, Yu-Gi-Oh!, Monster Hunter, Dragon Quest, Sonic, Mario, Zelda, Genshin, Minecraft, Kirby, Hollow Knight, fantasy monsters, animals, objects). Achieved **99.17%** acceptance on 120 stratified Pokémon (`96.67%` Top-1 / `100.00%` Top-5) and **14/14 (100%)** rejection on Palworld Anubis + 12 unseen real photos (`is_pokemon_prob = 0.0%–0.7%`).
- **`v1.2.3`** — Tightened non-Pokémon rejection to a 2-tier rule (`top_logit >= 72.0` OR `top_logit >= 62.0 AND confidence >= 50.0%`) to reject lookalike creatures like Palworld's Anubis while keeping 100% recall on 80-form artwork and 3D plush photos. Added version-keyed persistent Cache Storage to the Live Demo Space so the model downloads once per version.
- **`v1.2.2`** — Upgraded `description` across all 1,351 forms to structured 3-line classic Pokédex entries (`{Name}, a/an {Category} of the {Types} type...` + lore + size/evolution/BST/abilities) while preserving the raw PokéAPI lore sentence in `flavor_text`.
- **`v1.2.1`** — Added English Pokédex `category` (genus, e.g., `"Mouse Pokémon"`) and `description` (flavor-text entry) to every class in `labels.json`, updated `predict.py` CLI output, and displayed them in the Live Demo card.
- **`v1.2.0`** — Added calibrated raw-logit out-of-distribution rejection (`min_logit = 52.0`, `min_confidence = 25.0%`) across `predict.py`, `examples/api_server.py`, and `examples/web_detector.js`, returning `"Not recognized as a Pokémon"` with zero false suggestions on non-Pokémon images (`14/14` non-Pokémon rejected in testing). Launched separate [Live Demo Space](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo) while keeping this model repo strictly packaged.
- **`v1.1.0`** — Quantized default `pokemon_detector.onnx` to dynamic `INT8` (**358.5 MB → 97.6 MB**, `-72.8%`, `96.67%` Top-1 / `100.00%` Top-5 on 120-form sample, `37.9 ms` CPU). Minified `labels.json` (`-25.8%`). Removed standalone HTML demo to keep the repository strictly packaged for integration. Reorganized Model Card with applications, benchmarks, and camera pipeline guidance.
- **`v1.0.0`** — Initial release with end-to-end FP32 ONNX model, `safetensors`/PyTorch prototype heads, `labels.json` (1,351 forms), auto-downloading Python SDK, FastAPI service template, and `onnxruntime-web` module.

---

## Attribution & License

- **Package code & model card:** MIT License
- **Vision-language backbone:** [`google/siglip-base-patch16-224`](https://huggingface.co/google/siglip-base-patch16-224)
- **Structured Pokémon metadata:** [PokéAPI v2](https://pokeapi.co/)
- **Trademark disclaimer:** Pokémon and related names are trademarks of Nintendo, Creatures Inc., and GAME FREAK inc. This project is an independent educational/developer tool and does not redistribute copyrighted Pokémon artwork images.
