# Evolution-Tree Pokédex Database & Visual Model Builder

> ### **[Try the Live Demo →](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo)**
> [![Open Live Demo](https://img.shields.io/badge/Try%20Live%20Demo-Open%20Hugging%20Face%20Space-FFD21E?style=for-the-badge&logo=huggingface&logoColor=1F1C18)](https://huggingface.co/spaces/mintucode/pokemon-image-recognition-demo)
> [![Model Repo](https://img.shields.io/badge/Model-mintucode%2Fpokemon--image--recognition-B85223?style=for-the-badge)](https://huggingface.co/mintucode/pokemon-image-recognition)
>
> Upload any Pokémon artwork, card, plush toy, or photo directly in your browser — **no login, no server upload, automatic non-Pokémon rejection**.

A high-performance Streamlit dashboard that enrolls an entire Pokémon evolution family and all regional/alternate forms from a **single uploaded image**, indexes 3 smart DINOv2 visual crops into **FAISS**, and stores normalized metadata in **SQLite (WAL mode)**.

## Key Features

- **1-Image Family Enrollment** — Upload 1 image (e.g., `pichu.png`), fetch its complete evolution chain in parallel (`ThreadPoolExecutor` + pooled `requests.Session`) in under ~1.5 seconds, and save stats, types, abilities, region, flavor text, and evolution triggers for the entire family.
- **3-View Multi-Crop Visual Indexing** — Uses `facebook/dinov2-small` (384-d L2-normalized `[CLS]` vectors, FP16 on CUDA/MPS, `torch.inference_mode()` on all devices) with automatic RGBA-to-`#F5F5F5` compositing and 3 views per image:
  1. `full_crop` — tight bounding-box crop with 5% padding
  2. `mirror_flip` — horizontal flip for left/right pose invariance
  3. `upper_focus` — top 65% crop for occluded card/hand resilience
- **Evolution Tree & Bulk Auto-Matcher** — View connected evolution stages (`Stage 1 ──[Trigger]──▶ Stage 2 ──[Trigger]──▶ Stage 3`), upload directly onto individual awaiting slots, use **1-Click PokéAPI Official Art**, or drop **20+ images at once** to auto-match filenames against pre-filled SQLite forms.
- **Safe Atomic Storage Sync** — Normalizes data across `evolution_chains`, `species`, `pokemon_forms`, and `embeddings` in `data/pokedex.db` (WAL mode) and atomically writes `data/pokedex.index` (`faiss.IndexFlatIP`). Resetting or deleting a form cleanly rebuilds FAISS so IDs never drift.
- **Visual Recognition Test Box** — Test screen artwork or card photos against FAISS to inspect top-match confidence (`0–100%`), matched crop view, runner-ups, and the matched Pokémon's full evolution family.

## Project Structure

```text
pokemon-data-fill/
├── api_client.py        # Parallel PokéAPI v2 family & alternate-form crawler
├── vision_encoder.py    # Singleton DINOv2-small encoder + 3-view crop augmentation
├── database.py          # Synchronized SQLite (WAL) + FAISS IndexFlatIP store
├── app.py               # Cream editorial Evolution-Tree Streamlit dashboard
├── auto_populate_agent.py # Autonomous full-Pokédex crawler, image fetcher & indexer
├── hybrid_encoder.py    # SigLIP (semantic) + DINOv2 (visual) hybrid matcher
├── build_hybrid_index.py # Builds SigLIP image & text FAISS indices for all forms
├── tree_canvas.py       # Interactive pan-and-zoom SVG evolution tree canvas
├── requirements.txt     # Compatible Python dependencies
├── README.md            # Setup & usage guide
└── data/                # Auto-created on startup
    ├── pokedex.db       # SQLite relational database
    ├── pokedex.index    # FAISS exact cosine similarity index
    └── images/          # Stored local PNG images
```

## Installation

Python **3.10–3.12** is recommended for pre-built `torch` and `faiss-cpu` wheels.

### Option A: Using `uv` (recommended)

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Option B: Using `pip`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`.

## Running the Dashboard

```bash
streamlit run app.py
```

The first time you index an image, `transformers` downloads `facebook/dinov2-small` (~88 MB) and caches it locally. Subsequent runs start instantaneously.

## Autonomous Auto-Populate Agent

To automatically discover **every** Pokémon evolution chain, species, and alternate/regional form from PokéAPI v2, download all official artwork images, and index 3-view DINOv2 embeddings with zero manual uploads:

```bash
# Print the full evolution & forms tree for any family (e.g., Pichu → Pikachu → Raichu)
python auto_populate_agent.py --print-tree pichu

# Populate specific families first
python auto_populate_agent.py --families pichu,eevee

# Populate the ENTIRE Pokédex autonomously (resumable; Ctrl+C saves safely)
python auto_populate_agent.py

# Fast metadata + PNG download only (skip DINOv2 encoding for now)
python auto_populate_agent.py --no-encode
```

Re-running `python auto_populate_agent.py` skips already-indexed forms automatically so you can resume anytime. Pass `--force` to re-download and re-index everything.

## Exported Standalone Model (Hugging Face)

A downloadable, end-to-end ONNX & safetensors model covering **all 1,025 Pokémon species and 1,351 forms** is published at:
**[mintucode/pokemon-image-recognition](https://huggingface.co/mintucode/pokemon-image-recognition)**

To regenerate the bundle locally (`export/pokemon-image-recognition/`):

```bash
python export_model.py
```

Includes `pokemon_detector.onnx` (97.6 MB INT8 quantized), `pokemon_head.safetensors` (~4 MB), minified `labels.json` (764 KB), auto-downloading `predict.py`, a FastAPI service template (`examples/api_server.py`), and a client-side JS module (`examples/web_detector.js`).

## Workflow Guide

### Tab 1: Enroll & Crawl Family Tree
1. Upload a Pokémon image (`png`, `jpg`, `jpeg`, `webp`). The name/ID input auto-populates from the filename.
2. Click **Fetch Full Evolution Family & Forms** to crawl the entire chain and all varieties (e.g., Pichu → Pikachu + all Pikachu forms → Raichu + Alolan Raichu).
3. Inspect the 3 auto-generated crop previews (`Full Crop`, `Mirror Flip`, `Upper Focus`), stats, and collapsible family preview.
4. Click **Save All Family Metadata & Index Uploaded Image**. The uploaded Pokémon is marked **Indexed (3 Vectors)** and every sibling/evolution form is saved as **Awaiting Image (Details Pre-Filled)**.

### Tab 2: Evolution Tree & Bulk Image Manager
- **Bulk Filename Auto-Matcher** — Drop 20+ images at once (e.g., `pikachu.png`, `026_raichu-alola.jpg`, `alolan-raichu.webp`, `25.png`). The matcher strips numbers/separators, maps regional prefixes, previews every match, and batch-indexes them all.
- **Evolution Tree View** — Select any saved family, optionally toggle **Show Only Forms Awaiting Image**, drop images directly onto awaiting cards, click **1-Click Use PokéAPI Official Art**, add extra angles to indexed forms, or reset any form cleanly.
- **Visual Recognition Test Box** — Drop any test photo to verify FAISS retrieval accuracy, confidence score (`0–100%`), matched view label, and full family metadata.
- **Sidebar Exports** — Monitor coverage metrics and download `data/pokedex.db` or `data/pokedex.index` at any time.
