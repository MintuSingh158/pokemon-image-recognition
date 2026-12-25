"""Build SigLIP semantic image & text FAISS indices for all saved Pokémon forms.

Leaves data/pokedex.db and data/pokedex.index (DINOv2) completely intact!
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
from typing import List

import numpy as np
from PIL import Image
import faiss

from database import PokedexDatabase
from hybrid_encoder import (
    SIGLIP_DIM,
    SIGLIP_IMG_IDS_PATH,
    SIGLIP_IMG_INDEX_PATH,
    SIGLIP_META_PATH,
    SIGLIP_MODEL_NAME,
    SIGLIP_TXT_IDS_PATH,
    SIGLIP_TXT_INDEX_PATH,
    _atomic_write_index,
    _atomic_write_json,
    build_form_prompts,
    get_siglip_encoder,
)


def main(img_batch_size: int = 32, txt_batch_size: int = 64) -> None:
    t0 = time.perf_counter()
    db = PokedexDatabase()
    forms = db.get_all_forms()
    print(f"[siglip-build] Found {len(forms)} forms in data/pokedex.db", flush=True)

    print(f"[siglip-build] Loading {SIGLIP_MODEL_NAME}...", flush=True)
    enc = get_siglip_encoder()
    print(f"[siglip-build] Ready on {enc.device_label} (scale={enc.logit_scale:.2f}, bias={enc.logit_bias:.2f})", flush=True)

    # 1. Build multi-prompt text index for ALL forms (zero-shot plush/photo/card/art recognition)
    t_txt = time.perf_counter()
    txt_index = faiss.IndexFlatIP(SIGLIP_DIM)
    txt_ids: List[int] = []

    all_prompts: List[str] = []
    prompt_counts: List[int] = []
    for form in forms:
        prompts = build_form_prompts(form)
        all_prompts.extend(prompts)
        prompt_counts.append(len(prompts))
        txt_ids.append(int(form["form_id"]))

    print(f"[siglip-build] Encoding {len(all_prompts)} text prompts for {len(forms)} forms...", flush=True)
    raw_txt_vecs: List[np.ndarray] = []
    for start in range(0, len(all_prompts), txt_batch_size):
        chunk = all_prompts[start : start + txt_batch_size]
        raw_txt_vecs.append(enc.encode_texts_batch(chunk))
        done = min(start + txt_batch_size, len(all_prompts))
        if done % 640 == 0 or done == len(all_prompts):
            print(f"  text prompts: {done}/{len(all_prompts)}", flush=True)

    stacked_txt = np.vstack(raw_txt_vecs)
    avg_txt_vecs: List[np.ndarray] = []
    cursor = 0
    for count in prompt_counts:
        group = stacked_txt[cursor : cursor + count]
        mean_vec = group.mean(axis=0, keepdims=True)
        mean_vec = np.ascontiguousarray(mean_vec, dtype=np.float32)
        faiss.normalize_L2(mean_vec)
        avg_txt_vecs.append(mean_vec)
        cursor += count

    txt_matrix = np.ascontiguousarray(np.vstack(avg_txt_vecs), dtype=np.float32)
    txt_index.add(txt_matrix)
    _atomic_write_index(txt_index, SIGLIP_TXT_INDEX_PATH)
    _atomic_write_json(txt_ids, SIGLIP_TXT_IDS_PATH)
    print(f"[siglip-build] Saved text index ({txt_index.ntotal} forms) in {time.perf_counter() - t_txt:.1f}s", flush=True)

    # 2. Build SigLIP semantic image index for all downloaded local PNGs
    t_img = time.perf_counter()
    img_index = faiss.IndexFlatIP(SIGLIP_DIM)
    img_ids: List[int] = []
    img_entries = []
    for form in forms:
        p = db.resolve_local_image(form.get("local_image_path"))
        if p and p.exists():
            img_entries.append((int(form["form_id"]), p))

    print(f"[siglip-build] Encoding {len(img_entries)} local PNG images...", flush=True)
    batch_imgs: List[Image.Image] = []
    batch_fids: List[int] = []
    processed = 0

    for fid, path in img_entries:
        try:
            with Image.open(path) as im:
                im.load()
                batch_imgs.append(im.copy())
                batch_fids.append(fid)
        except Exception as exc:
            print(f"  ! skipped {path.name}: {exc}", flush=True)
            continue

        if len(batch_imgs) >= img_batch_size:
            vecs = enc.encode_images_batch(batch_imgs)
            img_index.add(vecs)
            img_ids.extend(batch_fids)
            processed += len(batch_imgs)
            batch_imgs.clear()
            batch_fids.clear()
            if processed % 160 == 0 or processed == len(img_entries):
                print(f"  images: {processed}/{len(img_entries)}", flush=True)

    if batch_imgs:
        vecs = enc.encode_images_batch(batch_imgs)
        img_index.add(vecs)
        img_ids.extend(batch_fids)
        processed += len(batch_imgs)

    _atomic_write_index(img_index, SIGLIP_IMG_INDEX_PATH)
    _atomic_write_json(img_ids, SIGLIP_IMG_IDS_PATH)
    _atomic_write_json(
        {
            "model_name": SIGLIP_MODEL_NAME,
            "dim": SIGLIP_DIM,
            "logit_scale": enc.logit_scale,
            "logit_bias": enc.logit_bias,
            "num_text_forms": int(txt_index.ntotal),
            "num_images": int(img_index.ntotal),
        },
        SIGLIP_META_PATH,
    )
    print(f"[siglip-build] Saved image index ({img_index.ntotal} images) in {time.perf_counter() - t_img:.1f}s", flush=True)
    print(f"[siglip-build] ALL DONE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
