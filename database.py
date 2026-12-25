"""Synchronized SQLite (WAL) + multi-vector FAISS IndexFlatIP storage layer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

# Guard against macOS duplicate libomp.dylib conflicts and import torch (via vision_encoder) before faiss.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from PIL import Image

from vision_encoder import DINOv2Encoder, EMBEDDING_DIM, composite_onto_neutral_bg
import faiss

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "pokedex.db"
INDEX_PATH = DATA_DIR / "pokedex.index"

REGIONAL_PREFIX_MAP = {
    "alolan": "alola",
    "galarian": "galar",
    "hisuian": "hisui",
    "paldean": "paldea",
    "gigantamax": "gmax",
}


def ensure_data_dirs() -> None:
    """Create data/ and data/images/ directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_token_name(raw_name: str) -> List[str]:
    """Produce prioritized candidate form_name slugs from a raw image filename."""
    stem = Path(raw_name).stem.strip().lower()
    # Replace separators and brackets with spaces
    cleaned = re.sub(r"[_\.\(\)\[\]\{\}]+", " ", stem)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    candidates: List[str] = []

    def _add(val: str) -> None:
        v = re.sub(r"-{2,}", "-", val.strip("-"))
        if v and v not in candidates:
            candidates.append(v)

    # Raw hyphenated stem (e.g. "raichu-alola")
    _add(re.sub(r"[^a-z0-9]+", "-", stem))

    # Strip leading numbers (e.g. "025_pikachu", "0026-raichu-alola")
    no_leading_num = re.sub(r"^[\d\s\-]+", "", cleaned)
    _add(re.sub(r"[^a-z0-9]+", "-", no_leading_num))

    # Strip trailing copy/version numbers (e.g. "pikachu_1", "raichu-alola-2")
    no_edge_nums = re.sub(r"[\s\-]+\d+$", "", no_leading_num)
    _add(re.sub(r"[^a-z0-9]+", "-", no_edge_nums))

    # Strip all standalone numbers and common noise words
    tokens = [
        tok
        for tok in re.split(r"[^a-z0-9]+", cleaned)
        if tok and not tok.isdigit() and tok not in {"img", "image", "card", "scan", "copy", "final"}
    ]
    if tokens:
        _add("-".join(tokens))

        # Handle "alolan raichu" -> "raichu-alola", "gigantamax pikachu" -> "pikachu-gmax"
        if tokens[0] in REGIONAL_PREFIX_MAP and len(tokens) >= 2:
            suffix = REGIONAL_PREFIX_MAP[tokens[0]]
            _add("-".join(tokens[1:] + [suffix]))

        # Handle "mega charizard x" -> "charizard-mega-x"
        if tokens[0] == "mega" and len(tokens) >= 2:
            if tokens[-1] in ("x", "y") and len(tokens) >= 3:
                _add("-".join(tokens[1:-1] + ["mega", tokens[-1]]))
            else:
                _add("-".join(tokens[1:] + ["mega"]))

        # Handle "alola raichu" -> "raichu-alola"
        if tokens[0] in {"alola", "galar", "hisui", "paldea", "gmax"} and len(tokens) >= 2:
            _add("-".join(tokens[1:] + [tokens[0]]))

    return candidates


def _extract_numeric_id_from_filename(raw_name: str) -> Optional[int]:
    """Return numeric ID only if filename is purely digits (e.g., '25.png' or '0172.jpg')."""
    stem = Path(raw_name).stem.strip()
    if stem.isdigit():
        return int(stem)
    return None


def _similarity_to_percent(cosine_score: float) -> float:
    """Convert cosine similarity (-1..1, typically 0..1 for DINOv2) to a clean 0..100% score."""
    return round(max(0.0, min(100.0, float(cosine_score) * 100.0)), 1)


def _atomic_write_index(index: faiss.Index, path: Path) -> None:
    """Persist a FAISS index atomically using a temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".index.tmp")
    faiss.write_index(index, str(tmp_path))
    os.replace(str(tmp_path), str(path))


class PokedexDatabase:
    """Normalized SQLite + FAISS vector store with atomic synchronization."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        index_path: Path = INDEX_PATH,
        images_dir: Path = IMAGES_DIR,
    ) -> None:
        ensure_data_dirs()
        self.db_path = Path(db_path)
        self.index_path = Path(index_path)
        self.images_dir = Path(images_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._index_sig: Optional[Tuple[int, int]] = None

        self.init_db()
        self.index: faiss.IndexFlatIP = self._load_or_create_index()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def init_db(self) -> None:
        """Create the four normalized tables if they do not exist."""
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS evolution_chains (
                    chain_id INTEGER PRIMARY KEY,
                    tree_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS species (
                    species_id INTEGER PRIMARY KEY,
                    chain_id INTEGER NOT NULL,
                    species_name TEXT NOT NULL,
                    stage_order INTEGER NOT NULL,
                    region TEXT,
                    description TEXT,
                    FOREIGN KEY (chain_id) REFERENCES evolution_chains(chain_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS pokemon_forms (
                    form_id INTEGER PRIMARY KEY,
                    species_id INTEGER NOT NULL,
                    form_name TEXT UNIQUE NOT NULL,
                    is_default INTEGER NOT NULL DEFAULT 1,
                    type_1 TEXT,
                    type_2 TEXT,
                    hp INTEGER DEFAULT 0,
                    attack INTEGER DEFAULT 0,
                    defense INTEGER DEFAULT 0,
                    sp_atk INTEGER DEFAULT 0,
                    sp_def INTEGER DEFAULT 0,
                    speed INTEGER DEFAULT 0,
                    height_m REAL DEFAULT 0.0,
                    weight_kg REAL DEFAULT 0.0,
                    abilities TEXT,
                    official_sprite_url TEXT,
                    local_image_path TEXT,
                    is_indexed INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (species_id) REFERENCES species(species_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS embeddings (
                    vector_id INTEGER PRIMARY KEY,
                    form_id INTEGER NOT NULL,
                    image_path TEXT NOT NULL,
                    view_label TEXT NOT NULL,
                    FOREIGN KEY (form_id) REFERENCES pokemon_forms(form_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_species_chain_id ON species(chain_id);
                CREATE INDEX IF NOT EXISTS idx_forms_species_id ON pokemon_forms(species_id);
                CREATE INDEX IF NOT EXISTS idx_forms_is_indexed ON pokemon_forms(is_indexed);
                CREATE INDEX IF NOT EXISTS idx_embeddings_form_id ON embeddings(form_id);
                """
            )
            conn.commit()

    def _get_index_file_sig(self) -> Optional[Tuple[int, int]]:
        try:
            st_res = self.index_path.stat()
            return (st_res.st_mtime_ns, st_res.st_size)
        except OSError:
            return None

    def _refresh_index_if_changed(self) -> None:
        """Reload data/pokedex.index if another process (e.g., auto_populate_agent.py) updated it."""
        with self._lock:
            sig = self._get_index_file_sig()
            if sig is None or sig == self._index_sig or sig[1] == 0:
                return
            try:
                reloaded = faiss.read_index(str(self.index_path))
                if reloaded.d == EMBEDDING_DIM:
                    self.index = reloaded
                    self._index_sig = sig
            except Exception:
                # Ignore transient concurrent read during atomic replace
                pass

    def _load_or_create_index(self) -> faiss.IndexFlatIP:
        """Load data/pokedex.index if present and valid, else initialize an empty IndexFlatIP."""
        with self._lock:
            if self.index_path.exists() and self.index_path.stat().st_size > 0:
                try:
                    loaded = faiss.read_index(str(self.index_path))
                    if loaded.d == EMBEDDING_DIM:
                        self._index_sig = self._get_index_file_sig()
                        return loaded
                except Exception:
                    pass
            empty = faiss.IndexFlatIP(EMBEDDING_DIM)
            _atomic_write_index(empty, self.index_path)
            self._index_sig = self._get_index_file_sig()
            return empty

    def _resolve_image_path(self, path_str: Optional[str]) -> Optional[Path]:
        if not path_str:
            return None
        p = Path(path_str)
        if p.is_absolute():
            return p
        return BASE_DIR / p

    def _to_stored_path(self, path: Path) -> str:
        """Store paths relative to project root when possible for portability."""
        try:
            return str(path.resolve().relative_to(BASE_DIR.resolve()))
        except ValueError:
            return str(path.resolve())

    def _save_pil_image(self, pil_image: Image.Image, target_path: Path) -> str:
        """Save image cleanly as PNG (preserving clean neutral backdrop for RGBA)."""
        rgb, alpha_mask = composite_onto_neutral_bg(pil_image)
        if alpha_mask is not None:
            # Keep RGB composite? Save original RGBA cleanly when present so future rebuilds
            # still benefit from exact alpha bounds!
            save_img = pil_image.convert("RGBA")
        else:
            save_img = rgb
        target_path.parent.mkdir(parents=True, exist_ok=True)
        save_img.save(str(target_path), format="PNG", optimize=True)
        return self._to_stored_path(target_path)

    def _remove_file_if_exists(self, path_str: Optional[str]) -> None:
        resolved = self._resolve_image_path(path_str)
        if resolved and resolved.exists():
            try:
                resolved.unlink()
            except OSError:
                pass

    def save_family_metadata(self, family_data: Dict[str, Any]) -> Dict[str, int]:
        """Persist evolution_chain, species, and all pokemon_forms metadata without losing indexed images."""
        chain_id = int(family_data["chain_id"])
        tree_json = json.dumps(family_data["tree"], ensure_ascii=False)

        inserted_forms = 0
        updated_forms = 0

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evolution_chains (chain_id, tree_json)
                VALUES (?, ?)
                ON CONFLICT(chain_id) DO UPDATE SET tree_json = excluded.tree_json
                """,
                (chain_id, tree_json),
            )

            for sp in family_data["species"]:
                conn.execute(
                    """
                    INSERT INTO species (species_id, chain_id, species_name, stage_order, region, description)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(species_id) DO UPDATE SET
                        chain_id = excluded.chain_id,
                        species_name = excluded.species_name,
                        stage_order = excluded.stage_order,
                        region = excluded.region,
                        description = excluded.description
                    """,
                    (
                        int(sp["species_id"]),
                        chain_id,
                        sp["species_name"],
                        int(sp["stage_order"]),
                        sp.get("region"),
                        sp.get("description"),
                    ),
                )

            for form in family_data["forms"]:
                existing = conn.execute(
                    "SELECT form_id FROM pokemon_forms WHERE form_id = ?",
                    (int(form["form_id"]),),
                ).fetchone()
                if existing:
                    updated_forms += 1
                else:
                    inserted_forms += 1

                conn.execute(
                    """
                    INSERT INTO pokemon_forms (
                        form_id, species_id, form_name, is_default,
                        type_1, type_2, hp, attack, defense, sp_atk, sp_def, speed,
                        height_m, weight_kg, abilities, official_sprite_url
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(form_id) DO UPDATE SET
                        species_id = excluded.species_id,
                        form_name = excluded.form_name,
                        is_default = excluded.is_default,
                        type_1 = excluded.type_1,
                        type_2 = excluded.type_2,
                        hp = excluded.hp,
                        attack = excluded.attack,
                        defense = excluded.defense,
                        sp_atk = excluded.sp_atk,
                        sp_def = excluded.sp_def,
                        speed = excluded.speed,
                        height_m = excluded.height_m,
                        weight_kg = excluded.weight_kg,
                        abilities = excluded.abilities,
                        official_sprite_url = excluded.official_sprite_url
                    """,
                    (
                        int(form["form_id"]),
                        int(form["species_id"]),
                        form["form_name"],
                        int(form.get("is_default", 1)),
                        form.get("type_1"),
                        form.get("type_2"),
                        int(form.get("hp", 0)),
                        int(form.get("attack", 0)),
                        int(form.get("defense", 0)),
                        int(form.get("sp_atk", 0)),
                        int(form.get("sp_def", 0)),
                        int(form.get("speed", 0)),
                        float(form.get("height_m", 0.0)),
                        float(form.get("weight_kg", 0.0)),
                        form.get("abilities") or "",
                        form.get("official_sprite_url"),
                    ),
                )

            conn.commit()

        return {
            "chain_id": chain_id,
            "species_count": len(family_data["species"]),
            "inserted_forms": inserted_forms,
            "updated_forms": updated_forms,
            "total_forms": len(family_data["forms"]),
        }

    def attach_image_to_existing_form(
        self,
        form_id: int,
        pil_image: Image.Image,
        encoder: DINOv2Encoder,
        view_prefix: str = "primary",
    ) -> Dict[str, Any]:
        """Save uploaded image, compute 3 multi-crop DINOv2 vectors, and sync SQLite + FAISS."""
        with self._lock:
            form = self.get_form_by_id(form_id)
            if not form:
                raise ValueError(f"Form ID {form_id} does not exist in pokemon_forms.")

            form_name = form["form_name"]
            is_primary = view_prefix == "primary"

            if is_primary:
                target_file = self.images_dir / f"{form_id}_{form_name}.png"
                # If this form already had a primary image indexed, replace it cleanly via rebuild
                if int(form["is_indexed"]) == 1:
                    stored_path = self._save_pil_image(pil_image, target_file)
                    with self._connect() as conn:
                        conn.execute(
                            "UPDATE pokemon_forms SET local_image_path = ?, is_indexed = 1 WHERE form_id = ?",
                            (stored_path, int(form_id)),
                        )
                        existing_primary = conn.execute(
                            """
                            SELECT 1 FROM embeddings
                            WHERE form_id = ? AND image_path = ?
                            LIMIT 1
                            """,
                            (int(form_id), stored_path),
                        ).fetchone()
                        if not existing_primary:
                            conn.execute(
                                "DELETE FROM embeddings WHERE form_id = ? AND view_label != 'extra_angle'",
                                (int(form_id),),
                            )
                            for lbl in ("full_crop", "mirror_flip", "upper_focus"):
                                conn.execute(
                                    """
                                    INSERT INTO embeddings (form_id, image_path, view_label)
                                    VALUES (?, ?, ?)
                                    """,
                                    (int(form_id), stored_path, lbl),
                                )
                        conn.commit()
                    rebuilt_count = self.rebuild_index_from_images(encoder)
                    return {
                        "form_id": int(form_id),
                        "form_name": form_name,
                        "image_path": stored_path,
                        "vectors_added": 3,
                        "total_vectors": rebuilt_count,
                        "view_labels": ["full_crop", "mirror_flip", "upper_focus"],
                        "replaced": True,
                    }
            else:
                ts_ms = int(time.time() * 1000)
                target_file = self.images_dir / f"{form_id}_{form_name}_{view_prefix}_{ts_ms}.png"

            stored_path = self._save_pil_image(pil_image, target_file)
            vectors, raw_labels = encoder.encode_multi_view(pil_image)
            vectors = np.ascontiguousarray(vectors, dtype=np.float32)

            if is_primary:
                view_labels = raw_labels
            else:
                view_labels = ["extra_angle" for _ in raw_labels]

            # Reload if another process updated data/pokedex.index before comparing counts
            self._refresh_index_if_changed()
            with self._connect() as conn:
                db_vec_count = int(conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0])
            if self.index.ntotal != db_vec_count:
                self.rebuild_index_from_images(encoder)

            start_id = int(self.index.ntotal)
            self.index.add(vectors)
            _atomic_write_index(self.index, self.index_path)
            self._index_sig = self._get_index_file_sig()

            with self._connect() as conn:
                try:
                    for offset, lbl in enumerate(view_labels):
                        conn.execute(
                            """
                            INSERT INTO embeddings (vector_id, form_id, image_path, view_label)
                            VALUES (?, ?, ?, ?)
                            """,
                            (start_id + offset, int(form_id), stored_path, lbl),
                        )

                    if is_primary or not form.get("local_image_path"):
                        conn.execute(
                            """
                            UPDATE pokemon_forms
                            SET local_image_path = ?, is_indexed = 1
                            WHERE form_id = ?
                            """,
                            (stored_path, int(form_id)),
                        )
                    else:
                        conn.execute(
                            "UPDATE pokemon_forms SET is_indexed = 1 WHERE form_id = ?",
                            (int(form_id),),
                        )
                    conn.commit()
                except Exception:
                    # Roll back FAISS index cleanly if SQLite insert fails
                    self.rebuild_index_from_images(encoder)
                    raise

            return {
                "form_id": int(form_id),
                "form_name": form_name,
                "image_path": stored_path,
                "vectors_added": int(vectors.shape[0]),
                "total_vectors": int(self.index.ntotal),
                "view_labels": view_labels,
                "replaced": False,
            }

    def rebuild_index_from_images(
        self,
        encoder_provider: Optional[DINOv2Encoder | Callable[[], DINOv2Encoder]] = None,
    ) -> int:
        """Rebuild data/pokedex.index cleanly from remaining indexed images so IDs never drift."""
        with self._lock:
            with self._connect() as conn:
                emb_rows = conn.execute(
                    """
                    SELECT DISTINCT e.form_id, e.image_path, e.view_label
                    FROM embeddings e
                    INNER JOIN pokemon_forms f ON f.form_id = e.form_id
                    ORDER BY e.form_id ASC, e.vector_id ASC
                    """
                ).fetchall()
                form_rows = conn.execute(
                    """
                    SELECT form_id, local_image_path
                    FROM pokemon_forms
                    WHERE local_image_path IS NOT NULL AND local_image_path != ''
                    ORDER BY form_id ASC
                    """
                ).fetchall()

            # Group unique (form_id, image_path) preserving primary + extra_angle images.
            # Including pokemon_forms.local_image_path ensures rebuilds recover every downloaded PNG.
            image_jobs: Dict[Tuple[int, str], bool] = {}
            for fr in form_rows:
                key = (int(fr["form_id"]), str(fr["local_image_path"]))
                image_jobs[key] = False
            for row in emb_rows:
                key = (int(row["form_id"]), str(row["image_path"]))
                is_extra = row["view_label"] == "extra_angle"
                image_jobs[key] = image_jobs.get(key, False) or is_extra

            new_index = faiss.IndexFlatIP(EMBEDDING_DIM)
            new_embedding_rows: List[Tuple[int, int, str, str]] = []
            indexed_form_ids: set[int] = set()
            valid_jobs: List[Tuple[int, str, Path, bool]] = []

            for (fid, rel_path), is_extra in image_jobs.items():
                resolved = self._resolve_image_path(rel_path)
                if resolved and resolved.exists():
                    valid_jobs.append((fid, rel_path, resolved, is_extra))

            if valid_jobs:
                if encoder_provider is None:
                    raise ValueError("An encoder instance or provider is required to rebuild a non-empty FAISS index.")
                encoder = encoder_provider() if callable(encoder_provider) else encoder_provider

                next_id = 0
                for fid, rel_path, resolved_path, is_extra in valid_jobs:
                    with Image.open(resolved_path) as img:
                        img.load()
                        vectors, labels = encoder.encode_multi_view(img)
                    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
                    new_index.add(vectors)
                    final_labels = ["extra_angle" for _ in labels] if is_extra else labels
                    for offset, lbl in enumerate(final_labels):
                        new_embedding_rows.append((next_id + offset, fid, rel_path, lbl))
                    next_id += int(vectors.shape[0])
                    indexed_form_ids.add(fid)

            _atomic_write_index(new_index, self.index_path)
            self.index = new_index
            self._index_sig = self._get_index_file_sig()

            with self._connect() as conn:
                conn.execute("DELETE FROM embeddings")
                if new_embedding_rows:
                    conn.executemany(
                        """
                        INSERT INTO embeddings (vector_id, form_id, image_path, view_label)
                        VALUES (?, ?, ?, ?)
                        """,
                        new_embedding_rows,
                    )

                # Keep pokemon_forms.is_indexed strictly synchronized
                conn.execute("UPDATE pokemon_forms SET is_indexed = 0")
                if indexed_form_ids:
                    placeholders = ",".join("?" for _ in indexed_form_ids)
                    conn.execute(
                        f"UPDATE pokemon_forms SET is_indexed = 1 WHERE form_id IN ({placeholders})",
                        tuple(indexed_form_ids),
                    )
                conn.commit()

            return int(new_index.ntotal)

    def reset_form_image(
        self,
        form_id: int,
        encoder_provider: Optional[DINOv2Encoder | Callable[[], DINOv2Encoder]] = None,
    ) -> int:
        """Delete a form's local image(s), reset is_indexed=0, and cleanly rebuild FAISS."""
        with self._lock:
            paths_to_remove: set[str] = set()
            with self._connect() as conn:
                form_row = conn.execute(
                    "SELECT local_image_path FROM pokemon_forms WHERE form_id = ?",
                    (int(form_id),),
                ).fetchone()
                if form_row and form_row["local_image_path"]:
                    paths_to_remove.add(str(form_row["local_image_path"]))

                emb_rows = conn.execute(
                    "SELECT DISTINCT image_path FROM embeddings WHERE form_id = ?",
                    (int(form_id),),
                ).fetchall()
                for er in emb_rows:
                    paths_to_remove.add(str(er["image_path"]))

                conn.execute("DELETE FROM embeddings WHERE form_id = ?", (int(form_id),))
                conn.execute(
                    "UPDATE pokemon_forms SET local_image_path = NULL, is_indexed = 0 WHERE form_id = ?",
                    (int(form_id),),
                )
                conn.commit()

            for p in paths_to_remove:
                self._remove_file_if_exists(p)

            return self.rebuild_index_from_images(encoder_provider)

    def delete_form(
        self,
        form_id: int,
        encoder_provider: Optional[DINOv2Encoder | Callable[[], DINOv2Encoder]] = None,
    ) -> int:
        """Completely remove a form row, its image files, and rebuild FAISS."""
        with self._lock:
            paths_to_remove: set[str] = set()
            with self._connect() as conn:
                form_row = conn.execute(
                    "SELECT local_image_path FROM pokemon_forms WHERE form_id = ?",
                    (int(form_id),),
                ).fetchone()
                if form_row and form_row["local_image_path"]:
                    paths_to_remove.add(str(form_row["local_image_path"]))

                emb_rows = conn.execute(
                    "SELECT DISTINCT image_path FROM embeddings WHERE form_id = ?",
                    (int(form_id),),
                ).fetchall()
                for er in emb_rows:
                    paths_to_remove.add(str(er["image_path"]))

                conn.execute("DELETE FROM pokemon_forms WHERE form_id = ?", (int(form_id),))
                conn.commit()

            for p in paths_to_remove:
                self._remove_file_if_exists(p)

            return self.rebuild_index_from_images(encoder_provider)

    def get_stats(self) -> Dict[str, int]:
        """Return database and vector store coverage metrics for the sidebar."""
        self._refresh_index_if_changed()
        with self._connect() as conn:
            total_families = int(
                conn.execute("SELECT COUNT(*) FROM evolution_chains").fetchone()[0]
            )
            total_forms = int(
                conn.execute("SELECT COUNT(*) FROM pokemon_forms").fetchone()[0]
            )
            indexed_forms = int(
                conn.execute(
                    "SELECT COUNT(*) FROM pokemon_forms WHERE is_indexed = 1"
                ).fetchone()[0]
            )
            emb_vectors = int(
                conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            )
        return {
            "total_families": total_families,
            "total_forms": total_forms,
            "indexed_forms": indexed_forms,
            "awaiting_forms": max(0, total_forms - indexed_forms),
            "total_vectors": int(self.index.ntotal),
            "db_embedding_rows": emb_vectors,
        }

    def get_all_families(self) -> List[Dict[str, Any]]:
        """List all saved evolution chains with display labels and completion counts."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.chain_id,
                    c.tree_json,
                    COUNT(DISTINCT s.species_id) AS species_count,
                    COUNT(f.form_id) AS total_forms,
                    COALESCE(SUM(CASE WHEN f.is_indexed = 1 THEN 1 ELSE 0 END), 0) AS indexed_forms
                FROM evolution_chains c
                LEFT JOIN species s ON s.chain_id = c.chain_id
                LEFT JOIN pokemon_forms f ON f.species_id = s.species_id
                GROUP BY c.chain_id
                ORDER BY c.chain_id ASC
                """
            ).fetchall()

        families: List[Dict[str, Any]] = []
        for row in rows:
            tree = json.loads(row["tree_json"])
            label = tree.get("family_label") or f"Chain #{row['chain_id']}"
            total_forms = int(row["total_forms"])
            indexed_forms = int(row["indexed_forms"])
            families.append(
                {
                    "chain_id": int(row["chain_id"]),
                    "family_label": label,
                    "species_count": int(row["species_count"]),
                    "total_forms": total_forms,
                    "indexed_forms": indexed_forms,
                    "awaiting_forms": max(0, total_forms - indexed_forms),
                }
            )
        return families

    def get_family_details(self, chain_id: int) -> Optional[Dict[str, Any]]:
        """Load full evolution tree, species rows, and form rows (with vector counts) for a chain."""
        with self._connect() as conn:
            chain_row = conn.execute(
                "SELECT chain_id, tree_json FROM evolution_chains WHERE chain_id = ?",
                (int(chain_id),),
            ).fetchone()
            if not chain_row:
                return None

            species_rows = conn.execute(
                """
                SELECT species_id, chain_id, species_name, stage_order, region, description
                FROM species
                WHERE chain_id = ?
                ORDER BY stage_order ASC, species_id ASC
                """,
                (int(chain_id),),
            ).fetchall()

            form_rows = conn.execute(
                """
                SELECT
                    f.*,
                    s.species_name,
                    s.stage_order,
                    s.region,
                    s.description,
                    COUNT(e.vector_id) AS vector_count
                FROM pokemon_forms f
                INNER JOIN species s ON s.species_id = f.species_id
                LEFT JOIN embeddings e ON e.form_id = f.form_id
                WHERE s.chain_id = ?
                GROUP BY f.form_id
                ORDER BY s.stage_order ASC, f.species_id ASC, f.is_default DESC, f.form_id ASC
                """,
                (int(chain_id),),
            ).fetchall()

        tree = json.loads(chain_row["tree_json"])
        return {
            "chain_id": int(chain_row["chain_id"]),
            "family_label": tree.get("family_label") or f"Chain #{chain_id}",
            "tree": tree,
            "species": [dict(r) for r in species_rows],
            "forms": [dict(r) for r in form_rows],
        }

    def get_form_by_id(self, form_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT f.*, s.chain_id, s.species_name, s.stage_order, s.region, s.description
                FROM pokemon_forms f
                INNER JOIN species s ON s.species_id = f.species_id
                WHERE f.form_id = ?
                """,
                (int(form_id),),
            ).fetchone()
        return dict(row) if row else None

    def get_form_by_name(self, form_name: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT f.*, s.chain_id, s.species_name, s.stage_order, s.region, s.description
                FROM pokemon_forms f
                INNER JOIN species s ON s.species_id = f.species_id
                WHERE LOWER(f.form_name) = LOWER(?)
                """,
                (form_name.strip(),),
            ).fetchone()
        return dict(row) if row else None

    def get_all_forms(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.*, s.chain_id, s.species_name, s.stage_order, s.region
                FROM pokemon_forms f
                INNER JOIN species s ON s.species_id = f.species_id
                ORDER BY f.form_id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def match_filename_to_form(self, filename: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """Match an uploaded filename against pre-filled form_name / form_id rows in SQLite."""
        all_forms = self.get_all_forms()
        if not all_forms:
            return None, "Database has no pre-filled forms yet."

        by_name = {f["form_name"].lower(): f for f in all_forms}
        by_id = {int(f["form_id"]): f for f in all_forms}

        # 1. Exact numeric ID filename (e.g., "25.png", "0172.jpg")
        num_id = _extract_numeric_id_from_filename(filename)
        if num_id is not None and num_id in by_id:
            return by_id[num_id], f"Matched numeric ID #{num_id}"

        # 2. Candidate normalized slugs
        candidates = _normalize_token_name(filename)
        for cand in candidates:
            if cand in by_name:
                return by_name[cand], f"Matched slug '{cand}'"

        # 3. Handle filenames containing base species name + form token in any order
        #    (e.g., "shiny_raichu_alola_card.png" -> raichu-alola)
        raw_tokens = {
            tok
            for tok in re.split(r"[^a-z0-9]+", Path(filename).stem.lower())
            if tok and not tok.isdigit()
        }
        # Expand adjective regional prefixes
        expanded_tokens = set(raw_tokens)
        for adj, suffix in REGIONAL_PREFIX_MAP.items():
            if adj in expanded_tokens:
                expanded_tokens.add(suffix)

        scored_matches: List[Tuple[int, int, Dict[str, Any]]] = []
        for form in all_forms:
            form_tokens = set(form["form_name"].lower().split("-"))
            if form_tokens.issubset(expanded_tokens):
                # Prefer the most specific form match (e.g., raichu-alola over raichu)
                scored_matches.append((len(form_tokens), int(not form["is_default"]), form))

        if scored_matches:
            scored_matches.sort(key=lambda t: (t[0], t[1]), reverse=True)
            best = scored_matches[0][2]
            return best, f"Matched tokens → '{best['form_name']}'"

        return None, f"No matching form for '{filename}' (tried: {', '.join(candidates[:3]) or 'n/a'})"

    def search_similar(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """Query FAISS IndexFlatIP and return top unique Pokémon forms with match scores (0-100%)."""
        self._refresh_index_if_changed()
        if self.index.ntotal == 0:
            return []

        vec = np.ascontiguousarray(query_vector, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)

        k_search = min(int(self.index.ntotal), max(top_k * 6, 20))
        scores, ids = self.index.search(vec, k_search)

        raw_hits: List[Tuple[int, float]] = []
        for vid, score in zip(ids[0], scores[0]):
            if int(vid) >= 0:
                raw_hits.append((int(vid), float(score)))

        if not raw_hits:
            return []

        vid_list = [v for v, _ in raw_hits]
        placeholders = ",".join("?" for _ in vid_list)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    e.vector_id,
                    e.view_label,
                    e.image_path,
                    f.*,
                    s.chain_id,
                    s.species_name,
                    s.stage_order,
                    s.region,
                    s.description
                FROM embeddings e
                INNER JOIN pokemon_forms f ON f.form_id = e.form_id
                INNER JOIN species s ON s.species_id = f.species_id
                WHERE e.vector_id IN ({placeholders})
                """,
                tuple(vid_list),
            ).fetchall()

        meta_by_vid = {int(r["vector_id"]): dict(r) for r in rows}

        best_by_form: Dict[int, Dict[str, Any]] = {}
        for vid, score in raw_hits:
            row = meta_by_vid.get(vid)
            if not row:
                continue
            fid = int(row["form_id"])
            if fid not in best_by_form or score > best_by_form[fid]["cosine_score"]:
                entry = dict(row)
                entry["cosine_score"] = round(score, 4)
                entry["match_percent"] = _similarity_to_percent(score)
                entry["matched_view"] = row["view_label"]
                best_by_form[fid] = entry

        results = sorted(
            best_by_form.values(), key=lambda x: x["cosine_score"], reverse=True
        )
        return results[:top_k]

    def resolve_local_image(self, stored_path: Optional[str]) -> Optional[Path]:
        """Public helper to get an existing absolute Path for a stored local_image_path."""
        resolved = self._resolve_image_path(stored_path)
        if resolved and resolved.exists():
            return resolved
        return None
