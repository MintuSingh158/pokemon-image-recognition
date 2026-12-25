"""Autonomous Pokédex Populator Agent.

Discovers every Pokémon evolution chain, species, and alternate/regional form
directly from PokéAPI v2, downloads official artwork in parallel, stores all
metadata + PNG images locally, and optionally indexes 3-view DINOv2-small
embeddings into FAISS + SQLite with zero human interaction.

Examples:
    # Print the full evolution & forms tree for Pichu → Pikachu → Raichu
    python auto_populate_agent.py --print-tree pichu

    # Fully populate one or more specific families (metadata + images + FAISS)
    python auto_populate_agent.py --families pichu,eevee

    # Autonomously populate the ENTIRE Pokédex (all 540+ chains, resumable)
    python auto_populate_agent.py

    # Fast download of all metadata + images without running DINOv2 yet
    python auto_populate_agent.py --no-encode
"""

from __future__ import annotations

import os

# Guard against macOS duplicate libomp.dylib conflicts between PyTorch and faiss-cpu.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import signal
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from api_client import PokeAPIClient, PokeAPIError, get_api_client
from database import PokedexDatabase, ensure_data_dirs
from vision_encoder import DINOv2Encoder, get_encoder


_STOP_REQUESTED = False


def _handle_sigint(signum, frame) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[agent] Stop requested — finishing current form safely and saving state...", flush=True)


def _pretty(slug: str) -> str:
    return slug.replace("-", " ").title()


def _bst(form: Dict[str, Any]) -> int:
    return (
        int(form.get("hp", 0))
        + int(form.get("attack", 0))
        + int(form.get("defense", 0))
        + int(form.get("sp_atk", 0))
        + int(form.get("sp_def", 0))
        + int(form.get("speed", 0))
    )


def format_family_tree(family_data: Dict[str, Any]) -> str:
    """Render an ASCII/Unicode evolution tree with complete metadata for every form."""
    forms_by_species: Dict[int, List[Dict[str, Any]]] = {}
    for form in family_data["forms"]:
        forms_by_species.setdefault(int(form["species_id"]), []).append(form)

    lines: List[str] = [
        f"Evolution Chain #{family_data['chain_id']}: {family_data['family_label']} "
        f"({len(family_data['species'])} species, {len(family_data['forms'])} forms)"
    ]

    def _walk(node: Dict[str, Any], prefix: str, is_last: bool) -> None:
        branch = "└── " if is_last else "├── "
        sp_id = int(node["species_id"])
        sp_name = _pretty(node["species_name"])
        triggers = " / ".join(node.get("triggers") or ["Base Stage"])
        region = node.get("region") or "Unknown"
        stage = node.get("stage_order", 1)
        desc = node.get("description") or ""

        lines.append(f"{prefix}{branch}{sp_name} (#{sp_id}) [Stage {stage} · {region} · {triggers}]")
        child_prefix = prefix + ("    " if is_last else "│   ")
        if desc:
            lines.append(f"{child_prefix}Summary: {desc}")

        sp_forms = forms_by_species.get(sp_id, [])
        children = node.get("children") or []

        for f_idx, form in enumerate(sp_forms):
            f_is_last = (f_idx == len(sp_forms) - 1) and len(children) == 0
            f_branch = "└── " if f_is_last else "├── "
            types = form["type_1"] + (f"/{form['type_2']}" if form.get("type_2") else "")
            role = "Default" if int(form["is_default"]) == 1 else "Alt Form"
            stat_line = (
                f"HP {form['hp']} | ATK {form['attack']} | DEF {form['defense']} | "
                f"SPA {form['sp_atk']} | SPD {form['sp_def']} | SPE {form['speed']} "
                f"(BST {_bst(form)})"
            )
            lines.append(
                f"{child_prefix}{f_branch}{_pretty(form['form_name'])} "
                f"({form['form_name']}, #{form['form_id']}, {role}) — {types}"
            )
            detail_pad = child_prefix + ("    " if f_is_last else "│   ")
            lines.append(f"{detail_pad}Stats: {stat_line}")
            lines.append(
                f"{detail_pad}Body: {form['height_m']}m / {form['weight_kg']}kg · "
                f"Abilities: {form['abilities'] or '—'}"
            )
            lines.append(f"{detail_pad}Image: {form.get('official_sprite_url') or 'None available'}")

        for c_idx, child in enumerate(children):
            _walk(child, child_prefix, c_idx == len(children) - 1)

    _walk(family_data["tree"]["root"], "", True)
    return "\n".join(lines)


def _download_one_image(
    api_client: PokeAPIClient,
    form: Dict[str, Any],
) -> Tuple[int, str, Optional[Image.Image], Optional[str]]:
    """Download a single form's official artwork/sprite image safely."""
    fid = int(form["form_id"])
    fname = form["form_name"]
    url = form.get("official_sprite_url")
    if not url:
        return fid, fname, None, "No official sprite URL"
    try:
        img = api_client.download_image(url)
        return fid, fname, img, None
    except PokeAPIError as exc:
        return fid, fname, None, str(exc)


def _save_image_metadata_only(
    db: PokedexDatabase,
    form: Dict[str, Any],
    pil_image: Image.Image,
) -> str:
    """Save downloaded PNG to data/images/ and update local_image_path without FAISS indexing."""
    fid = int(form["form_id"])
    fname = form["form_name"]
    target_path = db.images_dir / f"{fid}_{fname}.png"
    stored_path = db._save_pil_image(pil_image, target_path)
    with db._lock, db._connect() as conn:
        conn.execute(
            "UPDATE pokemon_forms SET local_image_path = ? WHERE form_id = ?",
            (stored_path, fid),
        )
        conn.commit()
    return stored_path


def process_family(
    family_data: Dict[str, Any],
    api_client: PokeAPIClient,
    db: PokedexDatabase,
    encoder: Optional[DINOv2Encoder],
    workers: int = 8,
    force: bool = False,
    no_encode: bool = False,
    verbose: bool = False,
) -> Dict[str, int]:
    """Save metadata, download all missing form images in parallel, and index 3-view vectors."""
    db.save_family_metadata(family_data)

    counts = {
        "total_forms": len(family_data["forms"]),
        "downloaded": 0,
        "indexed": 0,
        "skipped": 0,
        "missing_art": 0,
        "errors": 0,
    }

    # Decide which forms need image downloading / indexing
    work_forms: List[Dict[str, Any]] = []
    for form in family_data["forms"]:
        fid = int(form["form_id"])
        existing = db.get_form_by_id(fid)
        local_exists = bool(existing and db.resolve_local_image(existing.get("local_image_path")))
        already_indexed = bool(existing and int(existing["is_indexed"]) == 1 and local_exists)

        if not force:
            if no_encode and local_exists:
                counts["skipped"] += 1
                continue
            if not no_encode and already_indexed:
                counts["skipped"] += 1
                continue
        work_forms.append(form)

    if not work_forms:
        return counts

    # Parallel image downloads (reuse local PNG on disk if already present and not --force)
    to_download: List[Dict[str, Any]] = []
    ready_images: List[Tuple[Dict[str, Any], Image.Image]] = []

    for form in work_forms:
        fid = int(form["form_id"])
        existing = db.get_form_by_id(fid)
        local_path = db.resolve_local_image(existing.get("local_image_path")) if existing else None
        if local_path and not force:
            try:
                with Image.open(local_path) as im:
                    im.load()
                    ready_images.append((form, im.copy()))
                continue
            except Exception:
                pass
        to_download.append(form)

    if to_download:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(_download_one_image, api_client, form): form
                for form in to_download
            }
            for future in as_completed(future_map):
                form = future_map[future]
                _, fname, img, err = future.result()
                if img is not None:
                    ready_images.append((form, img))
                    counts["downloaded"] += 1
                    if verbose:
                        print(f"    ↓ downloaded {fname}", flush=True)
                else:
                    if err == "No official sprite URL":
                        counts["missing_art"] += 1
                    else:
                        counts["errors"] += 1
                    if verbose:
                        print(f"    ! skipped {fname}: {err}", flush=True)

    # Preserve canonical form order when saving/encoding
    order_map = {int(f["form_id"]): i for i, f in enumerate(family_data["forms"])}
    ready_images.sort(key=lambda pair: order_map.get(int(pair[0]["form_id"]), 9999))

    for form, img in ready_images:
        if _STOP_REQUESTED:
            break
        fid = int(form["form_id"])
        fname = form["form_name"]
        try:
            if no_encode:
                _save_image_metadata_only(db, form, img)
                if verbose:
                    print(f"    ✓ saved {fname} (metadata + PNG)", flush=True)
            else:
                if encoder is None:
                    raise RuntimeError("Vision encoder not initialized.")
                db.attach_image_to_existing_form(
                    form_id=fid,
                    pil_image=img,
                    encoder=encoder,
                    view_prefix="primary",
                )
                counts["indexed"] += 1
                if verbose:
                    print(f"    ✓ indexed {fname} (+3 vectors)", flush=True)
        except Exception as exc:
            counts["errors"] += 1
            print(f"    ✗ error processing {fname} (#{fid}): {exc}", flush=True)

    return counts


def run_agent(args: argparse.Namespace) -> int:
    ensure_data_dirs()
    signal.signal(signal.SIGINT, _handle_sigint)

    api_client = get_api_client()
    api_client.max_workers = max(1, int(args.workers))

    # Tree inspection mode (does not touch DB unless --families is also run without early exit)
    if args.print_tree:
        family = api_client.crawl_family(args.print_tree)
        print(format_family_tree(family))
        if not args.families and not args.all:
            return 0

    db = PokedexDatabase()

    encoder: Optional[DINOv2Encoder] = None
    if not args.no_encode:
        print("[agent] Loading DINOv2-small visual encoder...", flush=True)
        encoder = get_encoder()
        print(f"[agent] Encoder ready on {encoder.device_label}", flush=True)

    # Build target work queue (specific families vs. full autonomous discovery)
    targets: List[Tuple[str, str]] = []  # (mode: 'query'|'chain_url', value)
    if args.families:
        seen_q: set[str] = set()
        for raw in args.families.split(","):
            q = raw.strip().lower()
            if q and q not in seen_q:
                seen_q.add(q)
                targets.append(("query", q))
    else:
        print("[agent] Discovering all evolution chains from PokéAPI v2...", flush=True)
        chains = api_client.list_all_evolution_chains()
        print(f"[agent] Discovered {len(chains)} evolution chains.", flush=True)
        for ch in chains:
            if args.start_chain_id and int(ch["chain_id"]) < int(args.start_chain_id):
                continue
            targets.append(("chain_url", ch["url"]))

    if args.limit and args.limit > 0:
        targets = targets[: int(args.limit)]

    if not targets:
        print("[agent] No target families/chains to process.", flush=True)
        return 0

    total_targets = len(targets)
    t_start = time.perf_counter()
    totals = {
        "chains_done": 0,
        "chains_failed": 0,
        "forms_seen": 0,
        "downloaded": 0,
        "indexed": 0,
        "skipped": 0,
        "missing_art": 0,
        "errors": 0,
    }

    print(
        f"[agent] Starting autonomous run for {total_targets} evolution chain(s) "
        f"(workers={args.workers}, encode={not args.no_encode}, force={args.force})",
        flush=True,
    )

    for idx, (mode, val) in enumerate(targets, start=1):
        if _STOP_REQUESTED:
            break
        t_chain = time.perf_counter()
        try:
            family_data = (
                api_client.crawl_family(val)
                if mode == "query"
                else api_client.crawl_chain_by_url(val)
            )
            stats = process_family(
                family_data=family_data,
                api_client=api_client,
                db=db,
                encoder=encoder,
                workers=args.workers,
                force=args.force,
                no_encode=args.no_encode,
                verbose=args.verbose,
            )
            elapsed = time.perf_counter() - t_chain
            totals["chains_done"] += 1
            totals["forms_seen"] += stats["total_forms"]
            totals["downloaded"] += stats["downloaded"]
            totals["indexed"] += stats["indexed"]
            totals["skipped"] += stats["skipped"]
            totals["missing_art"] += stats["missing_art"]
            totals["errors"] += stats["errors"]

            db_stats = db.get_stats()
            print(
                f"[{idx}/{total_targets}] Chain #{family_data['chain_id']}: "
                f"{family_data['family_label']} "
                f"({stats['total_forms']} forms | ↓{stats['downloaded']} "
                f"✓{stats['indexed']} ⏭{stats['skipped']} ⚠{stats['missing_art'] + stats['errors']}) "
                f"in {elapsed:.1f}s | DB: {db_stats['indexed_forms']}/{db_stats['total_forms']} indexed, "
                f"{db_stats['total_vectors']} vectors",
                flush=True,
            )
        except Exception as exc:
            totals["chains_failed"] += 1
            print(f"[{idx}/{total_targets}] ✗ Failed {val}: {exc}", flush=True)

    total_elapsed = time.perf_counter() - t_start
    final_stats = db.get_stats()
    print("\n" + "=" * 72)
    print("Autonomous Pokédex Agent Summary")
    print("=" * 72)
    print(f"Elapsed time      : {total_elapsed:.1f}s")
    print(f"Chains processed  : {totals['chains_done']} (failed: {totals['chains_failed']})")
    print(f"Forms encountered : {totals['forms_seen']}")
    print(f"Images downloaded : {totals['downloaded']}")
    print(f"Forms indexed     : {totals['indexed']} (+{totals['indexed'] * 3} vectors)")
    print(f"Forms skipped     : {totals['skipped']}")
    print(f"Missing art / err : {totals['missing_art']} missing / {totals['errors']} errors")
    print(
        f"Database totals   : {final_stats['total_families']} families · "
        f"{final_stats['indexed_forms']}/{final_stats['total_forms']} indexed · "
        f"{final_stats['total_vectors']} FAISS vectors"
    )
    print("=" * 72)
    return 0 if totals["chains_failed"] == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous PokéAPI v2 + DINOv2 + FAISS Pokédex populator agent."
    )
    parser.add_argument(
        "--families",
        type=str,
        default="",
        help="Comma-separated Pokémon names/IDs to populate (e.g. pichu,eevee). Omit to crawl ALL Pokémon.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Explicitly run full autonomous crawl even when combined with --print-tree.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of evolution chains to process (0 = no limit).",
    )
    parser.add_argument(
        "--start-chain-id",
        type=int,
        default=0,
        help="Skip evolution chains with chain_id lower than this value.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker threads for crawling and artwork downloads (default: 8).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-index forms even if already indexed in SQLite/FAISS.",
    )
    parser.add_argument(
        "--no-encode",
        action="store_true",
        help="Save metadata + PNG images only without computing DINOv2 embeddings.",
    )
    parser.add_argument(
        "--print-tree",
        type=str,
        default="",
        help="Print the complete evolution & forms tree for a Pokémon name/ID and exit.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-form download and indexing progress.",
    )
    return parser


if __name__ == "__main__":
    sys.exit(run_agent(build_parser().parse_args()))
