"""Evolution-Tree Pokédex Database & Visual Model Builder Dashboard (Streamlit)."""

from __future__ import annotations

import os

# Guard against macOS duplicate libomp.dylib conflicts between PyTorch and faiss-cpu.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import hashlib
from io import BytesIO
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from api_client import PokeAPIError, get_api_client, sanitize_query
from database import DB_PATH, INDEX_PATH, PokedexDatabase, ensure_data_dirs
from tree_canvas import render_evolution_tree_canvas_html
from vision_encoder import (
    DINOv2Encoder,
    crop_subject,
    detect_hardware_profile,
    generate_multi_views,
    get_encoder,
)

# ---------------------------------------------------------------------------
# Page Config & Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Evolution-Tree Visual Archive",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

TYPE_COLORS: Dict[str, Tuple[str, str]] = {
    # (background_hex, text_hex) — refined muted tones harmonious on cream/ivory
    "Normal": ("#ECE9E1", "#4A463E"),
    "Fire": ("#FCE5DC", "#9A3412"),
    "Water": ("#E1EFFA", "#1E5A8A"),
    "Electric": ("#FBF2CD", "#855A04"),
    "Grass": ("#E2F1E3", "#1F6133"),
    "Ice": ("#E0F4F6", "#16626E"),
    "Fighting": ("#FBE6DA", "#8C3B1A"),
    "Poison": ("#EFE3F6", "#643083"),
    "Ground": ("#F2E7D8", "#6B441B"),
    "Flying": ("#E6ECF9", "#354F8C"),
    "Psychic": ("#FCE3EC", "#98274F"),
    "Bug": ("#ECF2DA", "#4A6118"),
    "Rock": ("#EDE8DB", "#5B5035"),
    "Ghost": ("#E8E4F3", "#4B3B78"),
    "Dragon": ("#E3E5FA", "#373B9E"),
    "Dark": ("#E6E2DE", "#3E3530"),
    "Steel": ("#E4ECEF", "#3A5563"),
    "Fairy": ("#FBE6F4", "#8A346E"),
}

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=JetBrains+Mono:wght@500;600&display=swap');

    :root {
        --cream-bg: #FAF6EE;
        --cream-deep: #F1EADE;
        --card-bg: #FFFFFF;
        --border: #E3DACB;
        --border-strong: #D4C8B5;
        --ink: #1F1C18;
        --ink-soft: #5C554B;
        --ink-muted: #847B6F;
        --accent: #B85223;
        --accent-hover: #9E431B;
        --accent-soft: #F9EAE2;
        --sage: #1B6B4D;
        --sage-bg: #E6F3ED;
        --sage-border: #B8DCCB;
        --amber: #965708;
        --amber-bg: #FDF2DE;
        --amber-border: #EED29E;
    }

    /* Typography & Base Surface */
    html, body, .stApp {
        background: linear-gradient(180deg, #FAF6EE 0%, #F6F0E6 100%);
        color: var(--ink);
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stMarkdown, .stText, p, label, li, div {
        font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    h1, h2, h3, .serif-heading {
        font-family: 'Fraunces', Georgia, serif !important;
        color: var(--ink) !important;
        letter-spacing: -0.02em;
    }
    h3 {
        font-size: 1.25rem !important;
        font-weight: 600 !important;
        margin-top: 0.4rem !important;
    }
    code, .mono {
        font-family: 'JetBrains Mono', ui-monospace, monospace !important;
    }
    header[data-testid="stHeader"] {
        background: rgba(250, 246, 238, 0.85);
        backdrop-filter: blur(8px);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #F2ECE0;
        border-right: 1px solid var(--border);
    }
    [data-testid="stSidebar"] h3 {
        font-size: 1.05rem !important;
        margin-bottom: 0.55rem !important;
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3.5rem;
        max-width: 1420px;
    }

    /* Editorial Masthead */
    .archive-hero {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 20px;
        padding: 1.65rem 2rem;
        margin-bottom: 1.35rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        box-shadow: 0 4px 20px rgba(45, 34, 20, 0.04);
    }
    .archive-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: var(--accent);
        margin-bottom: 0.35rem;
    }
    .archive-title {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 2.05rem;
        font-weight: 600;
        letter-spacing: -0.025em;
        color: var(--ink);
        margin: 0;
        line-height: 1.12;
    }
    .archive-sub {
        color: var(--ink-soft);
        font-size: 0.94rem;
        margin: 0.4rem 0 0 0;
        line-height: 1.45;
    }
    .archive-meta-strip {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        margin-top: 0.85rem;
    }
    .archive-tag {
        background: var(--cream-bg);
        border: 1px solid var(--border);
        color: var(--ink-soft);
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 500;
    }
    .archive-emblem {
        width: 68px;
        height: 68px;
        border-radius: 18px;
        background: linear-gradient(145deg, #F9EFE4 0%, #EFE2CE 100%);
        border: 1px solid var(--border-strong);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }

    /* Native Containers / Cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--card-bg) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 12px rgba(45, 34, 20, 0.04) !important;
        transition: box-shadow 0.2s ease, border-color 0.2s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: var(--border-strong) !important;
        box-shadow: 0 6px 20px rgba(45, 34, 20, 0.07) !important;
    }

    /* Image Frames */
    [data-testid="stImage"] img {
        border-radius: 12px;
        background: #F6F2EA;
        border: 1px solid #EAE2D5;
    }
    [data-testid="stImage"] [data-testid="stImageCaption"] {
        color: var(--ink-muted) !important;
        font-size: 0.75rem !important;
        margin-top: 0.3rem;
    }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.16s ease !important;
        border: 1px solid var(--border-strong) !important;
        background: var(--card-bg) !important;
        color: var(--ink) !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--accent) !important;
        color: var(--accent) !important;
        background: #FFFBF7 !important;
    }
    .stButton > button[kind="primary"] {
        background: var(--accent) !important;
        border-color: var(--accent) !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 8px rgba(184, 82, 35, 0.22) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
        color: #FFFFFF !important;
    }
    .stButton > button:disabled {
        background: #EFEAE0 !important;
        border-color: var(--border) !important;
        color: var(--ink-muted) !important;
        box-shadow: none !important;
    }

    /* Inputs & Uploaders */
    [data-testid="stFileUploaderDropzone"] {
        background: #FBF8F3 !important;
        border: 1.5px dashed var(--border-strong) !important;
        border-radius: 14px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent) !important;
        background: #FFF9F3 !important;
    }
    .stTextInput input, .stSelectbox [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: 10px !important;
        color: var(--ink) !important;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background: var(--card-bg) !important;
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        box-shadow: 0 1px 6px rgba(45, 34, 20, 0.03) !important;
    }
    [data-testid="stExpander"] summary {
        font-weight: 600 !important;
        color: var(--ink) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 0.9rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: none;
        border-bottom: 2.5px solid transparent;
        border-radius: 0;
        padding: 0.65rem 1.15rem;
        color: var(--ink-soft);
        font-weight: 600;
        font-size: 0.93rem;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--ink);
    }
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        border-bottom: 2.5px solid var(--accent) !important;
        color: var(--ink) !important;
        font-weight: 700 !important;
    }

    /* Dividers */
    hr {
        border-color: var(--border) !important;
        margin: 1.25rem 0 !important;
    }

    /* Status Pills */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin-bottom: 0.55rem;
    }
    .status-indexed {
        background: var(--sage-bg);
        color: var(--sage);
        border: 1px solid var(--sage-border);
    }
    .status-awaiting {
        background: var(--amber-bg);
        color: var(--amber);
        border: 1px solid var(--amber-border);
    }

    /* Type Badges */
    .type-badge {
        display: inline-block;
        padding: 0.16rem 0.58rem;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 0.28rem;
        margin-top: 0.2rem;
    }

    /* Trigger Connector Badge */
    .evo-connector {
        background: var(--cream-bg);
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.73rem;
        font-weight: 600;
        color: var(--ink-soft);
        margin-bottom: 0.5rem;
        display: inline-block;
    }
    .evo-stage-header {
        background: var(--cream-deep);
        border: 1px solid var(--border);
        border-left: 3.5px solid var(--accent);
        border-radius: 10px;
        padding: 0.5rem 0.85rem;
        font-family: 'Fraunces', Georgia, serif;
        font-size: 0.96rem;
        font-weight: 600;
        color: var(--ink);
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .stage-count {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: var(--ink-soft);
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 999px;
        padding: 0.1rem 0.5rem;
    }

    /* Form Metadata Summary */
    .form-title {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.15rem;
        font-weight: 600;
        color: var(--ink);
        margin: 0.25rem 0 0.1rem 0;
        line-height: 1.25;
    }
    .form-id {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: var(--ink-muted);
        font-weight: 500;
    }
    .form-sub {
        font-size: 0.78rem;
        color: var(--ink-muted);
        margin-bottom: 0.35rem;
    }
    .stat-row {
        font-size: 0.78rem;
        color: var(--ink-soft);
        margin-top: 0.4rem;
        line-height: 1.48;
    }
    .bst-chip {
        background: var(--cream-bg);
        color: var(--ink);
        border: 1px solid var(--border-strong);
        border-radius: 999px;
        padding: 0.14rem 0.52rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.69rem;
        font-weight: 600;
    }
    .device-chip {
        display: inline-block;
        background: var(--accent-soft);
        border: 1px solid #E9C7B6;
        color: var(--accent);
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 600;
    }

    /* Sidebar Stat Cards */
    .sidebar-stat-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.55rem;
        box-shadow: 0 1px 4px rgba(45, 34, 20, 0.03);
    }
    .sidebar-stat-label {
        font-size: 0.68rem;
        color: var(--ink-muted);
        text-transform: uppercase;
        letter-spacing: 0.07em;
        font-weight: 700;
    }
    .sidebar-stat-value {
        font-family: 'Fraunces', Georgia, serif;
        font-size: 1.65rem;
        font-weight: 600;
        color: var(--ink);
        line-height: 1.15;
        margin-top: 0.1rem;
    }

    /* Minimal Stat Bars */
    .mini-stat-bar-bg {
        background: #EFE9DD;
        border-radius: 999px;
        height: 6px;
        width: 100%;
        overflow: hidden;
    }
    .mini-stat-bar-fill {
        height: 100%;
        border-radius: 999px;
    }

    /* Top Match Card */
    .match-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.15rem 1.35rem;
        box-shadow: 0 3px 14px rgba(45, 34, 20, 0.05);
        margin-bottom: 0.8rem;
    }

    /* Progress Bar Tint */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #B85223 0%, #D9822B 100%) !important;
    }
    .stProgress > div > div {
        background-color: #E7DFD1 !important;
    }
    [data-testid="stCaptionContainer"] {
        color: var(--ink-muted) !important;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Resources & Session State
# ---------------------------------------------------------------------------
@st.cache_resource
def get_db(_cache_version: int = 2) -> PokedexDatabase:
    ensure_data_dirs()
    return PokedexDatabase()


@st.cache_resource(show_spinner="Loading DINOv2-small visual encoder (first run only)...")
def get_vision_encoder() -> DINOv2Encoder:
    return get_encoder()


@st.cache_resource(show_spinner="Loading SigLIP semantic vision-language model (first run only)...")
def get_cached_siglip_encoder():
    from hybrid_encoder import get_siglip_encoder
    return get_siglip_encoder()


@st.cache_resource
def get_cached_hybrid_store():
    from hybrid_encoder import get_hybrid_store
    return get_hybrid_store()


def _init_session_state() -> None:
    st.session_state.setdefault("family_cache", {})
    st.session_state.setdefault("active_family", None)
    st.session_state.setdefault("last_uploaded_sig", None)
    st.session_state.setdefault("query_input", "")
    st.session_state.setdefault("processed_card_uploads", set())
    st.session_state.setdefault("bulk_report", None)
    st.session_state.setdefault("flash_notice", None)


_init_session_state()
db = get_db()
api_client = get_api_client()


# ---------------------------------------------------------------------------
# UI Helper Functions
# ---------------------------------------------------------------------------
def pretty_name(slug: str) -> str:
    return slug.replace("-", " ").title()


def guess_name_from_filename(filename: str) -> str:
    """Clean an uploaded filename into a PokéAPI-friendly guess (e.g. '025_Pikachu.png' -> 'pikachu')."""
    stem = Path(filename).stem.strip().lower()
    if stem.isdigit():
        return stem
    cleaned = re.sub(r"[_\s]+", "-", stem)
    cleaned = re.sub(r"^\d+-*", "", cleaned)
    cleaned = re.sub(r"-*\d+$", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9\-]", "", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    return cleaned or stem


def render_type_badges(type_1: Optional[str], type_2: Optional[str]) -> str:
    html_parts: List[str] = []
    for t in (type_1, type_2):
        if not t:
            continue
        t_title = t.title()
        bg, fg = TYPE_COLORS.get(t_title, ("#ECE9E1", "#4A463E"))
        html_parts.append(
            f'<span class="type-badge" style="background:{bg};color:{fg};">{t_title}</span>'
        )
    return "".join(html_parts)


def compute_bst(form: Dict[str, Any]) -> int:
    return (
        int(form.get("hp", 0))
        + int(form.get("attack", 0))
        + int(form.get("defense", 0))
        + int(form.get("sp_atk", 0))
        + int(form.get("sp_def", 0))
        + int(form.get("speed", 0))
    )


def render_stat_bars_html(form: Dict[str, Any]) -> str:
    stats = [
        ("HP", int(form.get("hp", 0)), "#2E7D5B"),
        ("ATK", int(form.get("attack", 0)), "#C96A3B"),
        ("DEF", int(form.get("defense", 0)), "#C49A3A"),
        ("SPA", int(form.get("sp_atk", 0)), "#4C7EA8"),
        ("SPD", int(form.get("sp_def", 0)), "#7A639B"),
        ("SPE", int(form.get("speed", 0)), "#B85C7E"),
    ]
    rows = []
    for label, val, color in stats:
        pct = min(100, int(round(val / 180.0 * 100)))
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;font-size:0.72rem;margin:3px 0;">'
            f'<span style="width:28px;color:#847B6F;font-weight:600;font-family:JetBrains Mono,monospace;">{label}</span>'
            f'<span style="width:28px;text-align:right;color:#1F1C18;font-weight:600;font-family:JetBrains Mono,monospace;">{val}</span>'
            f'<div class="mini-stat-bar-bg" style="flex:1;">'
            f'<div class="mini-stat-bar-fill" style="width:{pct}%;background:{color};"></div>'
            f"</div></div>"
        )
    return "".join(rows)


def read_sqlite_bytes_safely(db_path: Path) -> bytes:
    """Checkpoint WAL so downloaded SQLite file contains the latest committed state."""
    if not db_path.exists():
        return b""
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
        conn.close()
    except Exception:
        pass
    return db_path.read_bytes()


def load_uploaded_pil(uploaded_file) -> Image.Image:
    raw_bytes = uploaded_file.getvalue()
    img = Image.open(BytesIO(raw_bytes))
    img.load()
    return img


def collect_species_triggers(tree_root: Dict[str, Any]) -> Dict[int, List[str]]:
    """Flatten evolution tree trigger badges by species_id."""
    triggers_by_species: Dict[int, List[str]] = {}

    def _walk(node: Dict[str, Any]) -> None:
        triggers_by_species[int(node["species_id"])] = node.get("triggers") or []
        for child in node.get("children") or []:
            _walk(child)

    _walk(tree_root)
    return triggers_by_species


def collect_species_parent_map(tree_root: Dict[str, Any]) -> Dict[int, Optional[str]]:
    parent_by_species: Dict[int, Optional[str]] = {}

    def _walk(node: Dict[str, Any], parent_name: Optional[str]) -> None:
        parent_by_species[int(node["species_id"])] = parent_name
        for child in node.get("children") or []:
            _walk(child, node["species_name"])

    _walk(tree_root, None)
    return parent_by_species


# ---------------------------------------------------------------------------
# Sidebar — Live Database Coverage & Export
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    if hasattr(db, "_refresh_index_if_changed"):
        db._refresh_index_if_changed()
    stats = db.get_stats()
    # Self-heal if a hot-reloaded Streamlit session holds a stale pre-update PokedexDatabase object
    if stats["total_vectors"] != stats["db_embedding_rows"] and INDEX_PATH.exists():
        try:
            import faiss as _faiss
            disk_ix = _faiss.read_index(str(INDEX_PATH))
            if disk_ix.ntotal == stats["db_embedding_rows"]:
                db.index = disk_ix
                stats = db.get_stats()
        except Exception:
            pass
    device_str, device_label = detect_hardware_profile()

    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:0.7rem;margin-bottom:0.9rem;">
                <div style="width:36px;height:36px;border-radius:10px;background:#FFFFFF;border:1px solid #D4C8B5;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#B85223" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="6" cy="12" r="2.5"></circle>
                        <circle cx="18" cy="6" r="2.5"></circle>
                        <circle cx="18" cy="18" r="2.5"></circle>
                        <path d="M8.5 11L15.5 7M8.5 13L15.5 17"></path>
                    </svg>
                </div>
                <div>
                    <div style="font-family:Fraunces,Georgia,serif;font-size:1.12rem;font-weight:600;color:#1F1C18;line-height:1.15;">Evolution Archive</div>
                    <div style="font-size:0.74rem;color:#847B6F;">DINOv2 · FAISS · SQLite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div style="margin-bottom:1rem;"><span class="device-chip">{device_label}</span></div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Collection Overview")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                f'<div class="sidebar-stat-card">'
                f'<div class="sidebar-stat-label">Families</div>'
                f'<div class="sidebar-stat-value">{stats["total_families"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_b:
            st.markdown(
                f'<div class="sidebar-stat-card">'
                f'<div class="sidebar-stat-label">Forms</div>'
                f'<div class="sidebar-stat-value">{stats["total_forms"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown(
                f'<div class="sidebar-stat-card" style="background:#EEF7F2;border-color:#B8DCCB;">'
                f'<div class="sidebar-stat-label" style="color:#1B6B4D;">Indexed</div>'
                f'<div class="sidebar-stat-value" style="color:#1B6B4D;">{stats["indexed_forms"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_d:
            st.markdown(
                f'<div class="sidebar-stat-card" style="background:#FEF7E8;border-color:#EED29E;">'
                f'<div class="sidebar-stat-label" style="color:#965708;">Awaiting</div>'
                f'<div class="sidebar-stat-value" style="color:#965708;">{stats["awaiting_forms"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="sidebar-stat-card">'
            f'<div class="sidebar-stat-label">FAISS Vectors (3× per image)</div>'
            f'<div class="sidebar-stat-value">{stats["total_vectors"]}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        if stats["total_forms"] > 0:
            ratio = stats["indexed_forms"] / stats["total_forms"]
            st.progress(ratio, text=f"Visual Coverage: {ratio * 100:.1f}%")
        else:
            st.progress(0.0, text="Visual Coverage: 0.0%")

        if stats["total_vectors"] != stats["db_embedding_rows"]:
            # One extra safe reload attempt from disk before warning
            if hasattr(db, "_refresh_index_if_changed"):
                db._refresh_index_if_changed()
                stats = db.get_stats()
        if stats["total_vectors"] != stats["db_embedding_rows"]:
            st.warning(
                f"Sync check: FAISS={stats['total_vectors']} vs SQLite={stats['db_embedding_rows']}"
            )
            if st.button("Rebuild FAISS Index", use_container_width=True):
                with st.spinner("Rebuilding FAISS index cleanly..."):
                    provider = get_vision_encoder if stats["total_forms"] > 0 else None
                    count = db.rebuild_index_from_images(provider)
                st.success(f"Rebuilt index ({count} vectors).")
                st.rerun()

        st.markdown("---")
        st.markdown("### Export Storage")

        if DB_PATH.exists():
            st.download_button(
                label="Download data/pokedex.db",
                data=read_sqlite_bytes_safely(DB_PATH),
                file_name="pokedex.db",
                mime="application/x-sqlite3",
                use_container_width=True,
            )
        else:
            st.button("Download data/pokedex.db", disabled=True, use_container_width=True)

        if INDEX_PATH.exists():
            st.download_button(
                label="Download data/pokedex.index",
                data=INDEX_PATH.read_bytes(),
                file_name="pokedex.index",
                mime="application/octet-stream",
                use_container_width=True,
            )
        else:
            st.button("Download data/pokedex.index", disabled=True, use_container_width=True)

        st.markdown("---")
        st.caption(
            "Engines: `SigLIP` (semantic) + `DINOv2-small` (visual)\n\n"
            "Vector Index: `faiss.IndexFlatIP`\n\n"
            "Database: SQLite WAL Mode"
        )


# ---------------------------------------------------------------------------
# Tab 1: Enroll Pokémon & Crawl Family Tree
# ---------------------------------------------------------------------------
def render_tab_enroll() -> None:
    st.markdown("### Step 1 — Upload Initial Image & Enter Name or ID")
    col_up, col_info = st.columns([1.05, 1.35], gap="large")

    uploaded_file = None
    uploaded_pil: Optional[Image.Image] = None

    with col_up:
        uploaded_file = st.file_uploader(
            "Upload Pokémon image (PNG, JPG, JPEG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            key="enroll_uploader",
            help="Transparent PNGs are composited onto a neutral #F5F5F5 canvas before cropping.",
        )
        if uploaded_file is not None:
            sig = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state["last_uploaded_sig"] != sig:
                st.session_state["last_uploaded_sig"] = sig
                st.session_state["query_input"] = guess_name_from_filename(uploaded_file.name)
            try:
                uploaded_pil = load_uploaded_pil(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read image: {exc}")

    with col_info:
        query_val = st.text_input(
            "Enter Pokémon Name or ID (e.g., pichu, pikachu, 25)",
            key="query_input",
            placeholder="pichu, eevee, charizard, or 172",
        )
        st.caption(
            "Crawls PokéAPI v2 in parallel (`ThreadPoolExecutor`) to pre-fill the entire "
            "evolution tree, base stats, types, triggers, and regional/alternate forms."
        )
        btn_fetch = st.button(
            "Fetch Full Evolution Family & Forms",
            type="primary",
            use_container_width=True,
        )

        if btn_fetch:
            if not query_val.strip():
                st.warning("Please enter a Pokémon name or numeric ID first.")
            else:
                try:
                    sanitized = sanitize_query(query_val)
                    cache = st.session_state["family_cache"]
                    if sanitized in cache:
                        family_data = cache[sanitized]
                        st.session_state["active_family"] = family_data
                        st.info(
                            f"Loaded **{family_data['family_label']}** from session cache "
                            f"({len(family_data['species'])} species, {len(family_data['forms'])} forms)."
                        )
                    else:
                        with st.spinner(f"Crawling full evolution family for '{sanitized}' in parallel..."):
                            family_data = api_client.crawl_family(sanitized)
                        cache[sanitized] = family_data
                        st.session_state["active_family"] = family_data
                except PokeAPIError as exc:
                    st.error(str(exc))

        active = st.session_state.get("active_family")
        if active:
            st.success(
                f"**Family Discovered:** {active['family_label']}  •  "
                f"**{len(active['species'])}** Species  •  "
                f"**{len(active['forms'])}** Total Forms/Varieties  •  "
                f"Crawled in **{active['elapsed_sec']:.2f}s**"
            )
            if active.get("failed_forms"):
                st.caption(
                    f"Skipped {len(active['failed_forms'])} unreachable form(s): "
                    + ", ".join(name for name, _ in active["failed_forms"])
                )

    active_family = st.session_state.get("active_family")
    if not active_family:
        return

    st.markdown("---")
    st.markdown("### Step 2 — Save Entire Family & Index Uploaded Image")

    forms = active_family["forms"]
    form_names = [f["form_name"] for f in forms]
    default_idx = (
        form_names.index(active_family["queried_form_name"])
        if active_family["queried_form_name"] in form_names
        else 0
    )

    species_map = {s["species_id"]: s for s in active_family["species"]}
    triggers_map = collect_species_triggers(active_family["tree"]["root"])

    left_prev, right_meta = st.columns([1.25, 1.0], gap="large")

    with left_prev:
        if uploaded_pil is not None:
            views, view_labels = generate_multi_views(uploaded_pil)
            st.markdown("**Generated 3-View Multi-Crop Preview**")
            vc1, vc2, vc3 = st.columns(3)
            captions = [
                "1. Full Crop (5% pad)",
                "2. Mirror Flip (H-flip)",
                "3. Upper Focus (Top 65%)",
            ]
            for col, img_view, cap in zip((vc1, vc2, vc3), views, captions):
                with col:
                    st.image(img_view, caption=cap, use_container_width=True)
        else:
            st.info(
                "Upload a Pokémon image in Step 1 to preview the 3 automatic crop views "
                "(Full Crop, Mirror Flip, Upper Focus) and index it right away."
            )

    with right_meta:
        selected_form_name = st.selectbox(
            "Assign uploaded image to form:",
            options=form_names,
            index=default_idx,
            format_func=lambda n: f"{pretty_name(n)} (#{next(f['form_id'] for f in forms if f['form_name'] == n)})",
        )
        selected_form = next(f for f in forms if f["form_name"] == selected_form_name)
        sp_meta = species_map[selected_form["species_id"]]

        st.markdown(
            f'<div class="form-title">{pretty_name(selected_form["form_name"])} '
            f'<span class="form-id">#{selected_form["form_id"]}</span></div>'
            f'<div class="form-sub">{sp_meta["region"]} · Stage {sp_meta["stage_order"]} · '
            f'H {selected_form["height_m"]}m / W {selected_form["weight_kg"]}kg</div>'
            f'{render_type_badges(selected_form["type_1"], selected_form["type_2"])} '
            f'<span class="bst-chip">BST {compute_bst(selected_form)}</span>'
            f'<div style="margin-top:0.55rem;">{render_stat_bars_html(selected_form)}</div>'
            f'<div class="stat-row"><strong>Abilities:</strong> {selected_form["abilities"] or "—"}</div>'
            f'<div class="stat-row" style="color:#847B6F;font-style:italic;margin-top:0.45rem;border-left:2px solid #E3DACB;padding-left:0.65rem;">'
            f'"{sp_meta["description"]}"</div>',
            unsafe_allow_html=True,
        )

    with st.expander(
        f"Preview All {len(forms)} Discovered Evolutions & Forms ({len(active_family['species'])} Species)",
        expanded=False,
    ):
        cols_per_row = 4
        for start in range(0, len(forms), cols_per_row):
            chunk = forms[start : start + cols_per_row]
            row_cols = st.columns(cols_per_row)
            for col, form in zip(row_cols, chunk):
                sp = species_map[form["species_id"]]
                trigs_list = triggers_map.get(form["species_id"], [])
                trigs = trigs_list[0] if trigs_list else "Base Stage"
                if len(trigs_list) > 1:
                    trigs = f"{trigs} (+{len(trigs_list) - 1})"
                trigs_tooltip = " / ".join(trigs_list).replace('"', "&quot;")
                with col:
                    with st.container(border=True):
                        if form.get("official_sprite_url"):
                            st.image(form["official_sprite_url"], use_container_width=True)
                        st.markdown(
                            f'<div class="form-title" style="font-size:0.95rem;">{pretty_name(form["form_name"])}</div>'
                            f'<div class="form-sub">#{form["form_id"]} · Stage {sp["stage_order"]} · {sp["region"]}</div>'
                            f'<div style="font-size:0.72rem;color:#B85223;font-weight:600;margin-bottom:0.25rem;" title="{trigs_tooltip}">{trigs}</div>'
                            f'{render_type_badges(form["type_1"], form["type_2"])} '
                            f'<span class="bst-chip">BST {compute_bst(form)}</span>',
                            unsafe_allow_html=True,
                        )

    st.markdown("")
    save_col1, save_col2 = st.columns([2.2, 1.0])
    with save_col1:
        if st.button(
            "Save All Family Metadata & Index Uploaded Image",
            type="primary",
            disabled=(uploaded_pil is None),
            use_container_width=True,
        ):
            with st.spinner("Saving family metadata to SQLite and indexing 3 DINOv2 views into FAISS..."):
                save_summary = db.save_family_metadata(active_family)
                encoder = get_vision_encoder()
                idx_result = db.attach_image_to_existing_form(
                    form_id=int(selected_form["form_id"]),
                    pil_image=uploaded_pil,
                    encoder=encoder,
                    view_prefix="primary",
                )
            st.session_state["flash_notice"] = (
                f"Saved **{save_summary['total_forms']}** forms in **{active_family['family_label']}** "
                f"and indexed **{pretty_name(idx_result['form_name'])}** "
                f"(+{idx_result['vectors_added']} vectors → {idx_result['total_vectors']} total)."
            )
            st.rerun()

    with save_col2:
        if st.button(
            "Save Metadata Only (No Image)",
            use_container_width=True,
        ):
            save_summary = db.save_family_metadata(active_family)
            st.session_state["flash_notice"] = (
                f"Saved metadata for **{save_summary['total_forms']}** forms in "
                f"**{active_family['family_label']}** — all awaiting images in Tab 2."
            )
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 2: Evolution Tree & Bulk Image Manager
# ---------------------------------------------------------------------------
def _render_bulk_auto_matcher() -> None:
    with st.expander("Bulk Filename Auto-Matcher (Drop 20+ Images at Once)", expanded=False):
        st.caption(
            "Drop multiple images (e.g., `pikachu.png`, `026_raichu-alola.jpg`, `charizard.webp`). "
            "Filenames are normalized, matched to pre-filled `form_name` rows in SQLite, "
            "multi-crop encoded (3 views each), and appended atomically to FAISS."
        )
        bulk_files = st.file_uploader(
            "Drop multiple Pokémon images",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="bulk_uploader",
        )
        overwrite_indexed = st.checkbox(
            "Overwrite already-indexed primary images",
            value=False,
            help="Unchecked keeps existing indexed images untouched and skips duplicates.",
        )

        if bulk_files:
            preview_rows = []
            match_plan: List[Tuple[Any, Optional[Dict[str, Any]], str]] = []
            for bf in bulk_files:
                matched, reason = db.match_filename_to_form(bf.name)
                match_plan.append((bf, matched, reason))
                status_text = (
                    "Skip (Already Indexed)"
                    if matched and int(matched["is_indexed"]) == 1 and not overwrite_indexed
                    else ("Ready to Index" if matched else "Unmatched")
                )
                preview_rows.append(
                    {
                        "Filename": bf.name,
                        "Matched Form": matched["form_name"] if matched else "—",
                        "Form ID": matched["form_id"] if matched else "—",
                        "Action": status_text,
                        "Details": reason,
                    }
                )

            st.dataframe(preview_rows, use_container_width=True, hide_index=True)

            ready_count = sum(
                1
                for _, matched, _ in match_plan
                if matched and (overwrite_indexed or int(matched["is_indexed"]) == 0)
            )
            if st.button(
                f"Auto-Match & Index {ready_count} Image(s)",
                type="primary",
                disabled=(ready_count == 0),
                key="run_bulk_index_btn",
            ):
                encoder = get_vision_encoder()
                progress = st.progress(0.0, text="Starting bulk 3-view indexing...")
                indexed_list: List[str] = []
                skipped_list: List[str] = []
                unmatched_list: List[str] = []
                error_list: List[str] = []

                total = len(match_plan)
                for i, (bf, matched, reason) in enumerate(match_plan, start=1):
                    if not matched:
                        unmatched_list.append(f"{bf.name} ({reason})")
                    elif int(matched["is_indexed"]) == 1 and not overwrite_indexed:
                        skipped_list.append(f"{bf.name} → {matched['form_name']}")
                    else:
                        try:
                            img = load_uploaded_pil(bf)
                            db.attach_image_to_existing_form(
                                form_id=int(matched["form_id"]),
                                pil_image=img,
                                encoder=encoder,
                                view_prefix="primary",
                            )
                            indexed_list.append(f"{bf.name} → {matched['form_name']} (+3 vectors)")
                        except Exception as exc:
                            error_list.append(f"{bf.name}: {exc}")
                    progress.progress(i / total, text=f"Processed {i}/{total}: {bf.name}")

                st.session_state["bulk_report"] = {
                    "indexed": indexed_list,
                    "skipped": skipped_list,
                    "unmatched": unmatched_list,
                    "errors": error_list,
                }
                st.rerun()

        report = st.session_state.get("bulk_report")
        if report:
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Indexed", len(report["indexed"]))
            r2.metric("Skipped", len(report["skipped"]))
            r3.metric("Unmatched", len(report["unmatched"]))
            r4.metric("Errors", len(report["errors"]))
            if report["indexed"]:
                st.success("Indexed: " + ", ".join(report["indexed"][:12]) + (" ..." if len(report["indexed"]) > 12 else ""))
            if report["unmatched"]:
                st.warning("Unmatched: " + " | ".join(report["unmatched"][:8]))
            if report["errors"]:
                st.error("Errors: " + " | ".join(report["errors"][:5]))


def _render_form_card(
    form: Dict[str, Any],
    triggers: List[str],
    parent_name: Optional[str],
) -> None:
    fid = int(form["form_id"])
    fname = form["form_name"]
    is_indexed = int(form["is_indexed"]) == 1
    vec_count = int(form.get("vector_count") or 0)

    with st.container(border=True):
        # Evolution trigger header badge
        if parent_name:
            short_trig = triggers[0] if triggers else "Evolve"
            if len(triggers) > 1:
                short_trig = f"{short_trig} (+{len(triggers) - 1})"
            full_trig = " / ".join(triggers).replace('"', "&quot;") if triggers else "Evolve"
            st.markdown(
                f'<div class="evo-connector" title="{full_trig}">'
                f'{pretty_name(parent_name)} ──[{short_trig}]──▶</div>',
                unsafe_allow_html=True,
            )

        # Status Badge
        if is_indexed:
            st.markdown(
                f'<span class="status-pill status-indexed">● Indexed ({vec_count} Vectors)</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-pill status-awaiting">○ Awaiting Image (Details Pre-Filled)</span>',
                unsafe_allow_html=True,
            )

        # Thumbnail / Reference Art
        if is_indexed:
            local_path = db.resolve_local_image(form.get("local_image_path"))
            if local_path:
                st.image(str(local_path), use_container_width=True)
            elif form.get("official_sprite_url"):
                st.image(form["official_sprite_url"], caption="Missing local file", use_container_width=True)
        else:
            if form.get("official_sprite_url"):
                st.image(
                    form["official_sprite_url"],
                    caption="PokéAPI reference art (not yet indexed)",
                    use_container_width=True,
                )

        # Title, Region, Types, BST
        form_tag = "" if int(form["is_default"]) == 1 else " · Alt Form"
        st.markdown(
            f'<div class="form-title">{pretty_name(fname)} '
            f'<span class="form-id">#{fid}</span></div>'
            f'<div class="form-sub">{form["region"] or "Unknown"}{form_tag} · '
            f'{form["height_m"]}m / {form["weight_kg"]}kg</div>'
            f'{render_type_badges(form["type_1"], form["type_2"])} '
            f'<span class="bst-chip">BST {compute_bst(form)}</span>'
            f'<div style="margin-top:0.5rem;">{render_stat_bars_html(form)}</div>',
            unsafe_allow_html=True,
        )

        if form.get("abilities"):
            st.markdown(
                f'<div class="stat-row"><strong>Abilities:</strong> {form["abilities"]}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("")

        # Card Actions
        if is_indexed:
            with st.expander("Add Extra Angle"):
                extra_file = st.file_uploader(
                    "Upload alternate angle / card photo",
                    type=["png", "jpg", "jpeg", "webp"],
                    key=f"extra_up_{fid}",
                    label_visibility="collapsed",
                )
                if extra_file is not None:
                    sig = f"extra:{fid}:{extra_file.name}:{extra_file.size}"
                    if sig not in st.session_state["processed_card_uploads"]:
                        st.session_state["processed_card_uploads"].add(sig)
                        with st.spinner(f"Adding extra angle for {pretty_name(fname)}..."):
                            img = load_uploaded_pil(extra_file)
                            encoder = get_vision_encoder()
                            db.attach_image_to_existing_form(
                                form_id=fid,
                                pil_image=img,
                                encoder=encoder,
                                view_prefix="extra_angle",
                            )
                        st.session_state["flash_notice"] = (
                            f"Added extra angle (+3 vectors) to **{pretty_name(fname)}**."
                        )
                        st.rerun()

            if st.button("Reset Image", key=f"reset_btn_{fid}", use_container_width=True):
                with st.spinner(f"Resetting {pretty_name(fname)} and rebuilding FAISS..."):
                    stats_now = db.get_stats()
                    provider = get_vision_encoder if stats_now["indexed_forms"] > 1 else None
                    db.reset_form_image(fid, encoder_provider=provider)
                st.session_state["flash_notice"] = (
                    f"Reset image for **{pretty_name(fname)}** and safely rebuilt FAISS index."
                )
                st.rerun()
        else:
            inline_file = st.file_uploader(
                f"Drop image for {pretty_name(fname)}",
                type=["png", "jpg", "jpeg", "webp"],
                key=f"inline_up_{fid}",
                help="Uploading immediately computes 3 multi-crop vectors and indexes this form.",
            )
            if inline_file is not None:
                sig = f"primary:{fid}:{inline_file.name}:{inline_file.size}"
                if sig not in st.session_state["processed_card_uploads"]:
                    st.session_state["processed_card_uploads"].add(sig)
                    with st.spinner(f"Indexing {pretty_name(fname)} (3 views)..."):
                        img = load_uploaded_pil(inline_file)
                        encoder = get_vision_encoder()
                        db.attach_image_to_existing_form(
                            form_id=fid,
                            pil_image=img,
                            encoder=encoder,
                            view_prefix="primary",
                        )
                    st.session_state["flash_notice"] = (
                        f"Indexed **{pretty_name(fname)}** (+3 vectors)!"
                    )
                    st.rerun()

            if form.get("official_sprite_url"):
                if st.button(
                    "1-Click Use PokéAPI Official Art",
                    key=f"official_btn_{fid}",
                    use_container_width=True,
                ):
                    try:
                        with st.spinner(f"Fetching & indexing official art for {pretty_name(fname)}..."):
                            official_img = api_client.download_image(form["official_sprite_url"])
                            encoder = get_vision_encoder()
                            db.attach_image_to_existing_form(
                                form_id=fid,
                                pil_image=official_img,
                                encoder=encoder,
                                view_prefix="primary",
                            )
                        st.session_state["flash_notice"] = (
                            f"Indexed **{pretty_name(fname)}** using PokéAPI Official Art (+3 vectors)!"
                        )
                        st.rerun()
                    except PokeAPIError as exc:
                        st.error(str(exc))


def _render_visual_recognition_test() -> None:
    with st.expander("Visual Recognition Test Box (Hybrid SigLIP + DINOv2)", expanded=False):
        stats = db.get_stats()
        if stats["total_vectors"] == 0:
            st.info("Index at least one Pokémon image above to test visual recognition.")
            return

        from hybrid_encoder import siglip_indices_ready
        mode = "hybrid" if siglip_indices_ready() else "dino"

        col_q, col_res = st.columns([1.0, 1.85], gap="large")
        with col_q:
            test_file = st.file_uploader(
                "Drop any test image (plush toy, photo, card, or artwork)",
                type=["png", "jpg", "jpeg", "webp"],
                key="test_query_uploader",
            )
            test_pil: Optional[Image.Image] = None
            if test_file is not None:
                test_pil = load_uploaded_pil(test_file)
                cropped_preview = crop_subject(test_pil, padding_ratio=0.05)
                st.image(cropped_preview, caption="Query Crop (auto-trimmed)", use_container_width=True)

        with col_res:
            if test_pil is not None:
                with st.spinner("Running visual + semantic recognition..."):
                    if mode == "dino":
                        dino_enc = get_vision_encoder()
                        q_vec = dino_enc.encode_query(test_pil)
                        matches = db.search_similar(q_vec, top_k=5)
                        for m in matches:
                            m["hybrid_score"] = m["match_percent"]
                            m["dino_percent"] = m["match_percent"]
                            m["siglip_img_percent"] = None
                            m["siglip_txt_percent"] = None
                            m["query_style_hint"] = "DINOv2 Visual"
                    else:
                        store = get_cached_hybrid_store()
                        sig_enc = get_cached_siglip_encoder()
                        dino_enc = get_vision_encoder() if mode == "hybrid" else None
                        matches = store.search_hybrid(
                            pil_image=test_pil,
                            db=db,
                            siglip_encoder=sig_enc,
                            dino_encoder=dino_enc,
                            mode=mode,
                            top_k=5,
                        )

                if not matches:
                    st.warning("No matching vectors found in the index.")
                    return

                top = matches[0]
                score_pct = float(top.get("hybrid_score", top["match_percent"]))
                margin = (
                    score_pct - float(matches[1].get("hybrid_score", matches[1]["match_percent"]))
                    if len(matches) > 1
                    else 100.0
                )
                is_uncertain = (margin < 2.0) or (
                    score_pct < (70.0 if mode == "dino" else 42.0)
                )
                badge_color = "#1B6B4D" if (not is_uncertain and score_pct >= 65) else ("#965708" if score_pct >= 40 else "#B42318")

                # Build compact 3-signal breakdown pills
                signal_bits: List[str] = []
                if top.get("siglip_txt_percent") is not None:
                    signal_bits.append(f'<span class="archive-tag">Semantic: <strong>{top["siglip_txt_percent"]:.1f}%</strong></span>')
                if top.get("siglip_img_percent") is not None:
                    signal_bits.append(f'<span class="archive-tag">SigLIP Art: <strong>{top["siglip_img_percent"]:.1f}%</strong></span>')
                if top.get("dino_percent") is not None:
                    signal_bits.append(f'<span class="archive-tag">DINOv2: <strong>{top["dino_percent"]:.1f}%</strong></span>')
                signals_html = " ".join(signal_bits)
                style_hint = top.get("query_style_hint") or mode.title()

                st.markdown(
                    f'<div class="match-card" style="border-color:{badge_color};border-left:4px solid {badge_color};">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;">'
                    f'<div>'
                    f'<div style="font-size:0.68rem;color:#847B6F;text-transform:uppercase;letter-spacing:0.08em;font-weight:700;">'
                    f'Top Match · {style_hint}</div>'
                    f'<div style="font-family:Fraunces,Georgia,serif;font-size:1.5rem;font-weight:600;color:#1F1C18;line-height:1.2;">'
                    f'{pretty_name(top["form_name"])} '
                    f'<span class="form-id">#{top["form_id"]}</span></div>'
                    f'<div style="font-size:0.8rem;color:#5C554B;margin-top:0.15rem;">{top["region"]} · '
                    f'Margin over #2: <strong>+{margin:.1f}%</strong></div>'
                    f'</div>'
                    f'<div style="text-align:right;">'
                    f'<div style="font-family:Fraunces,Georgia,serif;font-size:2.15rem;font-weight:600;color:{badge_color};line-height:1;">{score_pct:.1f}%</div>'
                    f'<div style="font-family:JetBrains Mono,monospace;font-size:0.7rem;color:#847B6F;margin-top:0.15rem;">auto</div>'
                    f'</div></div>'
                    f'<div style="margin-top:0.55rem;">{render_type_badges(top["type_1"], top["type_2"])} '
                    f'<span class="bst-chip">BST {compute_bst(top)}</span></div>'
                    f'<div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-top:0.65rem;">{signals_html}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if is_uncertain:
                    st.warning(
                        f"Low confidence / close race (+{margin:.1f}% gap over #2). "
                        "If this is an unusual photo or plush angle, you can add it via **Add Extra Angle**."
                    )

                top_local = db.resolve_local_image(top.get("local_image_path"))
                tc1, tc2 = st.columns([0.8, 1.5])
                with tc1:
                    if top_local:
                        st.image(str(top_local), caption=f"Indexed: {top['form_name']}", use_container_width=True)
                    elif top.get("official_sprite_url"):
                        st.image(top["official_sprite_url"], caption=f"Official art: {top['form_name']}", use_container_width=True)
                with tc2:
                    st.markdown(render_stat_bars_html(top), unsafe_allow_html=True)
                    st.caption(top.get("description") or "")

                # Show full evolution family of top match
                family = db.get_family_details(int(top["chain_id"]))
                if family:
                    st.markdown(f"**Evolution Family:** `{family['family_label']}`")
                    fam_names = [
                        f"{'✅' if int(f['is_indexed']) == 1 else '⏳'} {pretty_name(f['form_name'])}"
                        for f in family["forms"]
                    ]
                    st.caption("  •  ".join(fam_names))

                if len(matches) > 1:
                    st.markdown("**Runner-Up Matches**")
                    runner_rows = []
                    for idx, m in enumerate(matches):
                        row = {
                            "Rank": idx + 1,
                            "Form": pretty_name(m["form_name"]),
                            "Slug": m["form_name"],
                            "Final %": f"{float(m.get('hybrid_score', m['match_percent'])):.1f}%",
                        }
                        if m.get("siglip_txt_percent") is not None:
                            row["Semantic %"] = f"{m['siglip_txt_percent']:.1f}%"
                        if m.get("siglip_img_percent") is not None:
                            row["SigLIP Art %"] = f"{m['siglip_img_percent']:.1f}%"
                        if m.get("dino_percent") is not None:
                            row["DINOv2 %"] = f"{m['dino_percent']:.1f}%"
                        runner_rows.append(row)
                    st.dataframe(runner_rows, use_container_width=True, hide_index=True)


def render_tab_tree() -> None:
    _render_bulk_auto_matcher()

    families = db.get_all_families()
    if not families:
        st.info(
            "No evolution families saved yet. Go to **Tab 1: Enroll & Crawl Family Tree** "
            "to upload your first Pokémon and crawl its full family!"
        )
        _render_visual_recognition_test()
        return

    st.markdown("---")
    fcol1, fcol2 = st.columns([2.2, 1.0])
    with fcol2:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        only_awaiting = st.toggle(
            "Show Only Forms Awaiting Image",
            value=False,
            key="toggle_only_awaiting",
        )

    visible_families = (
        [f for f in families if int(f["awaiting_forms"]) > 0]
        if only_awaiting
        else families
    )

    if not visible_families:
        st.success("All forms across every saved evolution family are visually indexed!")
        _render_visual_recognition_test()
        return

    with fcol1:
        fam_options = {f["chain_id"]: f for f in visible_families}
        # Reset selection cleanly if the previously selected family is filtered out
        if st.session_state.get("selected_family_chain_id") not in fam_options:
            st.session_state["selected_family_chain_id"] = next(iter(fam_options.keys()))
        selected_chain_id = st.selectbox(
            "Select Evolution Family",
            options=list(fam_options.keys()),
            format_func=lambda cid: (
                f"{fam_options[cid]['family_label']}  "
                f"({fam_options[cid]['indexed_forms']}/{fam_options[cid]['total_forms']} indexed"
                + (f" · {fam_options[cid]['awaiting_forms']} awaiting)" if fam_options[cid]['awaiting_forms'] > 0 else ")")
            ),
            key="selected_family_chain_id",
        )

    if only_awaiting:
        total_awaiting = sum(int(f["awaiting_forms"]) for f in visible_families)
        st.caption(
            f"Showing **{len(visible_families)}** evolution family(ies) with "
            f"**{total_awaiting}** form(s) awaiting an image."
        )

    family = db.get_family_details(int(selected_chain_id))
    if not family:
        st.warning("Could not load selected evolution family.")
        return

    # Interactive pan-and-zoom SVG evolution tree canvas
    canvas_html = render_evolution_tree_canvas_html(family, db, height_px=640)
    components.html(canvas_html, height=652, scrolling=False)

    triggers_map = collect_species_triggers(family["tree"]["root"])
    parent_map = collect_species_parent_map(family["tree"]["root"])

    forms_to_show = [
        f for f in family["forms"] if (not only_awaiting or int(f["is_indexed"]) == 0)
    ]

    with st.expander(
        f"Manage Form Images & Upload Slots ({len(forms_to_show)} shown)",
        expanded=only_awaiting or any(int(f["is_indexed"]) == 0 for f in forms_to_show),
    ):
        if not forms_to_show:
            st.success("All forms in this evolution family are visually indexed!")
        else:
            # Group forms by stage_order
            stage_orders = sorted({int(f["stage_order"]) for f in forms_to_show})
            stage_buckets: Dict[int, List[Dict[str, Any]]] = {
                stg: [f for f in forms_to_show if int(f["stage_order"]) == stg]
                for stg in stage_orders
            }

            stage_names = {
                1: "Stage 1 — Base",
                2: "Stage 2 — First Evolution",
                3: "Stage 3 — Final Evolution",
            }

            # Use smart proportional column widths when a stage has split branches (e.g., Eevee)
            col_weights = [
                1.0 if len(stage_buckets[stg]) <= 2 else (1.7 if len(stage_buckets[stg]) <= 4 else 2.4)
                for stg in stage_orders
            ]
            stage_cols = st.columns(col_weights, gap="medium")

            for col, stg in zip(stage_cols, stage_orders):
                bucket = stage_buckets[stg]
                with col:
                    st.markdown(
                        f'<div class="evo-stage-header">'
                        f'<span>{stage_names.get(stg, f"Stage {stg}")}</span>'
                        f'<span class="stage-count">{len(bucket)}</span></div>',
                        unsafe_allow_html=True,
                    )

                    # If stage has many forms (e.g., Pikachu forms or Eevee's 8 branches), use 2-up sub-grid
                    if len(bucket) >= 4:
                        sub_cols_count = 2
                        for start in range(0, len(bucket), sub_cols_count):
                            sub_cols = st.columns(sub_cols_count, gap="small")
                            for sc, form in zip(sub_cols, bucket[start : start + sub_cols_count]):
                                with sc:
                                    _render_form_card(
                                        form=form,
                                        triggers=triggers_map.get(int(form["species_id"]), []),
                                        parent_name=parent_map.get(int(form["species_id"])),
                                    )
                    else:
                        for form in bucket:
                            _render_form_card(
                                form=form,
                                triggers=triggers_map.get(int(form["species_id"]), []),
                                parent_name=parent_map.get(int(form["species_id"])),
                            )

    st.markdown("---")
    _render_visual_recognition_test()


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------
render_sidebar()

st.markdown(
    """
    <div class="archive-hero">
        <div>
            <div class="archive-eyebrow">Visual Taxonomy Studio</div>
            <div class="archive-title">Evolution-Tree Archive</div>
            <div class="archive-sub">
                Enroll a complete evolution family from a single image, pre-fill metadata in parallel, and build a crisp 3-view DINOv2 visual index.
            </div>
            <div class="archive-meta-strip">
                <span class="archive-tag">PokéAPI v2 Parallel Crawler</span>
                <span class="archive-tag">DINOv2-small · 3-View Crops</span>
                <span class="archive-tag">FAISS IndexFlatIP</span>
                <span class="archive-tag">SQLite WAL</span>
            </div>
        </div>
        <div class="archive-emblem">
            <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#B85223" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="5" cy="12" r="2.5"></circle>
                <circle cx="13" cy="7" r="2.5"></circle>
                <circle cx="13" cy="17" r="2.5"></circle>
                <circle cx="20" cy="7" r="2"></circle>
                <path d="M7.3 10.8L10.8 8.3M7.3 13.2L10.8 15.7M15.5 7H18"></path>
            </svg>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("flash_notice"):
    st.success(st.session_state["flash_notice"])
    st.session_state["flash_notice"] = None

tab1, tab2 = st.tabs(
    [
        "Tab 1: Enroll & Crawl Family Tree",
        "Tab 2: Evolution Tree & Bulk Image Manager",
    ]
)

with tab1:
    render_tab_enroll()

with tab2:
    render_tab_tree()
