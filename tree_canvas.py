"""Interactive pan-and-zoom SVG evolution tree canvas generator for Streamlit."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from database import PokedexDatabase

TYPE_COLORS: Dict[str, Tuple[str, str]] = {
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

_THUMB_CACHE: Dict[Tuple[str, float], str] = {}


def _pretty_name(slug: str) -> str:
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


def _make_thumbnail_data_uri(local_path: Optional[Path], size: int = 112) -> Optional[str]:
    """Generate and cache a compact WebP/PNG data URI thumbnail for crisp canvas display."""
    if not local_path or not local_path.exists():
        return None
    try:
        mtime = local_path.stat().st_mtime
        cache_key = (str(local_path), mtime)
        cached = _THUMB_CACHE.get(cache_key)
        if cached:
            return cached

        with Image.open(local_path) as img:
            img.load()
            if img.mode not in ("RGBA", "RGB"):
                img = img.convert("RGBA")
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
            buf = BytesIO()
            img.save(buf, format="WEBP", quality=82, method=4)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            uri = f"data:image/webp;base64,{b64}"
            _THUMB_CACHE[cache_key] = uri
            return uri
    except Exception:
        return None


def _serialize_form(form: Dict[str, Any], db: PokedexDatabase, triggers: List[str]) -> Dict[str, Any]:
    local_path = db.resolve_local_image(form.get("local_image_path"))
    thumb_uri = _make_thumbnail_data_uri(local_path)
    img_url = thumb_uri or form.get("official_sprite_url") or ""

    types = [t for t in (form.get("type_1"), form.get("type_2")) if t]
    type_objs = [
        {
            "name": t.title(),
            "bg": TYPE_COLORS.get(t.title(), ("#ECE9E1", "#4A463E"))[0],
            "fg": TYPE_COLORS.get(t.title(), ("#ECE9E1", "#4A463E"))[1],
        }
        for t in types
    ]

    return {
        "form_id": int(form["form_id"]),
        "form_name": str(form["form_name"]),
        "display_name": _pretty_name(str(form["form_name"])),
        "is_default": int(form.get("is_default", 1)) == 1,
        "region": form.get("region") or "Unknown",
        "stage_order": int(form.get("stage_order", 1)),
        "types": type_objs,
        "bst": _bst(form),
        "stats": {
            "HP": int(form.get("hp", 0)),
            "ATK": int(form.get("attack", 0)),
            "DEF": int(form.get("defense", 0)),
            "SPA": int(form.get("sp_atk", 0)),
            "SPD": int(form.get("sp_def", 0)),
            "SPE": int(form.get("speed", 0)),
        },
        "height_m": float(form.get("height_m", 0.0)),
        "weight_kg": float(form.get("weight_kg", 0.0)),
        "abilities": form.get("abilities") or "—",
        "description": form.get("description") or "",
        "is_indexed": int(form.get("is_indexed", 0)) == 1,
        "vector_count": int(form.get("vector_count", 0) or 0),
        "image_src": img_url,
        "triggers": triggers,
    }


def build_tree_payload(family_details: Dict[str, Any], db: PokedexDatabase) -> Dict[str, Any]:
    """Convert a SQLite family_details dict into a nested JSON structure for the tree canvas."""
    forms_by_species: Dict[int, List[Dict[str, Any]]] = {}
    for form in family_details["forms"]:
        forms_by_species.setdefault(int(form["species_id"]), []).append(form)

    species_by_id = {int(s["species_id"]): s for s in family_details["species"]}

    def _build_node(node: Dict[str, Any]) -> Dict[str, Any]:
        sp_id = int(node["species_id"])
        sp_row = species_by_id.get(sp_id, {})
        sp_forms = forms_by_species.get(sp_id, [])
        triggers = node.get("triggers") or ["Base Stage"]

        # Default form represents the species card on the main evolution spine
        default_form = next((f for f in sp_forms if int(f.get("is_default", 0)) == 1), None)
        if default_form is None and sp_forms:
            default_form = sp_forms[0]
        alt_forms = [f for f in sp_forms if default_form is None or f["form_id"] != default_form["form_id"]]

        # Concise trigger label (top trigger + count if multiple)
        trigger_short = triggers[0] if triggers else "Evolve"
        if len(triggers) > 1 and node.get("parent_species_id") is not None:
            trigger_short = f"{trigger_short} (+{len(triggers) - 1})"

        serialized_default = (
            _serialize_form(default_form, db, triggers) if default_form else None
        )
        serialized_alts = [
            _serialize_form(af, db, ["Alternate Form"]) for af in alt_forms
        ]

        children = [_build_node(ch) for ch in (node.get("children") or [])]

        return {
            "id": f"species-{sp_id}",
            "kind": "species",
            "species_id": sp_id,
            "display_name": _pretty_name(node["species_name"]),
            "stage_order": int(node.get("stage_order", 1)),
            "region": sp_row.get("region") or node.get("region") or "Unknown",
            "description": sp_row.get("description") or node.get("description") or "",
            "triggers": triggers,
            "trigger_short": trigger_short,
            "primary_form": serialized_default,
            "alt_forms": serialized_alts,
            "children": children,
        }

    root_node = _build_node(family_details["tree"]["root"])
    return {
        "chain_id": int(family_details["chain_id"]),
        "family_label": family_details["family_label"],
        "total_species": len(family_details["species"]),
        "total_forms": len(family_details["forms"]),
        "indexed_forms": sum(1 for f in family_details["forms"] if int(f.get("is_indexed", 0)) == 1),
        "root": root_node,
    }


def render_evolution_tree_canvas_html(
    family_details: Dict[str, Any],
    db: PokedexDatabase,
    height_px: int = 640,
) -> str:
    """Return a self-contained HTML/CSS/SVG/JS expandable evolution tree canvas."""
    payload = build_tree_payload(family_details, db)
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=JetBrains+Mono:wght@500;600&display=swap" rel="stylesheet" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: {height_px}px;
    overflow: hidden;
    background: #FAF6EE;
    color: #1F1C18;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    user-select: none;
  }}

  /* Dotted drafting-paper canvas */
  .canvas-shell {{
    position: relative;
    width: 100%;
    height: 100%;
    background-color: #FAF6EE;
    background-image: radial-gradient(#DFD5C5 1.15px, transparent 1.15px);
    background-size: 22px 22px;
    border: 1px solid #E3DACB;
    border-radius: 18px;
    overflow: hidden;
    cursor: grab;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.85), 0 4px 20px rgba(45, 34, 20, 0.05);
  }}
  .canvas-shell.dragging {{ cursor: grabbing; }}

  /* Top Toolbar */
  .toolbar {{
    position: absolute;
    top: 14px;
    left: 14px;
    right: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    pointer-events: none;
    z-index: 30;
  }}
  .toolbar-group {{
    display: flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.94);
    backdrop-filter: blur(8px);
    border: 1px solid #E3DACB;
    border-radius: 12px;
    padding: 5px 8px;
    box-shadow: 0 3px 12px rgba(45, 34, 20, 0.06);
    pointer-events: auto;
  }}
  .tb-title {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 14.5px;
    font-weight: 600;
    color: #1F1C18;
    padding: 0 6px;
    white-space: nowrap;
  }}
  .tb-meta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #847B6F;
    border-left: 1px solid #E6DEC9;
    padding-left: 8px;
    padding-right: 4px;
    white-space: nowrap;
  }}
  .tb-btn {{
    appearance: none;
    border: 1px solid #DED5C5;
    background: #FAF6EE;
    color: #1F1C18;
    font-family: 'DM Sans', sans-serif;
    font-size: 12px;
    font-weight: 600;
    border-radius: 8px;
    padding: 5px 10px;
    cursor: pointer;
    transition: all 0.14s ease;
    white-space: nowrap;
  }}
  .tb-btn:hover {{
    border-color: #B85223;
    color: #B85223;
    background: #FFFBF6;
  }}
  .tb-btn.primary {{
    background: #B85223;
    border-color: #B85223;
    color: #FFFFFF;
  }}
  .tb-btn.primary:hover {{
    background: #9E431B;
    border-color: #9E431B;
    color: #FFFFFF;
  }}
  .zoom-readout {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #5C554B;
    min-width: 42px;
    text-align: center;
  }}

  /* Viewport & World Layer */
  .viewport {{
    position: absolute;
    inset: 0;
    transform-origin: 0 0;
  }}
  .edges-svg {{
    position: absolute;
    top: 0;
    left: 0;
    overflow: visible;
    pointer-events: none;
  }}
  .nodes-layer {{
    position: absolute;
    top: 0;
    left: 0;
  }}

  /* Edge Trigger Pills */
  .edge-pill {{
    position: absolute;
    transform: translate(-50%, -50%);
    background: #FFFFFF;
    border: 1px solid #D9CBB5;
    color: #8A401B;
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
    box-shadow: 0 2px 6px rgba(45, 34, 20, 0.06);
    pointer-events: auto;
    cursor: default;
    z-index: 5;
  }}

  /* Node Cards */
  .node-card {{
    position: absolute;
    background: #FFFFFF;
    border: 1.5px solid #E3DACB;
    border-radius: 16px;
    padding: 10px 12px;
    display: flex;
    align-items: center;
    gap: 10px;
    box-shadow: 0 4px 14px rgba(45, 34, 20, 0.06);
    cursor: pointer;
    transition: box-shadow 0.16s ease, border-color 0.16s ease, transform 0.16s ease;
    z-index: 10;
  }}
  .node-card:hover {{
    border-color: #C99A7A;
    box-shadow: 0 8px 22px rgba(45, 34, 20, 0.11);
    transform: translateY(-1px);
  }}
  .node-card.selected {{
    border-color: #B85223;
    box-shadow: 0 0 0 3px rgba(184, 82, 35, 0.18), 0 8px 24px rgba(45, 34, 20, 0.12);
  }}
  .node-card.kind-form {{
    background: #FFFCF7;
    border-style: dashed;
    border-color: #D5C9B6;
    border-radius: 14px;
    padding: 8px 10px;
  }}
  .node-card.kind-form.selected {{
    border-style: solid;
    border-color: #B85223;
  }}

  .node-thumb-wrap {{
    position: relative;
    width: 68px;
    height: 68px;
    border-radius: 12px;
    background: #F6F1E7;
    border: 1px solid #EBE3D5;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    overflow: hidden;
  }}
  .kind-form .node-thumb-wrap {{
    width: 54px;
    height: 54px;
    border-radius: 10px;
  }}
  .node-thumb-wrap img {{
    width: 92%;
    height: 92%;
    object-fit: contain;
    pointer-events: none;
  }}
  .status-dot {{
    position: absolute;
    top: 4px;
    right: 4px;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    border: 1.5px solid #FFFFFF;
  }}
  .status-dot.indexed {{ background: #1B6B4D; }}
  .status-dot.awaiting {{ background: #D97706; }}

  .node-body {{
    flex: 1;
    min-width: 0;
  }}
  .node-stage-line {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    margin-bottom: 1px;
  }}
  .node-eyebrow {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #847B6F;
  }}
  .node-bst {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 9.5px;
    font-weight: 600;
    color: #5C554B;
    background: #F4EFE5;
    border: 1px solid #E4DBCC;
    border-radius: 999px;
    padding: 1px 6px;
  }}
  .node-name {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 15px;
    font-weight: 600;
    color: #1F1C18;
    line-height: 1.18;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .kind-form .node-name {{
    font-size: 13.5px;
  }}
  .node-types {{
    display: flex;
    gap: 4px;
    flex-wrap: wrap;
    margin-top: 4px;
  }}
  .type-chip {{
    font-size: 9px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 1.5px 6px;
    border-radius: 999px;
  }}
  .node-footer {{
    font-size: 10px;
    color: #847B6F;
    margin-top: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}

  /* Expand / Collapse Handle Pills */
  .branch-toggle {{
    position: absolute;
    z-index: 15;
    appearance: none;
    border-radius: 999px;
    font-family: 'DM Sans', sans-serif;
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 9px;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(45, 34, 20, 0.09);
    transition: all 0.14s ease;
    white-space: nowrap;
  }}
  .branch-toggle.evo-toggle {{
    right: -12px;
    top: 32%;
    transform: translate(50%, -50%);
    background: #FFFFFF;
    color: #B85223;
    border: 1.5px solid #B85223;
  }}
  .branch-toggle.evo-toggle:hover {{
    background: #B85223;
    color: #FFFFFF;
  }}
  .branch-toggle.forms-toggle {{
    right: 12px;
    bottom: -12px;
    background: #F4EFE5;
    color: #5C554B;
    border: 1.5px solid #CBBFA9;
  }}
  .branch-toggle.forms-toggle.open {{
    background: #B85223;
    border-color: #B85223;
    color: #FFFFFF;
  }}
  .branch-toggle.forms-toggle:hover {{
    border-color: #B85223;
    color: #B85223;
  }}
  .branch-toggle.forms-toggle.open:hover {{
    color: #FFFFFF;
    background: #9E431B;
  }}

  /* Legend */
  .legend {{
    position: absolute;
    left: 14px;
    bottom: 14px;
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(8px);
    border: 1px solid #E3DACB;
    border-radius: 12px;
    padding: 7px 12px;
    display: flex;
    align-items: center;
    gap: 14px;
    font-size: 11px;
    color: #5C554B;
    box-shadow: 0 3px 12px rgba(45, 34, 20, 0.05);
    z-index: 25;
  }}
  .leg-item {{ display: flex; align-items: center; gap: 5px; white-space: nowrap; }}
  .leg-line-solid {{ width: 20px; height: 2.5px; background: #B85223; border-radius: 2px; }}
  .leg-line-dashed {{ width: 20px; height: 0; border-top: 2px dashed #A3947E; }}
  .leg-dot {{ width: 8px; height: 8px; border-radius: 50%; }}

  /* Floating Inspector Panel */
  .inspector {{
    position: absolute;
    right: 14px;
    bottom: 14px;
    width: 300px;
    max-height: calc(100% - 82px);
    overflow-y: auto;
    background: rgba(255, 255, 255, 0.96);
    backdrop-filter: blur(10px);
    border: 1px solid #E3DACB;
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: 0 10px 28px rgba(45, 34, 20, 0.12);
    z-index: 30;
    display: none;
  }}
  .inspector.visible {{ display: block; }}
  .ins-header {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
  }}
  .ins-close {{
    appearance: none;
    border: none;
    background: #F4EFE5;
    color: #5C554B;
    width: 24px;
    height: 24px;
    border-radius: 50%;
    cursor: pointer;
    font-size: 13px;
    font-weight: 700;
    flex-shrink: 0;
  }}
  .ins-close:hover {{ background: #E9DEC9; color: #1F1C18; }}
  .ins-top {{
    display: flex;
    align-items: center;
    gap: 11px;
    margin-bottom: 10px;
  }}
  .ins-img {{
    width: 66px;
    height: 66px;
    border-radius: 12px;
    background: #F6F1E7;
    border: 1px solid #EBE3D5;
    object-fit: contain;
    padding: 4px;
    flex-shrink: 0;
  }}
  .ins-name {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 17px;
    font-weight: 600;
    line-height: 1.15;
    color: #1F1C18;
  }}
  .ins-sub {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    color: #847B6F;
    margin-top: 2px;
  }}
  .ins-pill {{
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    margin-top: 4px;
  }}
  .ins-pill.indexed {{ background: #E6F3ED; color: #1B6B4D; border: 1px solid #B8DCCB; }}
  .ins-pill.awaiting {{ background: #FDF2DE; color: #965708; border: 1px solid #EED29E; }}
  .ins-stats {{
    margin-top: 10px;
    border-top: 1px solid #EFE8DB;
    padding-top: 8px;
  }}
  .ins-stat-row {{
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 10.5px;
    margin: 4px 0;
  }}
  .ins-stat-lbl {{
    width: 28px;
    font-family: 'JetBrains Mono', monospace;
    color: #847B6F;
    font-weight: 600;
  }}
  .ins-stat-val {{
    width: 26px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    color: #1F1C18;
    font-weight: 600;
  }}
  .ins-bar-bg {{
    flex: 1;
    height: 6px;
    background: #EFE9DD;
    border-radius: 999px;
    overflow: hidden;
  }}
  .ins-bar-fill {{ height: 100%; border-radius: 999px; }}
  .ins-meta {{
    font-size: 11px;
    color: #5C554B;
    line-height: 1.45;
    margin-top: 9px;
    border-top: 1px solid #EFE8DB;
    padding-top: 8px;
  }}
  .ins-desc {{
    font-size: 11px;
    color: #847B6F;
    font-style: italic;
    margin-top: 7px;
    padding-left: 8px;
    border-left: 2px solid #E3DACB;
    line-height: 1.42;
  }}
</style>
</head>
<body>
<div class="canvas-shell" id="shell">
  <!-- Toolbar -->
  <div class="toolbar">
    <div class="toolbar-group">
      <span class="tb-title" id="familyTitle"></span>
      <span class="tb-meta" id="familyMeta"></span>
    </div>
    <div class="toolbar-group">
      <button class="tb-btn primary" id="btnExpandForms" title="Expand all regional & alternate forms">Expand All Forms</button>
      <button class="tb-btn" id="btnCollapseForms" title="Show evolution spine only">Spine Only</button>
      <button class="tb-btn" id="btnZoomOut" title="Zoom out">−</button>
      <span class="zoom-readout" id="zoomReadout">100%</span>
      <button class="tb-btn" id="btnZoomIn" title="Zoom in">+</button>
      <button class="tb-btn" id="btnFit" title="Fit tree to canvas">Fit</button>
    </div>
  </div>

  <!-- Pan & Zoom Viewport -->
  <div class="viewport" id="viewport">
    <svg class="edges-svg" id="edgesSvg">
      <defs>
        <marker id="arrow-evo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#B85223"></path>
        </marker>
      </defs>
    </svg>
    <div class="nodes-layer" id="nodesLayer"></div>
  </div>

  <!-- Legend -->
  <div class="legend">
    <span class="leg-item"><span class="leg-line-solid"></span> Evolution</span>
    <span class="leg-item"><span class="leg-line-dashed"></span> Alt Form</span>
    <span class="leg-item"><span class="leg-dot" style="background:#1B6B4D;"></span> Indexed</span>
    <span class="leg-item"><span class="leg-dot" style="background:#D97706;"></span> Awaiting</span>
    <span class="leg-item" style="color:#847B6F;">Drag to pan · Scroll to zoom · Click node for details</span>
  </div>

  <!-- Floating Inspector -->
  <div class="inspector" id="inspector"></div>
</div>

<script>
const DATA = {payload_json};

const STAT_COLORS = {{
  HP: "#2E7D5B",
  ATK: "#C96A3B",
  DEF: "#C49A3A",
  SPA: "#4C7EA8",
  SPD: "#7A639B",
  SPE: "#B85C7E",
}};

const SPECIES_W = 246;
const SPECIES_H = 114;
const FORM_W = 216;
const FORM_H = 88;
const EVO_COL_GAP = 148;
const FORM_COL_GAP = 108;
const V_GAP_EVO = 36;
const V_GAP_FORM = 16;

// Track expand state per species node
const evoExpanded = new Map();
const formsExpanded = new Map();
let selectedNodeId = DATA.root ? DATA.root.id : null;

function initState(node) {{
  evoExpanded.set(node.id, true);
  formsExpanded.set(node.id, false);
  (node.children || []).forEach(initState);
}}
initState(DATA.root);

// Pan & Zoom state
let scale = 1;
let panX = 40;
let panY = 60;
let isDragging = false;
let dragStartX = 0;
let dragStartY = 0;
let panStartX = 0;
let panStartY = 0;

const shell = document.getElementById("shell");
const viewport = document.getElementById("viewport");
const edgesSvg = document.getElementById("edgesSvg");
const nodesLayer = document.getElementById("nodesLayer");
const inspector = document.getElementById("inspector");
const zoomReadout = document.getElementById("zoomReadout");

document.getElementById("familyTitle").textContent = DATA.family_label;
document.getElementById("familyMeta").textContent =
  `${{DATA.total_species}} species · ${{DATA.indexed_forms}}/${{DATA.total_forms}} indexed`;

function applyTransform() {{
  viewport.style.transform = `translate(${{panX}}px, ${{panY}}px) scale(${{scale}})`;
  zoomReadout.textContent = `${{Math.round(scale * 100)}}%`;
}}

function escapeHtml(str) {{
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}}

function getVisibleChildren(speciesNode) {{
  const list = [];
  if (evoExpanded.get(speciesNode.id) !== false) {{
    (speciesNode.children || []).forEach(ch => {{
      list.push({{ type: "evo", node: ch }});
    }});
  }}
  if (formsExpanded.get(speciesNode.id) === true) {{
    (speciesNode.alt_forms || []).forEach(af => {{
      list.push({{
        type: "form",
        node: {{
          id: `form-${{af.form_id}}`,
          kind: "form",
          parent_species_name: speciesNode.display_name,
          form: af,
        }}
      }});
    }});
  }}
  return list;
}}

function computeSubtreeHeight(itemNode) {{
  if (itemNode.kind === "form") return FORM_H;
  const kids = getVisibleChildren(itemNode);
  if (kids.length === 0) return SPECIES_H;

  let total = 0;
  kids.forEach((k, i) => {{
    total += computeSubtreeHeight(k.node);
    if (i > 0) {{
      const prevType = kids[i - 1].type;
      total += (k.type === "form" && prevType === "form") ? V_GAP_FORM : V_GAP_EVO;
    }}
  }});
  return Math.max(SPECIES_H, total);
}}

function layoutTree() {{
  const positionedNodes = [];
  const edges = [];
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;

  function place(node, x, centerY, kind, edgeInfo) {{
    const w = kind === "form" ? FORM_W : SPECIES_W;
    const h = kind === "form" ? FORM_H : SPECIES_H;
    const y = centerY - h / 2;

    const record = {{ node, x, y, w, h, cx: x + w / 2, cy: centerY, kind }};
    positionedNodes.push(record);
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x + w);
    maxY = Math.max(maxY, y + h);

    if (edgeInfo) {{
      edges.push({{
        ...edgeInfo,
        x1: edgeInfo.parent.x + edgeInfo.parent.w,
        y1: edgeInfo.edgeType === "form"
          ? edgeInfo.parent.y + edgeInfo.parent.h * 0.72
          : edgeInfo.parent.cy,
        x2: x,
        y2: centerY,
      }});
    }}

    if (kind === "species") {{
      const kids = getVisibleChildren(node);
      if (kids.length === 0) return;

      const heights = kids.map(k => computeSubtreeHeight(k.node));
      let totalH = 0;
      kids.forEach((k, i) => {{
        totalH += heights[i];
        if (i > 0) {{
          totalH += (k.type === "form" && kids[i - 1].type === "form") ? V_GAP_FORM : V_GAP_EVO;
        }}
      }});

      let cursorY = centerY - totalH / 2;
      kids.forEach((k, i) => {{
        const childCenterY = cursorY + heights[i] / 2;
        const colGap = k.type === "form" ? FORM_COL_GAP : EVO_COL_GAP;
        place(
          k.node,
          x + w + colGap,
          childCenterY,
          k.type === "form" ? "form" : "species",
          {{
            parent: record,
            edgeType: k.type,
            label: k.type === "evo" ? k.node.trigger_short : "",
            fullTriggers: k.type === "evo" ? (k.node.triggers || []).join(" / ") : "Alternate Form",
          }}
        );
        cursorY += heights[i];
        if (i < kids.length - 1) {{
          cursorY += (kids[i + 1].type === "form" && k.type === "form") ? V_GAP_FORM : V_GAP_EVO;
        }}
      }});
    }}
  }}

  const rootH = computeSubtreeHeight(DATA.root);
  place(DATA.root, 0, rootH / 2, "species", null);

  return {{
    nodes: positionedNodes,
    edges,
    bounds: {{ minX, minY, maxX, maxY, width: maxX - minX, height: maxY - minY }},
  }};
}}

let currentNodesById = new Map();
let lastBounds = null;

function renderInspector(record) {{
  if (!record) {{
    inspector.classList.remove("visible");
    return;
  }}
  const isForm = record.kind === "form";
  const f = isForm ? record.node.form : record.node.primary_form;
  if (!f) {{
    inspector.classList.remove("visible");
    return;
  }}

  const statusCls = f.is_indexed ? "indexed" : "awaiting";
  const statusTxt = f.is_indexed
    ? `Indexed (${{f.vector_count || 3}} vectors)`
    : "Awaiting Image";

  const typesHtml = (f.types || []).map(t =>
    `<span class="type-chip" style="background:${{t.bg}};color:${{t.fg}};">${{escapeHtml(t.name)}}</span>`
  ).join("");

  const statsHtml = Object.entries(f.stats || {{}}).map(([k, v]) => {{
    const pct = Math.min(100, Math.round((v / 180) * 100));
    return `
      <div class="ins-stat-row">
        <span class="ins-stat-lbl">${{k}}</span>
        <span class="ins-stat-val">${{v}}</span>
        <div class="ins-bar-bg">
          <div class="ins-bar-fill" style="width:${{pct}}%;background:${{STAT_COLORS[k] || '#B85223'}};"></div>
        </div>
      </div>`;
  }}).join("");

  const trigText = isForm
    ? `Alternate form of ${{escapeHtml(record.node.parent_species_name)}}`
    : (record.node.triggers || []).join(" / ");

  inspector.innerHTML = `
    <div class="ins-header">
      <div class="ins-top">
        ${{f.image_src ? `<img class="ins-img" src="${{f.image_src}}" alt="${{escapeHtml(f.display_name)}}" />` : `<div class="ins-img"></div>`}}
        <div>
          <div class="ins-name">${{escapeHtml(f.display_name)}}</div>
          <div class="ins-sub">#${{f.form_id}} · ${{escapeHtml(f.region)}} · Stage ${{f.stage_order}}</div>
          <span class="ins-pill ${{statusCls}}">${{statusTxt}}</span>
        </div>
      </div>
      <button class="ins-close" id="insCloseBtn" title="Close">×</button>
    </div>
    <div class="node-types" style="margin-top:2px;">
      ${{typesHtml}}
      <span class="node-bst">BST ${{f.bst}}</span>
    </div>
    <div class="ins-stats">${{statsHtml}}</div>
    <div class="ins-meta">
      <div><strong>Trigger:</strong> ${{escapeHtml(trigText)}}</div>
      <div><strong>Body:</strong> ${{f.height_m}}m · ${{f.weight_kg}}kg</div>
      <div><strong>Abilities:</strong> ${{escapeHtml(f.abilities)}}</div>
      <div><strong>Slug:</strong> <code style="font-family:JetBrains Mono,monospace;font-size:10px;">${{escapeHtml(f.form_name)}}</code></div>
    </div>
    ${{f.description ? `<div class="ins-desc">"${{escapeHtml(f.description)}}"</div>` : ""}}
  `;
  inspector.classList.add("visible");
  document.getElementById("insCloseBtn").onclick = (ev) => {{
    ev.stopPropagation();
    selectedNodeId = null;
    inspector.classList.remove("visible");
    nodesLayer.querySelectorAll(".node-card").forEach(el => el.classList.remove("selected"));
  }};
}}

function renderTree(shouldFit = false) {{
  const {{ nodes, edges, bounds }} = layoutTree();
  lastBounds = bounds;
  currentNodesById = new Map();

  // Clear previous SVG paths (keep <defs>)
  const defs = edgesSvg.querySelector("defs");
  edgesSvg.innerHTML = "";
  edgesSvg.appendChild(defs);
  nodesLayer.innerHTML = "";

  const svgPad = 400;
  edgesSvg.setAttribute("width", Math.max(1200, bounds.width + svgPad * 2));
  edgesSvg.setAttribute("height", Math.max(800, bounds.height + svgPad * 2));

  // Draw smooth Bezier connectors + trigger pills
  edges.forEach(edge => {{
    const dx = Math.max(46, (edge.x2 - edge.x1) * 0.52);
    const d = `M ${{edge.x1}} ${{edge.y1}} C ${{edge.x1 + dx}} ${{edge.y1}}, ${{edge.x2 - dx}} ${{edge.y2}}, ${{edge.x2}} ${{edge.y2}}`;

    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");

    if (edge.edgeType === "evo") {{
      path.setAttribute("stroke", "#B85223");
      path.setAttribute("stroke-width", "2.4");
      path.setAttribute("stroke-linecap", "round");
      path.setAttribute("marker-end", "url(#arrow-evo)");
    }} else {{
      path.setAttribute("stroke", "#B4A690");
      path.setAttribute("stroke-width", "1.7");
      path.setAttribute("stroke-dasharray", "5 4");
      path.setAttribute("stroke-linecap", "round");
    }}
    edgesSvg.appendChild(path);

    // Subtle start port dot
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("cx", edge.x1);
    dot.setAttribute("cy", edge.y1);
    dot.setAttribute("r", edge.edgeType === "evo" ? "4" : "3.2");
    dot.setAttribute("fill", edge.edgeType === "evo" ? "#B85223" : "#B4A690");
    dot.setAttribute("stroke", "#FAF6EE");
    dot.setAttribute("stroke-width", "1.5");
    edgesSvg.appendChild(dot);

    if (edge.label) {{
      const pill = document.createElement("div");
      pill.className = "edge-pill";
      pill.style.left = `${{(edge.x1 + edge.x2) / 2}}px`;
      pill.style.top = `${{(edge.y1 + edge.y2) / 2}}px`;
      pill.title = edge.fullTriggers;
      pill.textContent = edge.label;
      nodesLayer.appendChild(pill);
    }}
  }});

  // Draw node cards
  nodes.forEach(rec => {{
    currentNodesById.set(rec.node.id, rec);
    const isForm = rec.kind === "form";
    const f = isForm ? rec.node.form : rec.node.primary_form;

    const card = document.createElement("div");
    card.className = `node-card kind-${{rec.kind}}${{selectedNodeId === rec.node.id ? " selected" : ""}}`;
    card.style.left = `${{rec.x}}px`;
    card.style.top = `${{rec.y}}px`;
    card.style.width = `${{rec.w}}px`;
    card.style.height = `${{rec.h}}px`;

    const typesHtml = (f && f.types ? f.types : []).map(t =>
      `<span class="type-chip" style="background:${{t.bg}};color:${{t.fg}};">${{escapeHtml(t.name)}}</span>`
    ).join("");

    const eyebrow = isForm
      ? `FORM · #${{f.form_id}}`
      : `STAGE ${{rec.node.stage_order}} · #${{f ? f.form_id : rec.node.species_id}}`;

    const footer = isForm
      ? `${{f.height_m}}m · ${{f.weight_kg}}kg`
      : `${{escapeHtml(rec.node.region)}} · ${{f && f.is_indexed ? "Indexed" : "Awaiting"}}`;

    card.innerHTML = `
      <div class="node-thumb-wrap">
        ${{f && f.image_src ? `<img src="${{f.image_src}}" alt="${{escapeHtml(rec.node.display_name || f.display_name)}}" />` : ""}}
        <span class="status-dot ${{f && f.is_indexed ? "indexed" : "awaiting"}}"></span>
      </div>
      <div class="node-body">
        <div class="node-stage-line">
          <span class="node-eyebrow">${{escapeHtml(eyebrow)}}</span>
          ${{f ? `<span class="node-bst">BST ${{f.bst}}</span>` : ""}}
        </div>
        <div class="node-name" title="${{escapeHtml(isForm ? f.display_name : rec.node.display_name)}}">
          ${{escapeHtml(isForm ? f.display_name : rec.node.display_name)}}
        </div>
        <div class="node-types">${{typesHtml}}</div>
        <div class="node-footer">${{escapeHtml(footer)}}</div>
      </div>
    `;

    card.addEventListener("click", (ev) => {{
      ev.stopPropagation();
      selectedNodeId = rec.node.id;
      nodesLayer.querySelectorAll(".node-card").forEach(el => el.classList.remove("selected"));
      card.classList.add("selected");
      renderInspector(rec);
    }});

    // Expand/Collapse handle for evolution children
    if (!isForm && (rec.node.children || []).length > 0) {{
      const isOpen = evoExpanded.get(rec.node.id) !== false;
      const btn = document.createElement("button");
      btn.className = "branch-toggle evo-toggle";
      btn.textContent = isOpen ? "−" : `+${{rec.node.children.length}}`;
      btn.title = isOpen ? "Collapse evolution branch" : "Expand evolution branch";
      btn.addEventListener("click", (ev) => {{
        ev.stopPropagation();
        evoExpanded.set(rec.node.id, !isOpen);
        renderTree(false);
      }});
      card.appendChild(btn);
    }}

    // Expand/Collapse handle for alternate/regional forms
    if (!isForm && (rec.node.alt_forms || []).length > 0) {{
      const isOpen = formsExpanded.get(rec.node.id) === true;
      const count = rec.node.alt_forms.length;
      const fBtn = document.createElement("button");
      fBtn.className = `branch-toggle forms-toggle${{isOpen ? " open" : ""}}`;
      fBtn.textContent = isOpen ? `Hide ${{count}} Forms` : `+ ${{count}} Form${{count === 1 ? "" : "s"}}`;
      fBtn.title = isOpen ? "Collapse alternate & regional forms" : "Expand all alternate & regional forms on canvas";
      fBtn.addEventListener("click", (ev) => {{
        ev.stopPropagation();
        formsExpanded.set(rec.node.id, !isOpen);
        renderTree(true);
      }});
      card.appendChild(fBtn);
    }}

    nodesLayer.appendChild(card);
  }});

  if (selectedNodeId && currentNodesById.has(selectedNodeId)) {{
    renderInspector(currentNodesById.get(selectedNodeId));
  }}

  if (shouldFit) {{
    fitToView();
  }} else {{
    applyTransform();
  }}
}}

function fitToView() {{
  if (!lastBounds) return;
  const cw = shell.clientWidth || 1000;
  const ch = shell.clientHeight || 600;
  const padLeft = 48;
  const padRight = inspector.classList.contains("visible") ? 330 : 48;
  const padTop = 76;
  const padBottom = 64;

  const availW = Math.max(240, cw - padLeft - padRight);
  const availH = Math.max(200, ch - padTop - padBottom);
  const bw = Math.max(1, lastBounds.width);
  const bh = Math.max(1, lastBounds.height);

  scale = Math.max(0.28, Math.min(1.08, Math.min(availW / bw, availH / bh)));
  panX = padLeft + (availW - bw * scale) / 2 - lastBounds.minX * scale;
  panY = padTop + (availH - bh * scale) / 2 - lastBounds.minY * scale;
  applyTransform();
}}

// Pan with mouse drag
shell.addEventListener("mousedown", (e) => {{
  if (e.target.closest(".node-card") || e.target.closest(".toolbar-group") || e.target.closest(".inspector") || e.target.closest(".branch-toggle")) {{
    return;
  }}
  isDragging = true;
  dragStartX = e.clientX;
  dragStartY = e.clientY;
  panStartX = panX;
  panStartY = panY;
  shell.classList.add("dragging");
}});

window.addEventListener("mousemove", (e) => {{
  if (!isDragging) return;
  panX = panStartX + (e.clientX - dragStartX);
  panY = panStartY + (e.clientY - dragStartY);
  applyTransform();
}});

window.addEventListener("mouseup", () => {{
  isDragging = false;
  shell.classList.remove("dragging");
}});

// Zoom with scroll wheel centered on pointer
shell.addEventListener("wheel", (e) => {{
  if (e.target.closest(".inspector")) return;
  e.preventDefault();
  const rect = shell.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  const prevScale = scale;
  const factor = e.deltaY < 0 ? 1.1 : 0.9;
  scale = Math.max(0.22, Math.min(2.2, scale * factor));
  panX = mx - (mx - panX) * (scale / prevScale);
  panY = my - (my - panY) * (scale / prevScale);
  applyTransform();
}}, {{ passive: false }});

// Toolbar actions
function setAllForms(openState, node) {{
  formsExpanded.set(node.id, openState);
  if (openState) evoExpanded.set(node.id, true);
  (node.children || []).forEach(ch => setAllForms(openState, ch));
}}

document.getElementById("btnExpandForms").onclick = () => {{
  setAllForms(true, DATA.root);
  renderTree(true);
}};
document.getElementById("btnCollapseForms").onclick = () => {{
  setAllForms(false, DATA.root);
  renderTree(true);
}};
document.getElementById("btnZoomIn").onclick = () => {{
  const rect = shell.getBoundingClientRect();
  const mx = rect.width / 2, my = rect.height / 2;
  const prev = scale;
  scale = Math.min(2.2, scale * 1.2);
  panX = mx - (mx - panX) * (scale / prev);
  panY = my - (my - panY) * (scale / prev);
  applyTransform();
}};
document.getElementById("btnZoomOut").onclick = () => {{
  const rect = shell.getBoundingClientRect();
  const mx = rect.width / 2, my = rect.height / 2;
  const prev = scale;
  scale = Math.max(0.22, scale / 1.2);
  panX = mx - (mx - panX) * (scale / prev);
  panY = my - (my - panY) * (scale / prev);
  applyTransform();
}};
document.getElementById("btnFit").onclick = fitToView;
window.addEventListener("resize", fitToView);

// Initial render with clean spine + fitted view
renderTree(true);
</script>
</body>
</html>
"""
