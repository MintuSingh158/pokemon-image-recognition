"""Parallel PokéAPI v2 evolution-family and alternate-form crawler."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

POKEAPI_BASE_URL = "https://pokeapi.co/api/v2"
MAX_WORKERS = 8
REQUEST_TIMEOUT = 15

GENERATION_TO_REGION: Dict[str, str] = {
    "generation-i": "Kanto",
    "generation-ii": "Johto",
    "generation-iii": "Hoenn",
    "generation-iv": "Sinnoh",
    "generation-v": "Unova",
    "generation-vi": "Kalos",
    "generation-vii": "Alola",
    "generation-viii": "Galar",
    "generation-ix": "Paldea",
}


class PokeAPIError(Exception):
    """Raised when PokéAPI lookup or crawling fails."""


def sanitize_query(user_input: str) -> str:
    """Sanitize a Pokémon name or numeric ID for PokéAPI v2 requests."""
    cleaned = str(user_input or "").strip().lower()
    cleaned = re.sub(r"\s+", "-", cleaned)
    cleaned = re.sub(r"[^a-z0-9\-]", "", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
    if not cleaned:
        raise PokeAPIError("Please enter a valid Pokémon name or Pokédex ID.")
    return cleaned


def _extract_id_from_url(url: str) -> int:
    """Parse trailing integer ID from a PokéAPI resource URL."""
    parts = [p for p in url.rstrip("/").split("/") if p]
    for part in reversed(parts):
        if part.isdigit():
            return int(part)
    raise PokeAPIError(f"Could not extract numeric ID from URL: {url}")


def _pretty_slug(slug: Optional[str]) -> str:
    """Convert a PokéAPI hyphenated slug into readable Title Case."""
    if not slug:
        return ""
    return slug.replace("-", " ").title()


def _clean_flavor_text(text: str) -> str:
    """Normalize PokéAPI flavor text whitespace and control characters."""
    cleaned = text.replace("\f", " ").replace("\n", " ").replace("\r", " ")
    cleaned = cleaned.replace("\u00ad", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _pick_english_flavor_text(entries: List[Dict[str, Any]]) -> str:
    """Select the cleanest recent English Pokédex entry."""
    english = [
        _clean_flavor_text(e.get("flavor_text", ""))
        for e in entries
        if e.get("language", {}).get("name") == "en" and e.get("flavor_text")
    ]
    if not english:
        return "No Pokédex description available."
    return english[-1]


def _format_single_evolution_detail(detail: Dict[str, Any]) -> str:
    """Turn a single PokéAPI evolution_details dict into a compact trigger label."""
    parts: List[str] = []
    trigger = (detail.get("trigger") or {}).get("name") or ""

    item = (detail.get("item") or {}).get("name")
    held_item = (detail.get("held_item") or {}).get("name")
    trade_species = (detail.get("trade_species") or {}).get("name")
    known_move = (detail.get("known_move") or {}).get("name")
    known_move_type = (detail.get("known_move_type") or {}).get("name")
    location = (detail.get("location") or {}).get("name")
    time_of_day = detail.get("time_of_day") or ""
    min_level = detail.get("min_level")
    min_happiness = detail.get("min_happiness")
    min_affection = detail.get("min_affection")
    min_beauty = detail.get("min_beauty")
    needs_rain = bool(detail.get("needs_overworld_rain"))
    turn_upside_down = bool(detail.get("turn_upside_down"))
    gender = detail.get("gender")
    rel_stats = detail.get("relative_physical_stats")
    party_species = (detail.get("party_species") or {}).get("name")
    party_type = (detail.get("party_type") or {}).get("name")

    if trigger == "use-item" and item:
        parts.append(_pretty_slug(item))
    elif trigger == "trade":
        if trade_species:
            parts.append(f"Trade for {_pretty_slug(trade_species)}")
        elif held_item:
            parts.append(f"Trade holding {_pretty_slug(held_item)}")
        else:
            parts.append("Trade")
    elif trigger == "shed":
        parts.append("Empty Party Slot + Poké Ball")
    elif trigger == "spin":
        parts.append("Spin w/ Sweet")
    elif trigger == "tower-of-darkness":
        parts.append("Tower of Darkness")
    elif trigger == "tower-of-waters":
        parts.append("Tower of Waters")
    elif trigger == "three-critical-hits":
        parts.append("3 Critical Hits")
    elif trigger == "take-damage":
        parts.append("Take Damage + Area")
    elif trigger == "agile-style-move":
        parts.append("Agile Style Move")
    elif trigger == "strong-style-move":
        parts.append("Strong Style Move")
    elif trigger == "recoil-damage":
        parts.append("Recoil Damage")

    if min_level is not None:
        parts.append(f"Lv. {min_level}")
    if min_happiness is not None:
        parts.append("High Friendship")
    if min_affection is not None:
        parts.append("High Affection")
    if min_beauty is not None:
        parts.append("High Beauty")
    if known_move:
        parts.append(f"Know {_pretty_slug(known_move)}")
    if known_move_type:
        parts.append(f"{_pretty_slug(known_move_type)} Move")
    if held_item and trigger != "trade":
        parts.append(f"Hold {_pretty_slug(held_item)}")
    if location:
        parts.append(f"At {_pretty_slug(location)}")
    if time_of_day:
        parts.append(_pretty_slug(time_of_day))
    if needs_rain:
        parts.append("In Rain")
    if turn_upside_down:
        parts.append("Upside Down")
    if gender == 1:
        parts.append("Female")
    elif gender == 2:
        parts.append("Male")
    if rel_stats == 1:
        parts.append("Atk > Def")
    elif rel_stats == -1:
        parts.append("Atk < Def")
    elif rel_stats == 0:
        parts.append("Atk = Def")
    if party_species:
        parts.append(f"{_pretty_slug(party_species)} in Party")
    if party_type:
        parts.append(f"{_pretty_slug(party_type)} in Party")

    if not parts:
        return _pretty_slug(trigger) if trigger else "Level Up"
    return " + ".join(parts)


def format_evolution_triggers(evolution_details: List[Dict[str, Any]]) -> List[str]:
    """Deduplicate and condense a list of evolution trigger conditions."""
    seen: set[str] = set()
    labels: List[str] = []
    for detail in evolution_details or []:
        label = _format_single_evolution_detail(detail)
        if label and label not in seen:
            seen.add(label)
            labels.append(label)
    if not labels:
        return ["Base Stage"]
    # Prioritize concise universal triggers (stones, levels, friendship, trade) before location-only entries
    labels.sort(key=lambda lbl: (lbl.startswith("At "), len(lbl)))
    return labels


def _extract_best_sprite_url(sprites: Dict[str, Any]) -> Optional[str]:
    """Apply fallback priority: official-artwork -> home -> front_default."""
    other = sprites.get("other") or {}
    official = (other.get("official-artwork") or {}).get("front_default")
    if official:
        return official
    home = (other.get("home") or {}).get("front_default")
    if home:
        return home
    return sprites.get("front_default")


class PokeAPIClient:
    """Thread-safe pooled HTTP client for parallel PokéAPI v2 crawling."""

    def __init__(self, max_workers: int = MAX_WORKERS, timeout: int = REQUEST_TIMEOUT) -> None:
        self.base_url = POKEAPI_BASE_URL
        self.max_workers = max_workers
        self.timeout = timeout
        self.session = self._build_session()

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=3,
            connect=3,
            read=3,
            backoff_factor=0.35,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(
            pool_connections=16,
            pool_maxsize=16,
            max_retries=retry,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(
            {
                "User-Agent": "PokedexEvolutionBuilder/1.0 (+https://pokeapi.co)",
                "Accept": "application/json",
            }
        )
        return session

    def _get_json(self, url: str) -> Dict[str, Any]:
        try:
            resp = self.session.get(url, timeout=self.timeout)
        except requests.RequestException as exc:
            raise PokeAPIError(f"Network error contacting PokéAPI: {exc}") from exc

        if resp.status_code == 404:
            raise PokeAPIError(f"Pokémon resource not found at {url}")
        if resp.status_code >= 400:
            raise PokeAPIError(f"PokéAPI returned HTTP {resp.status_code} for {url}")
        try:
            return resp.json()
        except ValueError as exc:
            raise PokeAPIError(f"Invalid JSON received from {url}") from exc

    def download_image(self, url: str) -> Image.Image:
        """Download an official sprite/artwork URL into a PIL Image."""
        if not url:
            raise PokeAPIError("No official artwork URL available for this form.")
        try:
            resp = self.session.get(url, timeout=self.timeout)
            resp.raise_for_status()
            image = Image.open(BytesIO(resp.content))
            image.load()
            return image
        except Exception as exc:
            raise PokeAPIError(f"Failed to download image from {url}: {exc}") from exc

    def _walk_chain(
        self,
        node: Dict[str, Any],
        stage_order: int,
        parent_species_id: Optional[int],
        collected_species: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Recursively traverse evolution_chain nodes for linear and split trees."""
        species_info = node["species"]
        species_url = species_info["url"]
        species_id = _extract_id_from_url(species_url)
        species_name = species_info["name"]

        evo_details = node.get("evolution_details") or []
        triggers = (
            format_evolution_triggers(evo_details)
            if parent_species_id is not None
            else ["Base Stage"]
        )

        collected_species.append(
            {
                "species_id": species_id,
                "species_name": species_name,
                "species_url": species_url,
                "stage_order": stage_order,
                "parent_species_id": parent_species_id,
                "triggers": triggers,
            }
        )

        children_trees: List[Dict[str, Any]] = []
        for child in node.get("evolves_to") or []:
            children_trees.append(
                self._walk_chain(
                    node=child,
                    stage_order=stage_order + 1,
                    parent_species_id=species_id,
                    collected_species=collected_species,
                )
            )

        return {
            "species_id": species_id,
            "species_name": species_name,
            "stage_order": stage_order,
            "parent_species_id": parent_species_id,
            "triggers": triggers,
            "children": children_trees,
        }

    def _parse_species_payload(self, item: Dict[str, Any], data: Dict[str, Any]) -> Dict[str, Any]:
        gen_name = (data.get("generation") or {}).get("name", "")
        region = GENERATION_TO_REGION.get(gen_name, _pretty_slug(gen_name) or "Unknown")
        description = _pick_english_flavor_text(data.get("flavor_text_entries") or [])

        varieties: List[Dict[str, Any]] = []
        for variety in data.get("varieties") or []:
            pokemon_ref = variety.get("pokemon") or {}
            var_name = pokemon_ref.get("name")
            var_url = pokemon_ref.get("url")
            if var_name and var_url:
                varieties.append(
                    {
                        "form_name": var_name,
                        "form_url": var_url,
                        "is_default": bool(variety.get("is_default")),
                        "species_id": item["species_id"],
                    }
                )

        return {
            "species_id": item["species_id"],
            "species_name": item["species_name"],
            "stage_order": item["stage_order"],
            "parent_species_id": item["parent_species_id"],
            "triggers": item["triggers"],
            "region": region,
            "description": description,
            "varieties": varieties,
        }

    def _fetch_species_payload(self, item: Dict[str, Any]) -> Dict[str, Any]:
        return self._parse_species_payload(item, self._get_json(item["species_url"]))

    def _fetch_form_payload(self, variety: Dict[str, Any]) -> Dict[str, Any]:
        primary_url = variety.get("form_url") or f"{self.base_url}/pokemon/{variety['form_name']}/"
        data = self._get_json(primary_url)
        if "id" not in data:
            fallback_url = f"{self.base_url}/pokemon/{variety['form_name']}/"
            data = self._get_json(fallback_url)
        if "id" not in data:
            raise PokeAPIError(f"Malformed PokéAPI payload for '{variety['form_name']}' (missing 'id').")

        # Types ordered by slot
        raw_types = sorted(data.get("types") or [], key=lambda t: t.get("slot", 99))
        type_names = [t["type"]["name"].title() for t in raw_types if t.get("type")]
        type_1 = type_names[0] if len(type_names) >= 1 else None
        type_2 = type_names[1] if len(type_names) >= 2 else None

        # Base stats map
        stats_map: Dict[str, int] = {
            s["stat"]["name"]: int(s["base_stat"])
            for s in (data.get("stats") or [])
            if s.get("stat")
        }

        # Abilities ordered by slot
        raw_abilities = sorted(data.get("abilities") or [], key=lambda a: a.get("slot", 99))
        ability_parts: List[str] = []
        for ab in raw_abilities:
            ab_name = _pretty_slug((ab.get("ability") or {}).get("name"))
            if not ab_name:
                continue
            if ab.get("is_hidden"):
                ability_parts.append(f"{ab_name} (Hidden)")
            else:
                ability_parts.append(ab_name)

        return {
            "form_id": int(data["id"]),
            "species_id": int(variety["species_id"]),
            "form_name": str(data["name"]),
            "is_default": 1 if variety.get("is_default") else 0,
            "type_1": type_1,
            "type_2": type_2,
            "hp": stats_map.get("hp", 0),
            "attack": stats_map.get("attack", 0),
            "defense": stats_map.get("defense", 0),
            "sp_atk": stats_map.get("special-attack", 0),
            "sp_def": stats_map.get("special-defense", 0),
            "speed": stats_map.get("speed", 0),
            "height_m": round(float(data.get("height", 0)) / 10.0, 2),
            "weight_kg": round(float(data.get("weight", 0)) / 10.0, 2),
            "abilities": ", ".join(ability_parts),
            "official_sprite_url": _extract_best_sprite_url(data.get("sprites") or {}),
        }

    def crawl_family(self, user_input: str) -> Dict[str, Any]:
        """Crawl an entire evolution family and all regional/alternate forms in parallel."""
        t0 = time.perf_counter()
        query = sanitize_query(user_input)

        # Step a: Fetch /pokemon/{query} -> species.url (with species fallback for form-locked names)
        initial_form_name: Optional[str] = None
        try:
            initial_pokemon = self._get_json(f"{self.base_url}/pokemon/{query}")
            species_url = (initial_pokemon.get("species") or {}).get("url")
            initial_form_name = initial_pokemon.get("name")
        except PokeAPIError as first_err:
            # Fallback if user entered a base species name without default suffix (e.g. "giratina")
            try:
                fallback_species = self._get_json(f"{self.base_url}/pokemon-species/{query}")
                default_var = next(
                    (v for v in (fallback_species.get("varieties") or []) if v.get("is_default")),
                    None,
                )
                if not default_var:
                    raise first_err
                initial_form_name = default_var["pokemon"]["name"]
                species_url = f"{self.base_url}/pokemon-species/{fallback_species['id']}/"
            except PokeAPIError:
                raise PokeAPIError(
                    f"Pokémon '{user_input}' was not found on PokéAPI v2. "
                    "Try a name like 'pichu', 'pikachu', 'eevee', or an ID like '172'."
                ) from first_err

        if not species_url:
            raise PokeAPIError(f"Missing species.url for '{query}'.")

        # Step b: Fetch returned species.url -> evolution_chain.url
        initial_species_data = self._get_json(species_url)
        evo_chain_url = (initial_species_data.get("evolution_chain") or {}).get("url")
        if not evo_chain_url:
            raise PokeAPIError(f"Missing evolution_chain.url for '{query}'.")

        # Step c: Fetch evolution_chain.url and delegate to shared builder
        chain_data = self._get_json(evo_chain_url)
        return self._build_family_from_chain_data(
            chain_data=chain_data,
            evo_chain_url=evo_chain_url,
            query=query,
            initial_form_name=initial_form_name,
            preloaded_species=initial_species_data,
            t0=t0,
        )

    def list_all_evolution_chains(self) -> List[Dict[str, Any]]:
        """Discover every evolution chain URL dynamically from PokéAPI v2."""
        payload = self._get_json(f"{self.base_url}/evolution-chain?limit=10000")
        results = payload.get("results") or []
        chains: List[Dict[str, Any]] = []
        for entry in results:
            url = entry.get("url")
            if url:
                chains.append({"chain_id": _extract_id_from_url(url), "url": url})
        chains.sort(key=lambda item: item["chain_id"])
        return chains

    def crawl_chain_by_url(self, evo_chain_url: str) -> Dict[str, Any]:
        """Crawl a complete evolution family directly from its evolution-chain URL."""
        t0 = time.perf_counter()
        chain_data = self._get_json(evo_chain_url)
        chain_id = int(chain_data.get("id") or _extract_id_from_url(evo_chain_url))
        return self._build_family_from_chain_data(
            chain_data=chain_data,
            evo_chain_url=evo_chain_url,
            query=f"chain-{chain_id}",
            initial_form_name=None,
            preloaded_species=None,
            t0=t0,
        )

    def _build_family_from_chain_data(
        self,
        chain_data: Dict[str, Any],
        evo_chain_url: str,
        query: str,
        initial_form_name: Optional[str],
        preloaded_species: Optional[Dict[str, Any]],
        t0: float,
    ) -> Dict[str, Any]:
        """Shared builder turning an evolution-chain JSON payload into normalized family data."""
        chain_id = int(chain_data.get("id") or _extract_id_from_url(evo_chain_url))
        collected_species: List[Dict[str, Any]] = []
        tree_root = self._walk_chain(
            node=chain_data["chain"],
            stage_order=1,
            parent_species_id=None,
            collected_species=collected_species,
        )

        # Deduplicate species in case of unusual chain structures
        unique_species_items: Dict[int, Dict[str, Any]] = {}
        for item in collected_species:
            unique_species_items.setdefault(item["species_id"], item)
        species_items_list = list(unique_species_items.values())

        # Parallel fetch of species metadata & varieties (reusing preloaded payload if available)
        preloaded_species_id = int(preloaded_species["id"]) if preloaded_species else None
        species_results: List[Dict[str, Any]] = []
        all_varieties: List[Dict[str, Any]] = []
        remaining_species_items: List[Dict[str, Any]] = []

        for item in species_items_list:
            if preloaded_species is not None and item["species_id"] == preloaded_species_id:
                parsed = self._parse_species_payload(item, preloaded_species)
                species_results.append(parsed)
                all_varieties.extend(parsed["varieties"])
            else:
                remaining_species_items.append(item)

        if remaining_species_items:
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                future_map = {
                    executor.submit(self._fetch_species_payload, item): item
                    for item in remaining_species_items
                }
                for future in as_completed(future_map):
                    sp = future.result()
                    species_results.append(sp)
                    all_varieties.extend(sp["varieties"])

        species_by_id = {sp["species_id"]: sp for sp in species_results}
        species_results.sort(key=lambda s: (s["stage_order"], s["species_id"]))

        # Deduplicate varieties by form_name
        unique_varieties: Dict[str, Dict[str, Any]] = {}
        for var in all_varieties:
            unique_varieties.setdefault(var["form_name"], var)
        varieties_list = list(unique_varieties.values())

        # Parallel fetch of all varieties (/pokemon/{form_name})
        forms_results: List[Dict[str, Any]] = []
        failed_forms: List[Tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_map = {
                executor.submit(self._fetch_form_payload, var): var
                for var in varieties_list
            }
            for future in as_completed(future_map):
                var = future_map[future]
                try:
                    forms_results.append(future.result())
                except PokeAPIError as exc:
                    failed_forms.append((var["form_name"], str(exc)))

        if not forms_results:
            raise PokeAPIError(f"Could not fetch any forms for evolution chain {chain_id}.")

        # Order forms cleanly: stage_order -> species_id -> is_default desc -> form_id
        forms_results.sort(
            key=lambda f: (
                species_by_id[f["species_id"]]["stage_order"],
                f["species_id"],
                -int(f["is_default"]),
                f["form_id"],
            )
        )

        # Enrich tree nodes with region & description for convenience
        def _enrich_tree(node: Dict[str, Any]) -> None:
            sp = species_by_id.get(node["species_id"])
            if sp:
                node["region"] = sp["region"]
                node["description"] = sp["description"]
            for child in node.get("children") or []:
                _enrich_tree(child)

        _enrich_tree(tree_root)

        queried_form = next(
            (f for f in forms_results if f["form_name"] == initial_form_name),
            forms_results[0],
        )

        # Build concise display label (e.g., "Pichu → Pikachu → Raichu")
        stage_names: List[str] = []
        for stg in sorted({s["stage_order"] for s in species_results}):
            names = [
                _pretty_slug(s["species_name"])
                for s in species_results
                if s["stage_order"] == stg
            ]
            if len(names) <= 2:
                stage_names.append(" / ".join(names))
            else:
                stage_names.append(f"{names[0]} (+{len(names) - 1} branches)")
        family_label = " → ".join(stage_names)

        elapsed_sec = time.perf_counter() - t0

        return {
            "chain_id": chain_id,
            "query": query,
            "queried_form_name": queried_form["form_name"],
            "queried_form_id": queried_form["form_id"],
            "family_label": family_label,
            "tree": {
                "chain_id": chain_id,
                "family_label": family_label,
                "root": tree_root,
            },
            "species": [
                {
                    "species_id": sp["species_id"],
                    "chain_id": chain_id,
                    "species_name": sp["species_name"],
                    "stage_order": sp["stage_order"],
                    "region": sp["region"],
                    "description": sp["description"],
                }
                for sp in species_results
            ],
            "forms": forms_results,
            "failed_forms": failed_forms,
            "elapsed_sec": round(elapsed_sec, 3),
        }


# Shared module-level client singleton for pooled HTTP connections
_client_singleton: Optional[PokeAPIClient] = None


def get_api_client() -> PokeAPIClient:
    """Return the shared pooled PokeAPIClient instance."""
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = PokeAPIClient()
    return _client_singleton
