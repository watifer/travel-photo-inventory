"""Verified curiosities about GPS places: a Google quality gate, Gemini Search Grounding and a disk cache.

Only a fact that Google Search grounding supports (a source is attached to its line) is ever kept. A line
without a supported source is downgraded to "brak". Nothing here runs at render time, and reading the cache
never touches the network.
"""
from __future__ import annotations

import math
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlparse

from ..locations import (
    COMMERCIAL_PRIMARY_TYPES,
    GEO_PLACE_KEYWORDS,
    _atomic_write_text,
    is_latin_name,
    is_technical_code,
    resolve_item_location,
)

FACTS_PROMPT_VERSION = "facts_v2"  # v2: UTF-8 byte offsets and fixed source matching (v1 "brak" entries are stale)
FACTS_CACHE_FILENAME = "place_facts_cache.json"
FACTS_TTL_DAYS = 180
FACTS_MODEL_FALLBACK = "unknown"

MIN_FACT_REVIEWS = 50
MIN_FACT_RATING = 4.0
GRAY_MIN_REVIEWS = 300  # point_of_interest / establishment without a more specific type
GRAY_MIN_RATING = 4.0
MAX_CURIOSITY_PLACES = 10
BATCH_SIZE = 5
MIN_FACT_CHARS = 20
MAX_FACT_CHARS = 220
FACTS_THINKING_BUDGET = 256
FACTS_TEMPERATURE = 0.2
FACTS_MAX_RETRIES = 2
FACTS_RETRY_DELAY_S = 2.0
FACTS_RETRY_MAX_DELAY_S = 20.0

# Attractions, nature, culture and heritage: the types that may carry a fact.
NATURE_CULTURE_TYPES = frozenset({
    "tourist_attraction", "natural_feature", "park", "national_park", "museum", "mosque", "church",
    "synagogue", "hindu_temple", "buddhist_temple", "shrine", "place_of_worship", "historical_landmark",
    "historical_place", "cultural_landmark", "monument", "castle", "beach", "mountain_peak", "hiking_area",
    "scenic_spot", "garden", "observation_deck", "waterfall", "canyon", "ruins", "cave", "lake",
})
# Generic types: they need the higher review threshold.
GRAY_ZONE_TYPES = frozenset({"point_of_interest", "establishment", ""})

FACT_REQUEST_RE = re.compile(r"ciekawost|fakt|histori|informacj\w*\s+o\s+miejsc", re.IGNORECASE)
_LINE_RE = re.compile(r"^(P\d+)\s*\|\s*(OK|BRAK)\s*\|\s*(.*)$", re.IGNORECASE)
_DOMAIN_RE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")
_LINE_PREFIX_RE = re.compile(r"^\s*P\d+\s*\|\s*(?:OK|BRAK)\s*\|\s*", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?…"


def _word_pattern(words: Iterable[str]) -> re.Pattern[str]:
    """Whole-word, case-insensitive match (so 'bar' does not match 'Barka')."""
    ordered = sorted({word.casefold() for word in words}, key=len, reverse=True)
    return re.compile(r"(?<![^\W\d_])(?:" + "|".join(re.escape(word) for word in ordered) + r")(?![^\W\d_])",
                      re.IGNORECASE)


# Commercial words in a name or category, with or without a Google primary type (OSM and older files).
COMMERCIAL_WORD_RE = _word_pattern((
    "resort", "hotel", "motel", "hostel", "inn", "villa", "apartment", "apartments", "restaurant", "cafe", "coffee",
    "bistro", "bar", "pub", "bakery", "mall", "supermarket", "shop", "store", "pharmacy", "parking", "spa", "club",
    "marina", "restauracja", "kawiarnia", "sklep", "apteka", "pensjonat", "hotel",
))
# Nature and heritage words for places without any Google data: geographic words minus hotel-like ones.
_NATURE_HERITAGE_WORD_RE = _word_pattern(
    word for word in GEO_PLACE_KEYWORDS if word not in {"resort", "marina", "harbor", "harbour"}
)

Place = dict[str, Any]


# ---------------------------------------------------------------- gate and selection


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def is_curiosity_candidate(place: Mapping[str, Any]) -> bool:
    """Quality gate for one place. A custom label always passes (it skips the review threshold and the
    commercial filter) unless the file is set to Brak. Without any Google data, only a clearly natural or
    heritage place with a clean Latin name passes."""
    if place.get("user_disabled") is True:
        return False
    if str(place.get("custom_label") or "").strip():
        return True
    primary = str(place.get("primary_type") or "")
    if primary in COMMERCIAL_PRIMARY_TYPES:
        return False
    name = str(place.get("name") or "").strip()
    category = str(place.get("category") or "").strip()
    if COMMERCIAL_WORD_RE.search(name) or COMMERCIAL_WORD_RE.search(category):
        return False
    if not name or not is_latin_name(name) or is_technical_code(name):
        return False
    reviews = place.get("user_rating_count")
    rating = place.get("rating")
    has_google = bool(str(place.get("place_id") or "").strip()) or reviews is not None
    if not has_google:
        # No Google ratings at all (OSM only): recognisable natural or heritage places only.
        return primary in NATURE_CULTURE_TYPES or (primary == "" and bool(_NATURE_HERITAGE_WORD_RE.search(name)))
    count = int(reviews or 0)  # Google omits userRatingCount for places without reviews
    if rating is None:
        return False
    if primary in GRAY_ZONE_TYPES:
        return count >= GRAY_MIN_REVIEWS and rating >= GRAY_MIN_RATING
    return count >= MIN_FACT_REVIEWS and rating >= MIN_FACT_RATING


def curiosity_score(place: Mapping[str, Any]) -> float:
    """Popularity weighted by rating; used only to order places that already passed the gate."""
    reviews = int(place.get("user_rating_count") or 0)
    rating = place.get("rating")
    return math.log1p(reviews) * (float(rating) if rating is not None else 4.0)


def place_key(place: Mapping[str, Any]) -> str:
    """Dedupe key: the Google place id when there is one, otherwise the normalised name and region."""
    place_id = str(place.get("place_id") or "").strip()
    if place_id:
        return f"pid:{place_id}"
    return f"name:{_norm(place.get('name'))}|{_norm(place.get('region'))}"


def _selection_key(place: Mapping[str, Any]) -> tuple[int, float, str]:
    # Manual custom labels first, then by popularity * rating, then by name for a stable order.
    return (0 if str(place.get("custom_label") or "").strip() else 1, -curiosity_score(place), _norm(place.get("name")))


def select_curiosity_places(places: Iterable[Mapping[str, Any]], limit: int = MAX_CURIOSITY_PLACES) -> list[Place]:
    unique: dict[str, Place] = {}
    for place in places:
        if not is_curiosity_candidate(place):
            continue
        key = place_key(place)
        current = unique.get(key)
        if current is None or _selection_key(place) < _selection_key(current):
            unique[key] = dict(place)
    return sorted(unique.values(), key=_selection_key)[:limit]


def place_for_info(info: Mapping[str, Any], lat: Any, lon: Any) -> Place | None:
    """The place a file currently shows (custom label or automatic choice), with its Google metadata."""
    if info.get("disabled") or not info.get("has_gps"):
        return None
    name = str(info.get("active_label") or "").strip()
    if not name:
        return None
    return {
        "name": name,
        "region": str(info.get("region") or ""),
        "country": str(info.get("country") or ""),
        "lat": lat,
        "lon": lon,
        "place_id": str(info.get("place_id") or ""),
        "rating": info.get("rating"),
        "user_rating_count": info.get("user_rating_count"),
        "primary_type": str(info.get("primary_type") or ""),
        "category": str(info.get("category") or ""),
        # A picked candidate is stored as custom_label but is still a Google place: only typed names are custom.
        "custom_label": str(info.get("custom_label") or "").strip() if info.get("typed_custom") else "",
        "user_disabled": False,
    }


def _stop_placed_items(document: Any) -> list[tuple[str, Place]]:
    if not isinstance(document, Mapping):
        return []
    pairs: list[tuple[str, Place]] = []
    for stop in document.get("stops") or []:
        if not isinstance(stop, Mapping):
            continue
        for name in stop.get("items") or []:
            if not isinstance(name, str):
                continue
            place = place_for_info(resolve_item_location(document, name), stop.get("lat"), stop.get("lon"))
            if place is not None:
                pairs.append((name, place))
    return pairs


def document_places(document: Any) -> list[Place]:
    """Every place the project's photos currently show (disabled files excluded), one entry per file."""
    return [place for _name, place in _stop_placed_items(document)]


# ---------------------------------------------------------------- cache keys


def _coords_text(place: Mapping[str, Any]) -> str:
    lat, lon = place.get("lat"), place.get("lon")
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)) and not isinstance(lat, bool):
        return f"{float(lat):.3f},{float(lon):.3f}"
    return ""


def fact_key(place: Mapping[str, Any]) -> str:
    place_id = str(place.get("place_id") or "").strip()
    if place_id:
        return f"{FACTS_PROMPT_VERSION}:pid:{place_id}"
    base = f"{_norm(place.get('name'))}|{_norm(place.get('region'))}|{_norm(place.get('country'))}"
    coords = _coords_text(place)
    return f"{FACTS_PROMPT_VERSION}:geo:{base}|{coords}" if coords else f"{FACTS_PROMPT_VERSION}:geo:{base}"


# ---------------------------------------------------------------- disk cache


class PlaceFactsCache:
    """Global `data/place_facts_cache.json`. Writes are atomic; a corrupt file starts an empty cache.

    Both verified facts ("ok") and explicit "brak" answers are stored, so a place without a fact is not
    searched again for TTL_DAYS. Entries of another prompt version are ignored.
    """

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.corrupt = False
        if path is not None and path.is_file():
            try:
                import json

                data = json.loads(path.read_text(encoding="utf-8"))
                entries = data.get("entries") if isinstance(data, dict) else None
                if isinstance(entries, dict):
                    self.entries = {str(k): v for k, v in entries.items() if isinstance(v, dict)}
                else:
                    self.corrupt = True
            except (OSError, UnicodeError, ValueError):
                self.corrupt = True

    def get(self, key: str, *, now: datetime | None = None) -> dict[str, Any] | None:
        entry = self.entries.get(key)
        if entry is None or entry.get("prompt_version") != FACTS_PROMPT_VERSION:
            return None
        fetched = _parse_date(entry.get("fetched_at"))
        today = (now or datetime.now(timezone.utc)).date()
        if fetched is None or today - fetched >= timedelta(days=FACTS_TTL_DAYS) or fetched > today:
            return None
        return dict(entry)

    def put(self, key: str, entry: Mapping[str, Any]) -> None:
        self.entries[key] = {**dict(entry), "prompt_version": FACTS_PROMPT_VERSION}

    def save(self) -> None:
        if self.path is None:
            return
        import json

        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "entries": self.entries}, ensure_ascii=False, indent=2)
        _atomic_write_text(self.path, payload)


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def cached_fact(cache: PlaceFactsCache, place: Mapping[str, Any], *, now: datetime | None = None) -> dict[str, Any] | None:
    """A fresh verified fact for the place, or None. Never calls the network."""
    entry = cache.get(fact_key(place), now=now)
    if entry is None or entry.get("status") != "ok" or not str(entry.get("fact") or "").strip():
        return None
    return entry


def facts_for_document(document: Any, cache: PlaceFactsCache, *, now: datetime | None = None) -> dict[str, dict[str, Any]]:
    """File name -> verified fact entry, for files whose current place has one. Read-only."""
    found: dict[str, dict[str, Any]] = {}
    for name, place in _stop_placed_items(document):
        if name in found:
            continue
        entry = cached_fact(cache, place, now=now)
        if entry is not None:
            found[name] = entry
    return found


def source_domain(source: Mapping[str, Any]) -> str:
    title = str(source.get("title") or "").strip().casefold()
    if _DOMAIN_RE.match(title):
        return title.removeprefix("www.")
    host = urlparse(str(source.get("uri") or "")).netloc.casefold()
    return host.removeprefix("www.")


def fact_view(entry: Mapping[str, Any]) -> dict[str, Any]:
    """What the UI shows: the sentence and the unique source domains (no links, no network)."""
    domains: list[str] = []
    for source in entry.get("sources") or []:
        if isinstance(source, Mapping):
            domain = source_domain(source)
            if domain and domain not in domains:
                domains.append(domain)
    return {"fact": str(entry.get("fact") or ""), "fact_sources": domains}


# ---------------------------------------------------------------- when to search


def facts_wanted(story_style: Any, feedback: Any) -> bool:
    """Documentary always looks for facts; other styles only when the user asks for facts in a revision."""
    if story_style == "documentary":
        return True
    return isinstance(feedback, str) and bool(FACT_REQUEST_RE.search(feedback))


# ---------------------------------------------------------------- prompt and parsing


FACTS_INSTRUCTION = """Jesteś researcherem faktów do filmu dokumentalnego o podróży. Użyj wyszukiwania Google i dla każdego miejsca z listy znajdź JEDEN konkretny, sprawdzalny fakt dotyczący TYLKO tego miejsca.
Zasady:
- Jedno krótkie, konkretne zdanie po polsku (10–15 słów) na miejsce.
- Zakaz legend, spornych opowieści o pochodzeniu i anegdot bez potwierdzenia.
- Zakaz superlatywów bez twardego źródła („najważniejsze”, „jedyne”, „największe”, „ostatnie”).
- Zakaz banałów wynikających z samej nazwy (np. „klif wznosi się nad plażą”) i zakaz doklejania ogólnych cech regionu do pojedynczej plaży lub punktu widokowego.
- Jeśli nie znajdziesz konkretnego faktu o TYM miejscu, napisz BRAK.
Format odpowiedzi: dokładnie jedna linia na miejsce, bez nagłówków, bez markdownu i bez bloków kodu:
P1 | OK | zdanie
albo
P1 | BRAK |
Miejsca:"""


def _safe_text(value: Any, limit: int) -> str:
    text = re.sub(r"[\r\n\t|]+", " ", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def build_prompt(batch: Sequence[Place]) -> str:
    lines = [FACTS_INSTRUCTION]
    for index, place in enumerate(batch, start=1):
        details = "; ".join(part for part in (
            _safe_text(place.get("name"), 120),
            _safe_text(place.get("region"), 120),
            _safe_text(place.get("country"), 60),
            _coords_text(place),
        ) if part)
        lines.append(f"P{index}: {details}")
    return "\n".join(lines)


def _clean_fact(text: str) -> str:
    text = re.sub(r"\(\s*\d+\s*słów\w*\s*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", text)
    text = text.replace("*", "").replace("`", "").strip().strip('"“”„').strip()
    return re.sub(r"\s+", " ", text)[:MAX_FACT_CHARS].strip()


def parse_fact_lines(text: str) -> list[dict[str, Any]]:
    """Lines 'P<n> | OK | fact' or 'P<n> | BRAK |'.

    byte_start / byte_end are UTF-8 byte offsets of the raw line in the whole response text, the same unit
    the grounding segments use (a newline counts as one byte).
    """
    parsed: list[dict[str, Any]] = []
    offset = 0
    for raw in text.split("\n"):
        start = offset
        end = start + len(raw.encode("utf-8"))
        offset = end + 1
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            continue
        status = match.group(2).upper()
        parsed.append({
            "id": match.group(1).upper(),
            "status": "ok" if status == "OK" else "brak",
            "fact": _clean_fact(match.group(3)) if status == "OK" else "",
            "raw": raw,
            "byte_start": start,
            "byte_end": end,
        })
    return parsed


def _response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    return text if isinstance(text, str) else ""


def _grounding(response: Any) -> Any:
    candidates = getattr(response, "candidates", None) or []
    first = candidates[0] if candidates else None
    return getattr(first, "grounding_metadata", None)


def _segment_bounds(segment: Any) -> tuple[int, int] | None:
    """Byte bounds of a grounding segment. Gemini omits start_index for a segment at byte 0."""
    end = getattr(segment, "end_index", None)
    start = getattr(segment, "start_index", None)
    if isinstance(end, bool) or not isinstance(end, int):
        return None
    if start is None:
        start = 0
    if isinstance(start, bool) or not isinstance(start, int) or end <= start:
        return None
    return start, end


def _text_key(text: Any) -> str:
    """Normalised text without a 'P<n> | OK |' prefix and without trailing punctuation."""
    cleaned = _LINE_PREFIX_RE.sub("", str(text or ""))
    return _norm(cleaned).rstrip(_TRAILING_PUNCT + " ")


def _common_prefix(left: str, right: str) -> int:
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


def _segment_matches_line(segment: Any, line: Mapping[str, Any], fact: str) -> bool:
    """Does this grounding segment belong to this line (and only to it)?

    A segment that lies inside the line's byte range belongs to it. A segment that reaches into another
    line is accepted only as a fragment of this line's text, so sources never cross from P1 into P2.
    """
    bounds = _segment_bounds(segment)
    if bounds is not None:
        start, end = bounds
        byte_start, byte_end = int(line["byte_start"]), int(line["byte_end"])
        overlap = min(end, byte_end) - max(start, byte_start)
        spans_out = start < byte_start or end > byte_end
        if overlap > 0 and overlap >= 0.8 * (end - start) and not spans_out:
            return True
    else:
        spans_out = False
    seg = _text_key(getattr(segment, "text", ""))
    if len(seg) < 12:
        return False
    line_text = _text_key(line.get("raw", ""))
    target = _text_key(fact)
    if target and seg in target:
        return True
    if line_text and seg in line_text:
        return True
    if spans_out:
        return False
    for reference in (target, line_text):
        if reference and _common_prefix(seg, reference) >= min(25, len(seg), len(reference)):
            return True
    return False


def sources_for_line(line: Mapping[str, Any], metadata: Any) -> list[dict[str, str]]:
    """Sources of the grounding supports that cover this line. Empty when nothing is supported."""
    supports = getattr(metadata, "grounding_supports", None) or []
    chunks = getattr(metadata, "grounding_chunks", None) or []
    indices: list[int] = []
    for support in supports:
        segment = getattr(support, "segment", None)
        if segment is None or not _segment_matches_line(segment, line, line.get("fact") or ""):
            continue
        for index in getattr(support, "grounding_chunk_indices", None) or []:
            if isinstance(index, int) and index not in indices:
                indices.append(index)
    sources: list[dict[str, str]] = []
    for index in indices:
        if not 0 <= index < len(chunks):
            continue
        web = getattr(chunks[index], "web", None)
        uri = str(getattr(web, "uri", "") or "").strip()
        if not uri:
            continue
        title = str(getattr(web, "title", "") or "").strip() or urlparse(uri).netloc
        if all(source["uri"] != uri for source in sources):
            sources.append({"title": title[:120], "uri": uri[:500]})
    return sources


def verify_lines(response: Any, batch: Sequence[Place], *, fetched_at: str, model: str) -> dict[str, dict[str, Any]]:
    """Entries per place key for one batch. An 'ok' line without a supported source becomes 'brak'.

    A place the model did not answer is absent from the result (it is retried next time, not stored as brak).
    """
    text = _response_text(response)
    metadata = _grounding(response)
    results: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for line in parse_fact_lines(text):
        if line["id"] in seen:
            continue
        seen.add(line["id"])
        try:
            index = int(line["id"][1:]) - 1
        except ValueError:
            continue
        if not 0 <= index < len(batch):
            continue
        place = batch[index]
        status, fact, sources = "brak", "", []
        if line["status"] == "ok" and len(line["fact"]) >= MIN_FACT_CHARS:
            sources = sources_for_line(line, metadata)
            if sources:
                status, fact = "ok", line["fact"]
        results[fact_key(place)] = {
            "place_name": _safe_text(place.get("name"), 200),
            "status": status,
            "fact": fact,
            "sources": sources if status == "ok" else [],
            "fetched_at": fetched_at,
            "model": model or FACTS_MODEL_FALLBACK,
        }
    return results


# ---------------------------------------------------------------- Gemini call


def _request_config(types: Any, thinking_budget: int | None) -> Any:
    options: dict[str, Any] = {
        "tools": [types.Tool(google_search=types.GoogleSearch())],
        "temperature": FACTS_TEMPERATURE,
    }
    if thinking_budget is not None:
        options["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
    # No response_mime_type / response_schema: JSON mode disables Google Search grounding.
    return types.GenerateContentConfig(**options)


def _generate_once(client: Any, model: str, prompt: str, thinking_budget: int | None) -> Any:
    from google.genai import types

    return client.models.generate_content(model=model, contents=prompt, config=_request_config(types, thinking_budget))


def _generate(client: Any, model: str, prompt: str, sleep: Callable[[float], None]) -> Any:
    from .client import call_with_retry, http_status_code

    def operation() -> Any:
        try:
            return _generate_once(client, model, prompt, FACTS_THINKING_BUDGET)
        except Exception as exc:
            # A model that refuses thinking_budget gets one retry without the thinking config.
            if http_status_code(exc) == 400 and "thinking" in str(exc).lower():
                return _generate_once(client, model, prompt, None)
            raise

    return call_with_retry(
        operation,
        max_retries=FACTS_MAX_RETRIES,
        initial_delay_s=FACTS_RETRY_DELAY_S,
        max_delay_s=FACTS_RETRY_MAX_DELAY_S,
        sleep=sleep,
        model=model,
    )


def fetch_place_facts(
    places: Sequence[Mapping[str, Any]],
    *,
    client: Any,
    model: str,
    cache: PlaceFactsCache,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Search for the places missing from the cache, in batches of BATCH_SIZE. Never raises.

    A failed batch is reported in `errors` and is not stored, so the next run tries it again.
    """
    selected = select_curiosity_places(places)
    stats: dict[str, Any] = {"selected": len(selected), "cached": 0, "searched": 0, "ok": 0, "brak": 0,
                             "errors": 0, "messages": []}
    pending: list[Place] = []
    seen: set[str] = set()
    for place in selected:
        key = fact_key(place)
        if key in seen:
            continue
        seen.add(key)
        if cache.get(key, now=now) is not None:  # a fresh "ok" or an explicit "brak" both count as known
            stats["cached"] += 1
        else:
            pending.append(place)
    fetched_at = (now or datetime.now(timezone.utc)).date().isoformat()
    batches = [pending[start:start + BATCH_SIZE] for start in range(0, len(pending), BATCH_SIZE)]
    for number, batch in enumerate(batches, start=1):
        if progress is not None:
            progress(number - 1, len(batches), "Szukam zweryfikowanych ciekawostek o miejscach…")
        stats["searched"] += len(batch)
        try:
            response = _generate(client, model, build_prompt(batch), sleep)
        except Exception as exc:  # network, quota or SDK errors: never block the storyboard
            stats["errors"] += 1
            message = str(exc) if type(exc).__name__ == "AiError" else f"Wyszukiwanie ciekawostek nie powiodło się ({type(exc).__name__})."
            if message not in stats["messages"]:
                stats["messages"].append(message)
            continue
        results = verify_lines(response, batch, fetched_at=fetched_at, model=model)
        for key, entry in results.items():
            cache.put(key, entry)
            stats["ok" if entry["status"] == "ok" else "brak"] += 1
        try:
            cache.save()
        except OSError:
            stats["messages"].append("Nie udało się zapisać data/place_facts_cache.json.")
    if progress is not None and batches:
        progress(len(batches), len(batches), "Ciekawostki gotowe.")
    return stats


def prepare_place_facts(
    document: Any,
    cache_path: Path | None,
    *,
    model: str,
    client: Any | None = None,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Fill the cache for the project's places. Returns stats; a missing key or SDK only adds a message."""
    if not model:
        raise ValueError("model is required")
    cache = PlaceFactsCache(cache_path)
    places = document_places(document)
    if not places:
        return {"selected": 0, "cached": 0, "searched": 0, "ok": 0, "brak": 0, "errors": 0, "messages": []}
    selected = select_curiosity_places(places)
    if all(cache.get(fact_key(place), now=now) is not None for place in selected):
        return {"selected": len(selected), "cached": len(selected), "searched": 0, "ok": 0, "brak": 0,
                "errors": 0, "messages": []}
    try:
        if client is None:
            from .client import create_client
            from .config import load_api_key

            client = create_client(load_api_key())
    except Exception as exc:
        message = str(exc) if type(exc).__name__ == "AiError" else "Nie udało się uruchomić wyszukiwania ciekawostek."
        return {"selected": len(selected), "cached": 0, "searched": 0, "ok": 0, "brak": 0, "errors": 1,
                "messages": [message]}
    return fetch_place_facts(places, client=client, model=model, cache=cache, now=now, sleep=sleep, progress=progress)


__all__ = [
    "FACTS_PROMPT_VERSION", "FACTS_CACHE_FILENAME", "FACTS_TTL_DAYS", "MIN_FACT_REVIEWS", "MIN_FACT_RATING",
    "MAX_CURIOSITY_PLACES", "BATCH_SIZE", "PlaceFactsCache", "is_curiosity_candidate", "select_curiosity_places",
    "fact_key", "facts_wanted", "facts_for_document", "fact_view", "document_places", "prepare_place_facts",
    "fetch_place_facts", "verify_lines", "parse_fact_lines",
]
