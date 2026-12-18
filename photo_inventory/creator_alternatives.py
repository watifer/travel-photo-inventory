"""Local photo matching features and query ranking helpers for the creator."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .gallery import haversine_m
except ImportError:  # Keep ranking usable if optional gallery imports are unavailable.
    def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Compute a great-circle distance without importing gallery dependencies."""
        earth_radius_m = 6_371_000.0
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        haversine = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
        return 2 * earth_radius_m * math.asin(math.sqrt(min(1.0, haversine)))

# Ranking-only nudges calibrated for the raw SigLIP 2 cosine scale.
HYBRID_LEXICAL_WEIGHT = 0.030
LEXICAL_ONLY_WEIGHT = 0.015
LEXICAL_COSINE_TIEBREAK_WEIGHT = 0.004

_STEM_SUFFIXES = ("owie", "ami", "ach", "owi", "em", "om", "ie", "y", "i", "a", "e", "u", "o")
_POLISH_TRANSLATION = str.maketrans({"ł": "l", "ą": "a", "ć": "c", "ę": "e", "ń": "n", "ó": "o", "ś": "s", "ź": "z", "ż": "z"})


def _normalize_token(token: str) -> str:
    token = token.casefold()
    # Remove Polish genitive plural before ł/ó are transliterated; this cannot
    # accidentally trim the ASCII ending "ow" from an English word such as window.
    if len(token) >= 5 and token.endswith("ów"):
        token = token[:-2]
    token = unicodedata.normalize("NFKD", token.translate(_POLISH_TRANSLATION)).encode("ascii", "ignore").decode("ascii")
    if len(token) >= 5:
        for suffix in _STEM_SUFFIXES:
            if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                token = token[:-len(suffix)]
                break
    return token


def _normalized_tokens(text: str, *, minimum: int = 2) -> list[str]:
    return [
        token for raw in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
        if len(raw) >= minimum and (token := _normalize_token(raw))
    ]


_POLISH_STOP_WORDS = {_normalize_token(word) for word in """
    a aby ach aj albo ale am ani az bardziej bardzo bez bo by byl byla bylo byly ci co czy
    dla do gdy gdzie go ich ile im i ja je jeden jedna jedno jest jeszcze juz jak jaka jako
    jakby jego jej jemu jesli kazdy kiedy kto ktora ktore ktory la lub ma maja mam mimo mi
    mnie moze mozna mu na nad nam nami nas nasz nasze nasi nie nich nic niczego niej nimi
    nim o od on ona one oni ono oraz os siebie sie sa sobie soba taki taka takie tak ten te
    tego tej temu teraz to ta tego ta tamte ten tu tych tyle tylko tym u w we was wasz
    wszystkie z za ze zeby zostalo oraz podczas widac widoczny widoczna widoczne widocznym widocznymi
    widok widokiem widoku widoki widokow widokach widokami ujecie ujecia ujeciem ujeciu kadr kadru kadrem kadry
    kadrze kadrach zdjecie zdjecia zdjeciem zdjeciu zdjeciach zdjeciami typu tle planie pierwszym pierwszy pierwsza
    pierwsze pierwszego pierwszej oddali oddalony oddalona stron strony strona stronach stop terenie terenu
    krajobraz krajobrazem krajobrazu krajobrazy krajobrazach krajobrazowy krajobrazowa niebo nieba niebem niebios
    chmura chmury chmura chmurze chmurami chmurach panoramie panoramiczny fotografia fotografie fotografii
    fotograficzny zdjecie ujecie kadrze stoi stojacy widac widoczna widoczne widocznym widocznymi
    an the of in on at to for with and photo picture
""".split()}
_MOTIF_ALIASES = {
    "sea": {"morze", "morza", "morzem", "morski", "morska", "morskie", "morskiego", "morskiej", "ocean", "oceanu", "sea", "water", "wave", "shore", "wybrzeze", "wybrzeza"},
    "beach": {"plaza", "plazy", "plazowy", "plazowa", "plazowe", "beach", "beaches", "sand", "piasek", "piaszczysty", "piaszczysta", "piaszczyste", "brzeg", "brzegu", "parasol"},
    "sunset": {"sunset", "sunrise", "zachod", "zachodu", "zachodzie", "wschod", "wschodu"},
    "cliff": {"klif", "klify", "klifie", "klifu", "klifem", "cliff", "cliffs", "skala", "skaly", "skalist", "skalisty", "skalista", "skaliste", "skalistego", "skalnym", "urwisko", "zbocze", "zboczu"},
    "camel": {"wielblad", "wielblada", "wielblady", "wielbladem", "wielbladow", "camel", "camels"},
    "cattle": {"krowa", "krowy", "krowe", "krowami", "byk", "bydlo", "cow", "cows", "cattle"},
    "trees": {"drzewo", "drzewa", "drzew", "palma", "palmy", "palm", "palms", "tree", "trees", "bananowiec", "bananowce"},
    "coconut": {"coconut", "coconuts", "kokos", "kokosa", "kokosy", "kokosow"},
    "coffee_terrace": {"kawa", "kawe", "kawy", "kawie", "kawę", "filizanka", "filizanki", "coffee", "coffees", "espresso", "taras", "tarasu", "tarasie"},
    "vehicle": {"terenowy", "terenowa", "terenowym", "samochod", "samochodu", "autem", "auto", "auta", "pojazd", "pojazdu", "car", "cars", "offroad", "jeep"},
    "mountain": {"mountain", "mountains", "gory", "gor", "gorach", "gorze", "peak", "peaks"},
    "desert": {"desert", "deserts", "pustynia", "pustyni", "pustynie", "dune", "dunes", "wydma", "wydmy"},
    "fog": {"mgla", "mgle", "mglisty", "mglista", "mgielny", "mgielna", "fog", "mist"},
    "cave": {"jaskinia", "jaskini", "jaskinie", "jaskiniach", "grota", "groty", "cave", "caves"},
    "gate": {"brama", "bramy", "bramie", "wrota", "wrot", "gate", "gates"},
}
_NORMALIZED_MOTIF_ALIASES = {
    motif: {token for alias in aliases for token in _normalized_tokens(alias)}
    for motif, aliases in _MOTIF_ALIASES.items()
}
_MOTIF_WORDS = set().union(*_NORMALIZED_MOTIF_ALIASES.values())
_PEOPLE_WORDS = {
    "kobieta", "kobiety", "kobiete", "mezczyzna", "mezczyzni", "mezczyzne", "osoba", "osoby", "osobe",
    "czlowiek", "ludzie", "ludzi", "para", "grupa", "grupy", "selfie", "portret", "portrety", "pasazer", "pasazerka",
    "postac", "postacie", "rodzina", "rodzine", "dziecko", "dzieci", "twarz", "twarze", "dziewczynka", "chlopiec", "mezczyzny",
}
_PEOPLE_PREFIXES = ("kobiet", "mezczyzn", "osob", "ludz", "rodzin", "dziec", "twarz", "dziewczyn", "chlopc", "postac", "pasazer", "portret", "grup")
_CAR_INTERIOR_WORDS = {
    "wnetrze", "kokpit", "szyba", "szyby", "okno", "okna", "lusterko", "lusterka", "konsola", "konsole", "deska", "rozdzielcza",
    "siedzenie", "siedzeniu", "siedzenia", "siedzen", "fotel", "fotele", "pasazer", "pasazerski", "kierownica",
}
_CAR_INTERIOR_PREFIXES = ("wnetrz", "kokpit", "szyb", "okn", "luster", "konsol", "desk", "rozdzielcz", "siedzen", "fotel", "pasazer", "kierownic")


def image_features(text: str) -> tuple[set[str], set[str], bool, bool]:
    tokens = set(_normalized_tokens(text, minimum=3))
    motifs = {
        motif for motif, aliases in _NORMALIZED_MOTIF_ALIASES.items()
        if tokens & aliases
    }
    motif_tokens = set().union(*(_NORMALIZED_MOTIF_ALIASES[motif] for motif in motifs)) if motifs else set()
    words = tokens - _POLISH_STOP_WORDS - _MOTIF_WORDS - motif_tokens
    has_people = bool(tokens & _PEOPLE_WORDS) or any(
        token.startswith(prefix) for token in tokens for prefix in _PEOPLE_PREFIXES
    )
    inside_car = bool(tokens & _CAR_INTERIOR_WORDS) or any(
        token.startswith(prefix) for token in tokens for prefix in _CAR_INTERIOR_PREFIXES
    )
    return words, motifs, has_people, inside_car


def query_terms(text: str) -> list[str]:
    result: list[str] = []
    for token in _normalized_tokens(text):
        if token in _POLISH_STOP_WORDS:
            continue
        if token not in result:
            result.append(token)
    return result[:12]


def root_matches(left: str, right: str) -> bool:
    # Inflection has already been handled by the bounded stemmer. Prefix
    # matching here joined unrelated English words such as "wind"/"window".
    return left == right


def _motifs_for_terms(terms: list[str]) -> dict[str, set[str]]:
    return {
        term: {motif for motif, aliases in _NORMALIZED_MOTIF_ALIASES.items() if term in aliases}
        for term in terms
    }


def _lexical_strength(query: str, fields: list[str]) -> tuple[bool, float]:
    terms = query_terms(query)
    if not terms:
        return False, 0.0
    query_phrase = " ".join(_normalized_tokens(query))
    query_motifs = _motifs_for_terms(terms)
    best = 0.0
    for field in fields:
        field_tokens = _normalized_tokens(field)
        normalized_field = " ".join(field_tokens)
        if query_phrase and query_phrase in normalized_field:
            return True, 1.0
        candidate_terms = set(query_terms(field))
        candidate_motifs = {
            motif for term in candidate_terms for motif, aliases in _NORMALIZED_MOTIF_ALIASES.items()
            if term in aliases
        }
        hits = sum(
            term in candidate_terms or bool(query_motifs.get(term, set()) & candidate_motifs)
            for term in terms
        )
        ratio = hits / len(terms)
        if ratio == 1.0:
            return True, 1.0
        if len(terms) >= 2 and 0.5 <= ratio < 1.0:
            best = max(best, 0.50 + 0.35 * ((ratio - 0.5) / 0.5))
    return (True, best) if best else (False, 0.0)


def _photo_card(project_id: str, photo: dict[str, Any]) -> dict[str, Any]:
    return {
        "photo_id": photo["photo_id"], "relative_path": photo.get("relative_path", ""),
        "taken_at": photo.get("taken_at"), "media_type": photo.get("media_type", "photo"),
        "duration_s": photo.get("duration_s"), "has_audio": bool(photo.get("has_audio", False)),
        "thumb_url": f"/api/projects/{project_id}/preview/{photo['photo_id']}",
    }


def _parse_taken_at(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp without guessing a missing timezone."""
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(normalized)
    except (ValueError, OverflowError):
        return None


def _coordinates_for_photo(photo: Any) -> tuple[float, float] | None:
    """Return validated decimal-degree coordinates, or None for incomplete GPS."""
    gps = photo.get("gps") if isinstance(photo, dict) else None
    if not isinstance(gps, dict):
        return None
    latitude = gps.get("latitude_decimal_degrees")
    longitude = gps.get("longitude_decimal_degrees")
    if (
        isinstance(latitude, bool) or not isinstance(latitude, (int, float))
        or isinstance(longitude, bool) or not isinstance(longitude, (int, float))
    ):
        return None
    try:
        latitude, longitude = float(latitude), float(longitude)
    except (OverflowError, TypeError, ValueError):
        return None
    if (
        not math.isfinite(latitude) or not math.isfinite(longitude)
        or not -90.0 <= latitude <= 90.0
        or not -180.0 <= longitude <= 180.0
    ):
        return None
    return latitude, longitude


def _validated_config_int(config: dict[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        return default
    return value


def _validated_config_float(config: dict[str, Any], key: str, default: float, minimum: float, maximum: float) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        return default
    return number if math.isfinite(number) and minimum <= number <= maximum else default


def rank_alternatives(
    project_id: str,
    photo_id: str,
    folder: Path,
    by_id: dict[str, dict[str, Any]],
    moments: dict[str, Any],
    query: str,
    *,
    embeddings: dict[str, Any] | None = None,
    query_embedding: Any | None = None,
    vision_config: dict[str, Any] | None = None,
    exclude_ids: set[str] | None = None,
    result_limit: int = 12,
    media_type: str = "all",
    max_per_burst: int | None = None,
) -> dict[str, Any]:
    """Return local moment alternatives, semantic matches, or query results."""
    config = vision_config or {}
    if media_type not in {"all", "photo", "video"}:
        raise ValueError("media_type musi mieć wartość all, photo albo video.")
    # Keep the unfiltered source for the base timestamp and GPS: a media filter
    # may remove the base from the candidate pool, but must not erase its context.
    base_photo = by_id.get(photo_id)
    if media_type != "all":
        by_id = {
            candidate_id: photo for candidate_id, photo in by_id.items()
            if ("video" if photo.get("media_type") == "video" else "photo") == media_type
        }
    image_min = float(config.get("image_min_similarity", 0.77))
    image_margin = float(config.get("image_top_margin", 0.065))
    text_min = float(config.get("text_min_similarity", 0.088))
    text_margin = float(config.get("text_top_margin", 0.045))
    category_penalty = float(config.get("category_mismatch_penalty", 0.12))
    same_window_minutes = _validated_config_int(config, "same_moment_window_minutes", 60, 5, 360)
    same_geo_radius_m = _validated_config_float(config, "same_moment_geo_radius_m", 3000.0, 100.0, 50000.0)
    same_max_results = _validated_config_int(config, "same_moment_max_results", 36, 1, 200)
    geo_boost_weight = _validated_config_float(config, "similar_geo_boost_weight", 0.025, 0.0, 1.0)
    max_per_burst = max(1, int(max_per_burst or 1))
    exclude_set = set(exclude_ids or ())
    base_taken_at = _parse_taken_at(base_photo.get("taken_at")) if isinstance(base_photo, dict) else None
    base_coordinates = _coordinates_for_photo(base_photo)
    distance_by_id: dict[str, float | None] = {}

    def candidate_distance(candidate_id: str) -> float | None:
        if candidate_id in distance_by_id:
            return distance_by_id[candidate_id]
        candidate_coordinates = _coordinates_for_photo(by_id.get(candidate_id))
        distance: float | None = None
        if base_coordinates is not None and candidate_coordinates is not None:
            try:
                distance = haversine_m(*base_coordinates, *candidate_coordinates)
            except (TypeError, ValueError, OverflowError):
                distance = None
        distance_by_id[candidate_id] = distance
        return distance

    def fallback_same_moment_ids() -> list[str]:
        for episode in moments.get("episodes", []):
            if not isinstance(episode, dict):
                continue
            alternatives_map = episode.get("alternatives")
            alternatives = alternatives_map.get(photo_id) if isinstance(alternatives_map, dict) else None
            bursts = episode.get("bursts", [])
            if alternatives is None and isinstance(bursts, list):
                for burst in bursts:
                    if not isinstance(burst, dict):
                        continue
                    burst_ids = burst.get("photo_ids", [])
                    if isinstance(burst_ids, list) and photo_id in burst_ids:
                        alternatives = [candidate_id for candidate_id in burst_ids if candidate_id != photo_id]
                        break
            episode_ids = episode.get("photo_ids", [])
            if alternatives is None and isinstance(episode_ids, list) and photo_id in episode_ids:
                alternatives = [candidate_id for candidate_id in episode_ids if candidate_id != photo_id]
            if isinstance(alternatives, list):
                unique_ids = list(dict.fromkeys(
                    candidate_id for candidate_id in alternatives
                    if isinstance(candidate_id, str) and candidate_id in by_id
                    and candidate_id != photo_id and candidate_id not in exclude_set
                ))
                return unique_ids[:same_max_results]
        return []

    if base_taken_at is None:
        same_ids = fallback_same_moment_ids()
    else:
        window_seconds = same_window_minutes * 60
        timed_candidates: list[tuple[float, bool, float, str]] = []
        base_is_aware = base_taken_at.utcoffset() is not None
        for candidate_id, candidate in by_id.items():
            if candidate_id == photo_id or candidate_id in exclude_set:
                continue
            candidate_taken_at = _parse_taken_at(candidate.get("taken_at"))
            if candidate_taken_at is None or (candidate_taken_at.utcoffset() is not None) != base_is_aware:
                continue
            try:
                delta_s = (candidate_taken_at - base_taken_at).total_seconds()
            except (TypeError, ValueError, OverflowError):
                continue
            absolute_delta_s = abs(delta_s)
            if absolute_delta_s > window_seconds:
                continue
            distance_m = candidate_distance(candidate_id)
            if distance_m is not None and distance_m > same_geo_radius_m:
                continue
            timed_candidates.append((
                absolute_delta_s,
                distance_m is None,
                distance_m if distance_m is not None else math.inf,
                candidate_id,
            ))
        timed_candidates.sort()
        same_ids = [candidate[3] for candidate in timed_candidates[:same_max_results]]

    notes_by_id: dict[str, str] = {}
    notes_path = folder / "vision_notes.json"
    if notes_path.is_file() and not notes_path.is_symlink():
        try:
            document = json.loads(notes_path.read_text(encoding="utf-8"))
            items = document.get("photos", []) if isinstance(document, dict) else []
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    note_id, note = item.get("photo_id"), item.get("vision_notes")
                    if note_id in by_id and isinstance(note, str) and note.strip():
                        notes_by_id[note_id] = note[:600]
        except (OSError, UnicodeError, json.JSONDecodeError):
            notes_by_id = {}

    explicit_notes = dict(notes_by_id)
    # Vision analyzes one representative per burst. Let its description
    # provide local matching context for unselected photos in that burst.
    for episode in moments.get("episodes", []):
        if not isinstance(episode, dict):
            continue
        for burst in episode.get("bursts", []):
            if not isinstance(burst, dict):
                continue
            burst_ids = [pid for pid in burst.get("photo_ids", []) if pid in by_id]
            representative_note = next((notes_by_id[pid] for pid in burst_ids if pid in notes_by_id), "")
            if representative_note:
                for pid in burst_ids:
                    notes_by_id.setdefault(pid, representative_note)


    base_words, base_motifs, base_has_people, base_inside_car = image_features(notes_by_id.get(photo_id, ""))
    source_features = base_words | base_motifs
    # Only displayed same-moment cards are blocked; distant and over-limit
    # candidates remain available to similar ranking and text search.
    blocked = set(same_ids) | {photo_id} | exclude_set
    result_limit = max(1, min(24, int(result_limit)))
    burst_for_photo: dict[str, str] = {}
    for episode_index, episode in enumerate(moments.get("episodes", [])):
        if not isinstance(episode, dict):
            continue
        moment_key = str(episode.get("moment_id") or f"moment-{episode_index}")
        for burst_index, burst in enumerate(episode.get("bursts", [])):
            if not isinstance(burst, dict):
                continue
            burst_key = f"{moment_key}:{burst.get('burst_id') or burst_index}"
            for pid in burst.get("photo_ids", []):
                if pid in by_id:
                    burst_for_photo.setdefault(pid, burst_key)

    if query:
        # Build independent lexical and visual evidence for the same filtered
        # candidates. Lexical admission is deliberately never gated by cosine.
        lexical_by_id: dict[str, tuple[float, bool]] = {}
        cosine_by_id: dict[str, float] = {}
        for candidate_id, photo in by_id.items():
            if candidate_id in blocked:
                continue
            tags = photo.get("folder_tags", [])
            if not isinstance(tags, list):
                tags = []
            own_fields = [
                explicit_notes.get(candidate_id, ""),
                str(photo.get("relative_path") or ""),
                *(tag for tag in tags if isinstance(tag, str)),
            ]
            own_pass, own_strength = _lexical_strength(query, own_fields)
            inherited_note = notes_by_id.get(candidate_id, "")
            inherited_pass, inherited_strength = _lexical_strength(
                query, [inherited_note] if inherited_note and candidate_id not in explicit_notes else []
            )
            if own_pass:
                lexical_by_id[candidate_id] = (own_strength, True)
            elif inherited_pass:
                lexical_by_id[candidate_id] = (inherited_strength, False)

            vector = (embeddings or {}).get(candidate_id)
            if query_embedding is not None and vector is not None:
                try:
                    if len(query_embedding) == len(vector):
                        cosine_by_id[candidate_id] = float(
                            sum(float(a) * float(b) for a, b in zip(query_embedding, vector))
                        )
                except (TypeError, ValueError, OverflowError):
                    pass

        visual_eligible = [score for score in cosine_by_id.values() if score >= text_min]
        best_onnx_cos = max(visual_eligible, default=None)
        onnx_cutoff = (
            max(text_min, best_onnx_cos - text_margin)
            if best_onnx_cos is not None else None
        )
        # These nudges are calibrated on raw SigLIP 2 cosines and affect
        # ordering only; the API similarity remains the unmodified cosine.
        ranked: list[tuple[float, str, dict[str, Any]]] = []
        for candidate_id, photo in by_id.items():
            if candidate_id in blocked:
                continue
            cosine = cosine_by_id.get(candidate_id)
            onnx_pass = (
                cosine is not None and cosine >= text_min
                and onnx_cutoff is not None and cosine >= onnx_cutoff
            )
            lexical = lexical_by_id.get(candidate_id)
            lexical_pass = lexical is not None
            if not onnx_pass and not lexical_pass:
                continue
            if onnx_pass and lexical_pass:
                match_source = "hybrid"
                lexical_strength, is_explicit = lexical
                eff_weight = lexical_strength * (1.0 if is_explicit else 0.70)
                rank_score = cosine + HYBRID_LEXICAL_WEIGHT * eff_weight
            elif onnx_pass:
                match_source = "onnx"
                rank_score = cosine
            else:
                match_source = "lexical"
                lexical_strength, is_explicit = lexical
                eff_weight = lexical_strength * (1.0 if is_explicit else 0.70)
                base = max(cosine, text_min) if cosine is not None else text_min
                visual_tiebreak = (
                    LEXICAL_COSINE_TIEBREAK_WEIGHT * max(0.0, cosine) / text_min
                    if cosine is not None and text_min > 0 and cosine < text_min else 0.0
                )
                rank_score = base + LEXICAL_ONLY_WEIGHT * eff_weight + visual_tiebreak
            card = _photo_card(project_id, photo)
            card["similarity"] = round(cosine, 3) if cosine is not None else None
            card["match_source"] = match_source
            ranked.append((rank_score, candidate_id, card))

        ranked.sort(key=lambda item: (-round(item[0], 6), item[1]))
        burst_counts: dict[str, int] = {}
        query_cards = []
        for _rank_score, candidate_id, card in ranked:
            burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
            if burst_counts.get(burst_key, 0) >= max_per_burst:
                continue
            burst_counts[burst_key] = burst_counts.get(burst_key, 0) + 1
            query_cards.append(card)
            if len(query_cards) >= result_limit:
                break
        return {
            "same_moment": [_photo_card(project_id, by_id[pid]) for pid in same_ids],
            "similar": query_cards,
        }

    # Similar matches must have an actual Vision description. Inherited
    # burst context helps score an unselected base photo, but must not turn
    # every unlabelled frame in another burst into a duplicate suggestion.
    lexical_candidates: list[tuple[float, str]] = []
    strong_motifs = {"sea", "beach", "sunset", "cliff", "camel", "cattle", "trees", "coconut", "coffee_terrace", "vehicle", "mountain", "desert", "fog", "cave", "gate"}
    if source_features:
        for candidate_id, note in notes_by_id.items():
            if candidate_id in blocked or candidate_id not in explicit_notes:
                continue
            candidate_words, candidate_motifs, candidate_has_people, candidate_inside_car = image_features(note)
            if not base_has_people and not base_inside_car and (candidate_has_people or candidate_inside_car):
                continue
            if base_inside_car and not candidate_inside_car:
                continue
            shared_motifs = base_motifs & candidate_motifs
            shared_words = base_words & candidate_words
            matched_features = len(shared_motifs) + len(shared_words)
            if matched_features < 2 and not (shared_motifs & strong_motifs):
                continue
            candidate_features = candidate_words | candidate_motifs
            score = (2.0 * len(shared_motifs) + len(shared_words)) / math.sqrt(len(source_features) * len(candidate_features))
            lexical_candidates.append((score, candidate_id))

    base_vector = (embeddings or {}).get(photo_id)
    vector_candidates: list[tuple[float, str]] = []
    if base_vector is not None:
        base_categories = image_features(notes_by_id.get(photo_id, ""))[1]
        for candidate_id, candidate_vector in (embeddings or {}).items():
            if candidate_id in blocked or candidate_id not in by_id:
                continue
            try:
                if len(base_vector) != len(candidate_vector):
                    continue
                similarity = float(sum(float(a) * float(b) for a, b in zip(base_vector, candidate_vector)))
            except (TypeError, ValueError, OverflowError):
                continue
            # Category hints are derived only from visual descriptions, never
            # from arbitrary folder tags or source filenames.
            candidate_categories = image_features(notes_by_id.get(candidate_id, ""))[1]
            mismatch = bool(base_categories and candidate_categories and base_categories.isdisjoint(candidate_categories))
            visual_score = similarity - (category_penalty if mismatch else 0.0)
            if visual_score < image_min:
                continue
            vector_candidates.append((visual_score, candidate_id))

    scored = list(vector_candidates if base_vector is not None else lexical_candidates)
    if base_vector is not None and scored:
        best_visual_score = max(score for score, _candidate_id in scored)
        image_cutoff = max(image_min, best_visual_score - image_margin)
        # GEO affects ordering only: qualification and the adaptive ONNX cutoff
        # are both computed from the original visual scores.
        scored = [item for item in scored if item[0] >= image_cutoff]

    def geo_bonus(candidate_id: str) -> float:
        distance_m = candidate_distance(candidate_id)
        if distance_m is None or distance_m > same_geo_radius_m:
            return 0.0
        return geo_boost_weight * (1.0 - distance_m / same_geo_radius_m)

    scored.sort(key=lambda item: (-(item[0] + geo_bonus(item[1])), -item[0], item[1]))
    similar = []
    seen_bursts: set[str] = set()
    for score, candidate_id in scored:
        burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
        if burst_key in seen_bursts:
            continue
        seen_bursts.add(burst_key)
        card = _photo_card(project_id, by_id[candidate_id])
        card["similarity"] = round(score, 3)
        similar.append(card)
        if len(similar) >= result_limit:
            break
    return {
        "same_moment": [_photo_card(project_id, by_id[pid]) for pid in same_ids],
        "similar": similar,
    }

