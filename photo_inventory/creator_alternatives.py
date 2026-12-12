"""Local photo matching features and query ranking helpers for the creator."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any
import unicodedata

_POLISH_STOP_WORDS = set("""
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
""".split())
_MOTIF_ALIASES = {
    "sea": {"morze", "morza", "morzem", "morski", "morska", "morskie", "morskiego", "morskiej", "ocean", "oceanu", "woda", "wody", "wodzie", "fala", "fale", "fal", "wybrzeze", "wybrzeza"},
    "beach": {"plaza", "plazy", "plazowy", "plazowa", "plazowe", "piasek", "piaszczysty", "piaszczysta", "piaszczyste", "brzeg", "brzegu", "parasol"},
    "cliff": {"klif", "klifu", "klifem", "skala", "skaly", "skalist", "skalisty", "skalista", "skaliste", "skalistego", "skalnym", "urwisko", "zbocze", "zboczu"},
    "camel": {"wielblad", "wielblada", "wielblady", "wielbladem", "wielblady"},
    "cattle": {"krowa", "krowy", "krowe", "krowami", "byk", "bydlo"},
    "trees": {"baobab", "baobabu", "drzewo", "drzewa", "drzew", "palma", "palmy", "palm", "bananowiec", "bananowce"},
    "coffee_terrace": {"kawa", "kawe", "kawy", "filizanka", "filizanki", "taras", "tarasu", "tarasie"},
    "vehicle": {"terenowy", "terenowa", "terenowym", "samochod", "samochodu", "autem", "auto", "pojazd", "pojazdu"},
    "fog": {"mgla", "mgle", "mglisty", "mglista", "mgielny", "mgielna"},
    "cave": {"jaskinia", "jaskini", "jaskinie", "jaskiniach", "grota", "groty"},
    "gate": {"brama", "bramy", "bramie", "wrota", "wrot"},
}
_MOTIF_WORDS = set().union(*_MOTIF_ALIASES.values())
_PEOPLE_WORDS = {
    "kobieta", "kobiety", "kobiete", "kobieta", "mezczyzna", "mezczyzni", "mezczyzne", "osoba", "osoby", "osobe",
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
    ascii_text = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
    tokens = set(re.findall(r"[a-z0-9]{3,}", ascii_text))
    motif_tokens = {token for token in tokens if any(
        token.startswith(alias) or (len(token) >= 4 and alias.startswith(token))
        for aliases in _MOTIF_ALIASES.values() for alias in aliases
    )}
    motifs = {motif for motif, aliases in _MOTIF_ALIASES.items() if any(
        token.startswith(alias) or (len(token) >= 4 and alias.startswith(token))
        for token in tokens for alias in aliases
    )}
    words = tokens - _POLISH_STOP_WORDS - _MOTIF_WORDS - motif_tokens
    has_people = bool(tokens & _PEOPLE_WORDS) or any(
        token.startswith(prefix) for token in tokens for prefix in _PEOPLE_PREFIXES
    )
    inside_car = bool(tokens & _CAR_INTERIOR_WORDS) or any(
        token.startswith(prefix) for token in tokens for prefix in _CAR_INTERIOR_PREFIXES
    )
    return words, motifs, has_people, inside_car


def query_terms(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
    suffixes = ("ami", "ach", "owie", "ymi", "ych", "emu", "ego", "iej", "iem", "ow", "om", "em", "ie", "ym", "y", "a", "e", "u")
    result = []
    for token in re.findall(r"[a-z0-9]{2,}", normalized):
        if token in _POLISH_STOP_WORDS:
            continue
        stem = token
        for suffix in suffixes:
            if len(stem) - len(suffix) >= 3 and stem.endswith(suffix):
                stem = stem[:-len(suffix)]
                break
        if stem and stem not in result:
            result.append(stem)
    return result[:12]


def root_matches(left: str, right: str) -> bool:
    return left == right or (min(len(left), len(right)) >= 3 and (left.startswith(right) or right.startswith(left)))



def _photo_card(project_id: str, photo: dict[str, Any]) -> dict[str, Any]:
    return {
        "photo_id": photo["photo_id"], "relative_path": photo.get("relative_path", ""),
        "taken_at": photo.get("taken_at"), "media_type": photo.get("media_type", "photo"),
        "duration_s": photo.get("duration_s"), "has_audio": bool(photo.get("has_audio", False)),
        "thumb_url": f"/api/projects/{project_id}/preview/{photo['photo_id']}",
    }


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
) -> dict[str, Any]:
    """Return local burst alternatives, semantic matches, or query results."""
    config = vision_config or {}
    image_min = float(config.get("image_min_similarity", 0.77))
    image_margin = float(config.get("image_top_margin", 0.065))
    text_min = float(config.get("text_min_similarity", 0.088))
    text_margin = float(config.get("text_top_margin", 0.020))
    lexical_bonus = float(config.get("lexical_bonus", 0.06))
    category_penalty = float(config.get("category_mismatch_penalty", 0.12))
    same_ids: list[str] = []
    for episode in moments.get("episodes", []):
        if not isinstance(episode, dict):
            continue
        alternatives = episode.get("alternatives", {}).get(photo_id)
        if alternatives is None:
            for burst in episode.get("bursts", []):
                if isinstance(burst, dict) and photo_id in burst.get("photo_ids", []):
                    alternatives = [pid for pid in burst.get("photo_ids", []) if pid != photo_id]
                    break
        if alternatives is None and photo_id in episode.get("photo_ids", []):
            alternatives = [pid for pid in episode["photo_ids"] if pid != photo_id]
        if isinstance(alternatives, list):
            same_ids = list(dict.fromkeys(pid for pid in alternatives if pid in by_id and pid != photo_id))
            break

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
    moment_ids = set(same_ids)
    same_ids = [photo_id for photo_id in same_ids if photo_id not in (exclude_ids or set())]
    blocked = moment_ids | {photo_id} | (exclude_ids or set())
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
        if query_embedding is not None and embeddings:
            # ONNX text→image is intentionally content-only: filenames, folder
            # tags, notes, and lexical bonuses cannot admit or reorder vectors.
            onnx_results: dict[str, tuple[float, str]] = {}
            for candidate_id, vector in embeddings.items():
                if candidate_id in blocked or candidate_id not in by_id:
                    continue
                try:
                    if len(query_embedding) != len(vector):
                        continue
                    vector_score = float(sum(float(a) * float(b) for a, b in zip(query_embedding, vector)))
                except (TypeError, ValueError, OverflowError):
                    continue
                if vector_score < text_min:
                    continue
                burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
                previous = onnx_results.get(burst_key)
                if previous is None or vector_score > previous[0] or (vector_score == previous[0] and candidate_id < previous[1]):
                    onnx_results[burst_key] = (vector_score, candidate_id)
            text_cutoff = max(text_min, max((score for score, _candidate_id in onnx_results.values()), default=text_min) - text_margin)
            cards = []
            for score, candidate_id in sorted(
                (item for item in onnx_results.values() if item[0] >= text_cutoff),
                key=lambda pair: (-pair[0], pair[1]),
)[:result_limit]:
                card = _photo_card(project_id, by_id[candidate_id])
                card["similarity"] = round(score, 3)
                cards.append(card)
            return {
                "same_moment": [_photo_card(project_id, by_id[pid]) for pid in same_ids],
                "similar": cards,
            }

        requested_terms = query_terms(query)
        if requested_terms or query_embedding is not None:
            motif_stems = {
                motif: {query_terms(alias)[0] for alias in aliases if query_terms(alias)}
                for motif, aliases in _MOTIF_ALIASES.items()
            }
            query_motifs = {
                term: {motif for motif, stems in motif_stems.items() if any(root_matches(term, stem) for stem in stems)}
                for term in requested_terms
            }
            query_results: dict[str, tuple[float, str]] = {}
            for candidate_id, photo in by_id.items():
                if candidate_id in blocked:
                    continue
                tags = photo.get("folder_tags", [])
                if not isinstance(tags, list):
                    tags = []
                searchable_fields = [
                    explicit_notes.get(candidate_id, ""),
                    str(photo.get("relative_path") or ""),
                    *(tag for tag in tags if isinstance(tag, str)),
                ]
                searchable = " ".join(searchable_fields)
                candidate_terms = set(query_terms(searchable))
                candidate_motifs = {
                    motif for motif, stems in motif_stems.items()
                    if any(root_matches(candidate, stem) for candidate in candidate_terms for stem in stems)
                }
                term_hits = 0
                for term in requested_terms:
                    matched = any(root_matches(term, candidate) for candidate in candidate_terms)
                    matched = matched or bool(query_motifs.get(term, set()) & candidate_motifs)
                    term_hits += int(matched)
                normalized_query = " ".join(query.casefold().split())
                exact_phrase = any(
                    normalized_query in " ".join(re.sub(r"[_-]+", " ", field.casefold()).split())
                    for field in searchable_fields if normalized_query
                )
                lexical_ratio = 1.0 if exact_phrase else term_hits / max(1, len(requested_terms))
                lexical_pass = exact_phrase or (bool(requested_terms) and term_hits == len(requested_terms))
                vector_score = None
                vector = (embeddings or {}).get(candidate_id)
                if query_embedding is not None and vector is not None:
                    try:
                        if len(query_embedding) == len(vector):
                            # Stored vectors are float32-normalized on load; do
                            # not remap SigLIP cosine into a generic [0,1] scale.
                            vector_score = float(sum(float(a) * float(b) for a, b in zip(query_embedding, vector)))
                    except (TypeError, ValueError, OverflowError):
                        vector_score = None
                if vector_score is not None and vector_score < text_min and not lexical_pass:
                    continue
                if vector_score is None and not lexical_pass:
                    continue
                query_categories = image_features(query)[1]
                candidate_categories = set(candidate_motifs)
                mismatch = bool(query_categories and candidate_categories and query_categories.isdisjoint(candidate_categories))
                visual_component = vector_score if vector_score is not None else text_min
                if mismatch:
                    visual_component -= category_penalty
                combined = max(0.0, visual_component) + lexical_bonus * lexical_ratio
                combined = min(1.0, combined)
                burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
                previous = query_results.get(burst_key)
                if previous is None or combined > previous[0] or (combined == previous[0] and candidate_id < previous[1]):
                    query_results[burst_key] = (combined, candidate_id)
            query_cards = []
            for score, candidate_id in sorted(query_results.values(), key=lambda pair: (-pair[0], pair[1]))[:result_limit]:
                card = _photo_card(project_id, by_id[candidate_id])
                card["similarity"] = round(score, 3)
                query_cards.append(card)
            return {
                "same_moment": [_photo_card(project_id, by_id[pid]) for pid in same_ids],
                "similar": query_cards,
            }

    # Similar matches must have an actual Vision description. Inherited
    # burst context helps score an unselected base photo, but must not turn
    # every unlabelled frame in another burst into a duplicate suggestion.
    lexical_by_burst: dict[str, tuple[float, str]] = {}
    strong_motifs = {"sea", "beach", "cliff", "camel", "cattle", "trees", "coffee_terrace", "vehicle", "fog", "cave", "gate"}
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
            burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
            previous = lexical_by_burst.get(burst_key)
            if previous is None or score > previous[0] or (score == previous[0] and candidate_id < previous[1]):
                lexical_by_burst[burst_key] = (score, candidate_id)

    base_vector = (embeddings or {}).get(photo_id)
    vector_by_burst: dict[str, tuple[float, str]] = {}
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
            burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
            previous = vector_by_burst.get(burst_key)
            if previous is None or visual_score > previous[0] or (visual_score == previous[0] and candidate_id < previous[1]):
                vector_by_burst[burst_key] = (visual_score, candidate_id)

    ranking = vector_by_burst if base_vector is not None else lexical_by_burst
    scored = sorted(((score, candidate_id) for score, candidate_id in ranking.values()), key=lambda pair: (-pair[0], pair[1]))
    if base_vector is not None and scored:
        image_cutoff = max(image_min, scored[0][0] - image_margin)
        scored = [item for item in scored if item[0] >= image_cutoff]
    similar = []
    for score, candidate_id in scored[:result_limit]:
        card = _photo_card(project_id, by_id[candidate_id])
        card["similarity"] = round(score, 3)
        similar.append(card)
    return {
        "same_moment": [_photo_card(project_id, by_id[pid]) for pid in same_ids],
        "similar": similar,
    }

