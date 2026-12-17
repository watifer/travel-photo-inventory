"""Read-only audit helpers for saved Vision descriptions."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from ..project_scan import MOMENTS_SCHEMA

NEAR_DUPLICATE_JACCARD = 0.60

# STRONG markers guard photo batches and appear in the STRONG report section;
# WEAK markers are report-only and must never reject a batch response.
VISION_NOTE_MARKER_REGEXES = (
    (
        re.compile(r"^\s*(klip|tryptyk|nagranie|wideo|filmik|clip|video|triptych|footage)\b", re.IGNORECASE | re.UNICODE),
        re.compile(r"\b(klip|filmik|nagranie|clip|video)\s+(prezentuje|pokazuje|przedstawia|ukazuje|shows|presents)\b", re.IGNORECASE | re.UNICODE),
        re.compile(r"\bw kolejnych (ujęciach|klatkach)\b", re.IGNORECASE | re.UNICODE),
    ),
    (
        re.compile(r"\b(tryptyk\w*|klip\w*|wideo|nagrani\w+|filmik\w*|footage|video|clip)\b", re.IGNORECASE | re.UNICODE),
    ),
)

_ALPHANUMERIC_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_PAIR_STATES = ("same_burst", "same_moment", "different", "unknown")


class AuditReadError(ValueError):
    """A required project file could not be read or had an invalid shape."""


def normalize_vision_text(text: str) -> str:
    """Lowercase, collapse whitespace, and remove punctuation at both ends."""
    value = " ".join(text.lower().split())
    while value and unicodedata.category(value[0]).startswith("P"):
        value = value[1:].lstrip()
    while value and unicodedata.category(value[-1]).startswith("P"):
        value = value[:-1].rstrip()
    return " ".join(value.split())


def vision_tokens(text: str) -> tuple[str, ...]:
    """Return lowercase Unicode alphanumeric tokens, excluding underscores."""
    return tuple(_ALPHANUMERIC_TOKEN_RE.findall(normalize_vision_text(text)))


def has_strong_vision_marker(text: str) -> bool:
    return any(pattern.search(text) for pattern in VISION_NOTE_MARKER_REGEXES[0])


def has_weak_vision_marker(text: str) -> bool:
    return any(pattern.search(text) for pattern in VISION_NOTE_MARKER_REGEXES[1])


def _parse_moments(document: Any) -> tuple[dict[str, str], dict[str, tuple[str, str]]] | None:
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != MOMENTS_SCHEMA
        or not isinstance(document.get("episodes"), list)
        or not isinstance(document.get("photo_to_moment"), dict)
    ):
        return None

    photo_to_moment = document["photo_to_moment"]
    if any(not isinstance(photo_id, str) or not isinstance(moment_id, str) for photo_id, moment_id in photo_to_moment.items()):
        return None

    photo_to_burst: dict[str, tuple[str, str]] = {}
    for episode_index, episode in enumerate(document["episodes"], start=1):
        if not isinstance(episode, dict) or not isinstance(episode.get("moment_id"), str):
            return None
        bursts = episode.get("bursts", [])
        if not isinstance(bursts, list):
            return None
        moment_id = episode["moment_id"]
        for burst_index, burst in enumerate(bursts, start=1):
            if not isinstance(burst, dict) or not isinstance(burst.get("photo_ids", []), list):
                return None
            burst_id = burst.get("burst_id")
            if burst_id is not None and not isinstance(burst_id, str):
                return None
            burst_key = burst_id or f"episode-{episode_index}-burst-{burst_index}"
            for photo_id in burst.get("photo_ids", []):
                if not isinstance(photo_id, str):
                    return None
                if photo_id in photo_to_burst and photo_to_burst[photo_id] != (moment_id, burst_key):
                    return None
                photo_to_burst[photo_id] = (moment_id, burst_key)
    return photo_to_moment, photo_to_burst


def _classify_moment_pair_from_index(
    photo_id_a: str,
    photo_id_b: str,
    parsed: tuple[dict[str, str], dict[str, tuple[str, str]]] | None,
) -> str:
    if parsed is None:
        return "unknown"
    photo_to_moment, photo_to_burst = parsed
    moment_a = photo_to_moment.get(photo_id_a)
    moment_b = photo_to_moment.get(photo_id_b)
    if not isinstance(moment_a, str) or not isinstance(moment_b, str):
        return "unknown"
    if moment_a != moment_b:
        return "different"
    burst_a = photo_to_burst.get(photo_id_a)
    burst_b = photo_to_burst.get(photo_id_b)
    if burst_a is not None and burst_a == burst_b:
        return "same_burst"
    return "same_moment"


def classify_moment_pair(
    photo_id_a: str,
    photo_id_b: str,
    moments: dict[str, Any] | None,
) -> str:
    """Classify a pair using the persisted moments maps; missing data is unknown."""
    return _classify_moment_pair_from_index(photo_id_a, photo_id_b, _parse_moments(moments))


def _read_required_json(path: Path, label: str) -> Any:
    if not path.is_file():
        raise AuditReadError(f"brak pliku {label}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AuditReadError(f"nie można odczytać {label} ({type(exc).__name__})") from exc


def _empty_pair_counts() -> dict[str, int]:
    return {state: 0 for state in _PAIR_STATES}


def _pair_key(photo_id_a: str, photo_id_b: str) -> tuple[str, str]:
    return tuple(sorted((photo_id_a, photo_id_b)))


def audit_vision_notes_data(
    manifest: Any,
    vision_notes: Any,
    moments: Any = None,
    *,
    project: str = "(memory)",
    moments_status: str | None = None,
) -> dict[str, Any]:
    """Audit already-parsed project documents without writing to disk."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("photos"), list):
        raise AuditReadError("nieprawidłowy manifest.json")
    if not isinstance(vision_notes, dict) or not isinstance(vision_notes.get("photos"), list):
        raise AuditReadError("nieprawidłowy vision_notes.json")

    media_by_id: dict[str, dict[str, Any]] = {}
    for item in manifest["photos"]:
        if not isinstance(item, dict) or not isinstance(item.get("photo_id"), str):
            raise AuditReadError("nieprawidłowy wpis w manifest.json")
        photo_id = item["photo_id"]
        if photo_id in media_by_id:
            raise AuditReadError("powtórzony photo_id w manifest.json")
        media_by_id[photo_id] = item

    matched: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for index, item in enumerate(vision_notes["photos"], start=1):
        if not isinstance(item, dict) or not isinstance(item.get("vision_notes"), str):
            raise AuditReadError("nieprawidłowy wpis w vision_notes.json")
        photo_id = item.get("photo_id")
        if not isinstance(photo_id, str) or photo_id not in media_by_id:
            unmatched.append({
                "index": index,
                "photo_id": photo_id if isinstance(photo_id, str) else None,
                "vision_notes": item["vision_notes"],
            })
            continue
        media = media_by_id[photo_id]
        matched.append({
            "photo_id": photo_id,
            "vision_notes": item["vision_notes"],
            "relative_path": media.get("relative_path"),
            "media_type": media.get("media_type") or "photo",
            "taken_at": media.get("taken_at"),
        })

    strong_entries = [
        item for item in matched
        if item["media_type"] != "video" and has_strong_vision_marker(item["vision_notes"])
    ]
    # WEAK is cumulative: every STRONG row also appears in WEAK. These report
    # counts overlap and must not be added together.
    weak_entries = [
        item for item in matched
        if item["media_type"] != "video"
        and (
            has_weak_vision_marker(item["vision_notes"])
            or has_strong_vision_marker(item["vision_notes"])
        )
    ]

    # A notes file is expected to contain one row per manifest ID. Deduplicate IDs
    # for pairwise comparisons so malformed repeated rows cannot create self-pairs.
    unique_matched: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in matched:
        if item["photo_id"] not in seen_ids:
            seen_ids.add(item["photo_id"])
            unique_matched.append(item)

    normalized_by_id = {
        item["photo_id"]: normalize_vision_text(item["vision_notes"])
        for item in unique_matched
    }
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for photo_id, normalized in normalized_by_id.items():
        if normalized:
            exact_groups[normalized].append(photo_id)
    exact_pairs: set[tuple[str, str]] = set()
    for ids in exact_groups.values():
        exact_pairs.update(_pair_key(left, right) for left, right in combinations(ids, 2))

    tokens_by_id = {
        item["photo_id"]: set(vision_tokens(item["vision_notes"]))
        for item in unique_matched
    }
    token_to_ids: dict[str, list[str]] = defaultdict(list)
    for photo_id, tokens in tokens_by_id.items():
        for token in tokens:
            token_to_ids[token].append(photo_id)
    candidates: set[tuple[str, str]] = set()
    for ids in token_to_ids.values():
        if len(ids) > 1:
            candidates.update(_pair_key(left, right) for left, right in combinations(ids, 2))

    near_pairs: set[tuple[str, str]] = set()
    for pair in candidates - exact_pairs:
        left, right = pair
        left_tokens, right_tokens = tokens_by_id[left], tokens_by_id[right]
        union = left_tokens | right_tokens
        if union and len(left_tokens & right_tokens) / len(union) >= NEAR_DUPLICATE_JACCARD:
            near_pairs.add(pair)

    moment_index = _parse_moments(moments)
    if moments_status is None:
        moments_status = "ok" if moment_index is not None else "unavailable"
    moment_ids, burst_ids = moment_index if moment_index is not None else ({}, {})
    pair_classes = _empty_pair_counts()
    exact_pair_rows: list[dict[str, Any]] = []
    near_pair_rows: list[dict[str, Any]] = []
    for pair_set, rows in (
        (exact_pairs, exact_pair_rows),
        (near_pairs, near_pair_rows),
    ):
        for left, right in sorted(pair_set):
            relation = _classify_moment_pair_from_index(left, right, moment_index)
            pair_classes[relation] += 1
            left_tokens, right_tokens = tokens_by_id[left], tokens_by_id[right]
            union = left_tokens | right_tokens
            row: dict[str, Any] = {
                "photo_ids": [left, right],
                "relation": relation,
                "jaccard": len(left_tokens & right_tokens) / len(union) if union else None,
            }
            photo_details: list[dict[str, Any]] = []
            timestamps: list[float | None] = []
            for photo_id in (left, right):
                media = media_by_id[photo_id]
                burst = burst_ids.get(photo_id)
                photo_details.append({
                    "photo_id": photo_id,
                    "relative_path": media.get("relative_path"),
                    "media_type": media.get("media_type") or "photo",
                    "taken_at": media.get("taken_at"),
                    "moment_id": moment_ids.get(photo_id),
                    "burst_id": burst[1] if burst is not None else None,
                })
                taken_at = media.get("taken_at")
                try:
                    parsed = datetime.fromisoformat(taken_at) if isinstance(taken_at, str) else None
                    if parsed is not None and parsed.tzinfo is None:
                        parsed = parsed.astimezone()
                    timestamps.append(parsed.timestamp() if parsed is not None else None)
                except (OSError, OverflowError, ValueError):
                    timestamps.append(None)
            row["photo_details"] = photo_details
            row["time_delta_s"] = (
                abs(timestamps[0] - timestamps[1])
                if timestamps[0] is not None and timestamps[1] is not None
                else "n/d"
            )
            rows.append(row)

    return {
        "project": project,
        "status": "ok",
        "moments_status": moments_status,
        "entries": len(matched),
        "video_entries": sum(item["media_type"] == "video" for item in matched),
        "strong": len(strong_entries),
        "strong_entries": strong_entries,
        "weak": len(weak_entries),
        "weak_entries": weak_entries,
        "unmatched": len(unmatched),
        "unmatched_entries": unmatched,
        "exact": len(exact_pairs),
        "exact_pairs": exact_pair_rows,
        "near": len(near_pairs),
        "near_pairs": near_pair_rows,
        "pair_classes": pair_classes,
    }


def audit_vision_notes(project_dir: str | Path) -> dict[str, Any]:
    """Read manifest, notes and optional moments from one project directory."""
    folder = Path(project_dir)
    manifest = _read_required_json(folder / "manifest.json", "manifest.json")
    notes = _read_required_json(folder / "vision_notes.json", "vision_notes.json")
    moments: Any = None
    moments_status = "missing"
    moments_path = folder / "moments.json"
    if moments_path.exists():
        try:
            candidate = json.loads(moments_path.read_text(encoding="utf-8")) if moments_path.is_file() else None
        except (OSError, UnicodeError, json.JSONDecodeError):
            candidate = None
        if _parse_moments(candidate) is not None:
            moments, moments_status = candidate, "ok"
        else:
            moments_status = "invalid"
    return audit_vision_notes_data(
        manifest, notes, moments, project=folder.name, moments_status=moments_status,
    )


def audit_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Return the small, JSON-friendly counter set used by ``run_describe``."""
    return {
        "entries": report["entries"],
        "video_entries": report["video_entries"],
        "strong": report["strong"],
        "weak": report["weak"],
        "exact": report["exact"],
        "near": report["near"],
        "unmatched": report["unmatched"],
        "pair_classes": dict(report["pair_classes"]),
        "moments_status": report["moments_status"],
    }


def empty_audit_row(project: str, status: str) -> dict[str, Any]:
    return {
        "project": project,
        "status": status,
        "moments_status": "unavailable",
        "entries": 0,
        "video_entries": 0,
        "strong": 0,
        "strong_entries": [],
        "weak": 0,
        "weak_entries": [],
        "unmatched": 0,
        "unmatched_entries": [],
        "exact": 0,
        "exact_pairs": [],
        "near": 0,
        "near_pairs": [],
        "pair_classes": _empty_pair_counts(),
    }


def audit_projects_root(projects_root: str | Path) -> list[dict[str, Any]]:
    """Audit immediate project subdirectories, retaining per-project read errors."""
    root = Path(projects_root)
    if not root.is_dir():
        raise AuditReadError("katalog projektów nie istnieje lub nie jest katalogiem")
    reports: list[dict[str, Any]] = []
    try:
        directories = sorted(
            (entry for entry in root.iterdir() if entry.is_dir() and not entry.is_symlink()),
            key=lambda entry: (entry.name.casefold(), entry.name),
        )
    except OSError as exc:
        raise AuditReadError(f"nie można odczytać katalogu projektów ({type(exc).__name__})") from exc
    for directory in directories:
        try:
            reports.append(audit_vision_notes(directory))
        except AuditReadError as exc:
            reports.append(empty_audit_row(directory.name, str(exc)))
    return reports
