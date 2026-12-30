"""Loopback-only, lightweight browser workflow for creating a family travel film."""
from __future__ import annotations

import copy
import io
from dataclasses import replace as dataclass_replace
import json
import math
import mimetypes
import os
import re
import secrets
import unicodedata
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .ai.config import load_api_key, normalize_model_name
from .ai.style_metrics import METRIC_NAMES
from .core import _is_link_or_junction as _core_is_link_or_junction
from .video_comments import normalize_comments
from . import merge as _merge
from .creator_alternatives import rank_alternatives
from .project_scan import _atomic_write_json, _contains_private_location_data, safe_project_id
from . import locations as _locations

RENDER_PROFILES = ("draft", "final")
RENDER_TEST_DIR = "test_renders"
RENDER_TEST_NAME_RE = re.compile(r"test_s(\d{3})-(\d{3})_(draft|final)\.mp4")


_MP4_TRANSLITERATION = str.maketrans({
    "ą": "a", "ć": "c", "ę": "e", "ł": "l", "ń": "n", "ó": "o", "ś": "s", "ź": "z", "ż": "z",
    "Ą": "A", "Ć": "C", "Ę": "E", "Ł": "L", "Ń": "N", "Ó": "O", "Ś": "S", "Ź": "Z", "Ż": "Z",
})


def _mp4_stem(title: str | None) -> str | None:
    """ASCII file-name stem from a project name: Polish letters are transliterated before
    special characters are removed, so "plaży" becomes "plazy" rather than "pla-y"."""
    if not isinstance(title, str) or not title.strip():
        return None
    translated = title.strip().translate(_MP4_TRANSLITERATION)
    ascii_text = unicodedata.normalize("NFKD", translated).encode("ascii", "ignore").decode("ascii")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", ascii_text).strip("._-")[:80]
    return stem or None


def _render_output_name(project_id: str, profile: str, title: str | None = None) -> str:
    """Deterministic MP4 name, e.g. `Plazy-w-Gdansku_draft.mp4` (from the project name) or
    `sample-trip_draft.mp4` (from the project slug when no name is available)."""
    stem = _mp4_stem(title) or safe_project_id(project_id)
    return f"{stem}_{profile}.mp4"


def _render_output_candidates(project_id: str, profile: str, title: str | None) -> list[str]:
    """Names to look for, newest first: current name, slug-based name from earlier builds,
    and the pre-project legacy `output_<profile>.mp4`. Existing files are never renamed."""
    names = [_render_output_name(project_id, profile, title)]
    for name in (_render_output_name(project_id, profile), _legacy_output_name(profile)):
        if name not in names:
            names.append(name)
    return names


def _legacy_output_name(profile: str) -> str:
    """Name used by renders made before the project-based naming (kept for compatibility)."""
    return f"output_{profile}.mp4"

STORY_STYLE_CHOICES = ("warm", "humorous", "adventurous", "documentary")
DEFAULT_STORY_STYLE = "warm"
AI_HISTORY_FILE = "storyboard_ai_history.json"
AI_HISTORY_SCHEMA = "storyboard-ai-history-v1"
AI_HISTORY_LIMIT = 5
FEEDBACK_PREVIEW_CHARS = 160


def _feedback_preview(feedback: str) -> str:
    return " ".join(feedback.split())[:FEEDBACK_PREVIEW_CHARS]
from .render import crop_eligibility_and_bands

CREATOR_STATE_SCHEMA = "creator-state-v1"
PHOTO_ID_RE = re.compile(r"^[0-9a-f]{12}$")
STYLE_THREAD_ALIAS_RE = re.compile(r"^C[0-9]{2,4}$", flags=re.ASCII)
_VISUAL_REVIEW_RETRY_REASON_CODES = frozenset({
    "max_tokens", "invalid_json", "empty_response", "merge_validation",
    "storyboard_validation", "timeout", "api_error", "api_error_4xx", "unexpected_error",
})
_STYLE_FLOAT_METRICS = frozenset({
    "empty_caption_ratio", "caption_word_count_average", "empty_photo_caption_ratio",
})
_STYLE_RATIO_METRICS = frozenset({"empty_caption_ratio", "empty_photo_caption_ratio"})


def _clean_story_threads(value: Any) -> list[dict[str, Any]] | None:
    """Keep only bounded internal themes and well-formed visual-review aliases."""
    if not isinstance(value, list):
        return None
    cleaned: list[dict[str, Any]] = []
    for item in value[:3]:
        if not isinstance(item, dict):
            continue
        theme, aliases = item.get("theme"), item.get("aliases")
        if (not isinstance(theme, str) or not theme.strip() or len(theme.strip()) > 160
                or _contains_private_location_data(theme) or not isinstance(aliases, list)):
            continue
        safe_aliases = list(dict.fromkeys(
            alias for alias in aliases[:10]
            if isinstance(alias, str) and STYLE_THREAD_ALIAS_RE.fullmatch(alias)
        ))
        if len(safe_aliases) < 2:
            continue
        cleaned.append({"theme": theme.strip(), "aliases": safe_aliases[:3]})
    return cleaned or None


def _clean_style_metrics(value: Any) -> dict[str, int | float] | None:
    """Preserve expected finite numeric metrics without recomputing them."""
    if not isinstance(value, dict):
        return None
    cleaned: dict[str, int | float] = {}
    for key in METRIC_NAMES:
        metric = value.get(key)
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            continue
        if isinstance(metric, int):
            if not 0 <= metric <= 1_000_000_000:
                continue
        elif not math.isfinite(metric) or not 0 <= metric <= 1_000_000_000:
            continue
        if key not in _STYLE_FLOAT_METRICS and not isinstance(metric, int):
            continue
        if key in _STYLE_RATIO_METRICS and metric > 1:
            continue
        cleaned[key] = metric
    return cleaned or None


def _clean_visual_review_diagnostics(value: Any) -> dict[str, Any] | None:
    """Keep only bounded, non-sensitive review metrics in storyboard.json."""
    if not isinstance(value, dict):
        return None
    flags = ("enabled", "used", "fallback")
    if any(not isinstance(value.get(key), bool) for key in flags):
        return None
    cleaned: dict[str, Any] = {key: value[key] for key in flags}
    for key in ("facts_truncated", "answers_truncated"):
        if isinstance(value.get(key), bool):
            cleaned[key] = value[key]
    reason = value.get("fallback_reason")
    if reason is None:
        cleaned["fallback_reason"] = None
    elif isinstance(reason, str) and len(reason) <= 500 and not _contains_private_location_data(reason):
        cleaned["fallback_reason"] = reason
    else:
        cleaned["fallback_reason"] = None
    for key in ("candidates_count", "thumbnail_count", "candidates_without_preview", "kept_count", "retries"):
        count = value.get(key)
        if isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 1_000_000:
            cleaned[key] = count
    dropped = value.get("dropped_photo_ids")
    if isinstance(dropped, list):
        cleaned["dropped_photo_ids"] = list(dict.fromkeys(
            photo_id for photo_id in dropped[:1000]
            if isinstance(photo_id, str) and PHOTO_ID_RE.fullmatch(photo_id)
        ))
    retry_reasons = value.get("retry_reasons")
    if isinstance(retry_reasons, list):
        cleaned["retry_reasons"] = [
            reason for reason in retry_reasons[:10]
            if isinstance(reason, str) and reason in _VISUAL_REVIEW_RETRY_REASON_CODES
        ]
    for key in ("thumbnails_kb", "duration_s"):
        metric = value.get(key)
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            continue
        if isinstance(metric, int):
            if 0 <= metric <= 1_000_000_000:
                cleaned[key] = round(float(metric), 3)
        elif math.isfinite(metric) and 0 <= metric <= 1_000_000_000:
            cleaned[key] = round(metric, 3)
    story_threads = _clean_story_threads(value.get("story_threads"))
    if story_threads is not None:
        cleaned["story_threads"] = story_threads
    style_metrics = _clean_style_metrics(value.get("style_metrics"))
    if style_metrics is not None:
        cleaned["style_metrics"] = style_metrics
    return cleaned


def _storyboard_job_completion(result: Any) -> str:
    """Completion text: the Vision/fallback status plus any missing-comment notices."""
    message = _storyboard_base_completion(result)
    notes = result.get("comment_warnings") if isinstance(result, dict) else None
    if isinstance(notes, list) and notes:
        message = f"{message} " + " ".join(str(note) for note in notes)
    return message


def _storyboard_base_completion(result: Any) -> str:
    """Tell Creator users whether the saved storyboard used Vision or its fallback."""
    if not isinstance(result, dict):
        return "Gotowe."
    review = result.get("visual_review")
    if not isinstance(review, dict):
        return "Gotowe — storyboard zapisany."
    if review.get("fallback") is True:
        reason = review.get("fallback_reason")
        if isinstance(reason, str) and reason.startswith("Krok 2 nie powiódł się"):
            return "Gotowe — przegląd miniatur Vision nie powiódł się; zapisano bezpieczny storyboard tekstowy z Etapu 1."
        return "Gotowe — przegląd miniatur Vision pominięto; zapisano storyboard tekstowy z Etapu 1."
    if review.get("used") is True:
        return "Gotowe — storyboard ukończony po przeglądzie miniatur Vision."
    return "Gotowe — storyboard zapisany bez przeglądu miniatur Vision."


def _restore_preserve_full_frame_flags(new_scenes: list[dict[str, Any]], old_scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Transfer opt-in flags one-to-one by stable scene_id, then by photo occurrence."""
    by_scene_id = {
        scene.get("scene_id"): scene for scene in old_scenes
        if isinstance(scene, dict) and isinstance(scene.get("scene_id"), str)
        and scene.get("scene_type", "photo") == "photo"
    }
    used: set[int] = set()
    queues: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, scene in enumerate(old_scenes):
        if isinstance(scene, dict) and scene.get("scene_type", "photo") == "photo" and isinstance(scene.get("photo_id"), str):
            queues.setdefault(scene["photo_id"], []).append((index, scene))
    result = []
    for raw in new_scenes:
        scene = dict(raw)
        if scene.get("scene_type", "photo") != "photo" or not isinstance(scene.get("photo_id"), str):
            scene.pop("preserve_full_frame", None)
            result.append(scene)
            continue
        stable_id = scene.get("scene_id") if isinstance(scene.get("scene_id"), str) else None
        stable_match = by_scene_id.get(stable_id) if stable_id else None
        match_index = next((index for index, old in enumerate(old_scenes) if old is stable_match), None) if stable_match is not None else None
        if stable_match is not None:
            if match_index in used or stable_match.get("photo_id") != scene.get("photo_id"):
                if match_index is not None:
                    used.add(match_index)
                match = None
            else:
                match = stable_match
        else:
            match = None
            for old_index, candidate in queues.get(scene["photo_id"], []):
                if old_index not in used:
                    match, match_index = candidate, old_index
                    break
        if match is not None and match_index is not None:
            used.add(match_index)
            if isinstance(match.get("scene_id"), str):
                scene["scene_id"] = match["scene_id"]
            if match.get("preserve_full_frame") is True:
                scene["preserve_full_frame"] = True
            else:
                scene.pop("preserve_full_frame", None)
        else:
            scene.pop("preserve_full_frame", None)
        result.append(scene)
    return result


def render_page(token: str) -> bytes:
    page = Path(__file__).with_name("creator_ui.html").read_text(encoding="utf-8")
    return page.replace("__TOKEN__", json.dumps(token)).encode("utf-8")


MUSIC_VOLUME_LEVELS = (0.2, 0.4, 0.65)


def normalize_music_volume(value: Any) -> float:
    """Map legacy/custom settings to one of the safe, non-silent UI levels."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.4
    if not math.isfinite(number) or number <= 0:
        return 0.4
    return min(MUSIC_VOLUME_LEVELS, key=lambda level: abs(level - number))


def _write_json_keep_mtime(path: Path, payload: dict[str, Any], keep_mtime_ns: int | None = None) -> None:
    """Write a read-time default or migration without counting it as a user edit.

    Listing projects reads state; when that read fills in defaults or migrates an old file, the file
    keeps its previous modification time (or the given one), so "last modified" reflects real edits.
    """
    previous_ns = keep_mtime_ns
    if previous_ns is None and path.exists():
        previous_ns = path.stat().st_mtime_ns
    _atomic_write_json(path, payload)
    if previous_ns is not None:
        try:
            os.utime(path, ns=(path.stat().st_atime_ns, previous_ns))
        except OSError:
            pass


def _project_activity_at(folder: Path, state_file_data: Any = None) -> datetime | None:
    """Latest modification time inside a project folder (files only, hidden and *.tmp skipped).

    Any saved change (storyboard, comments, renders, quick voice-over swaps, TTS cache) touches a
    file below the folder, so the newest file mtime is the project's "last modified" moment. An
    optional `updated_at` stored in creator_state.json counts too; the later of the two wins.
    """
    candidates: list[datetime] = []
    if isinstance(state_file_data, dict) and isinstance(state_file_data.get("state"), dict):
        stored = _parse_project_datetime(state_file_data["state"].get("updated_at"))
        if stored is not None:
            candidates.append(stored)
    newest_ns: int | None = None
    for current, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames[:] = [name for name in dirnames if not name.startswith(".") and not os.path.islink(os.path.join(current, name))]
        for name in filenames:
            if name.startswith(".") or name.endswith(".tmp"):
                continue
            path = Path(current, name)
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                continue
            if newest_ns is None or mtime_ns > newest_ns:
                newest_ns = mtime_ns
    if newest_ns is not None:
        candidates.append(datetime.fromtimestamp(newest_ns / 1_000_000_000, tz=timezone.utc))
    if not candidates:
        folder_stat = folder.stat()
        candidates.append(datetime.fromtimestamp(folder_stat.st_mtime, tz=timezone.utc))
    return max(candidates)


def _parse_project_datetime(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and math.isfinite(value):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _is_link_or_junction(path: Path) -> bool:
    if _core_is_link_or_junction(path):
        return True
    if os.name != "nt":
        return False
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except FileNotFoundError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _path_has_link_component(path: Path) -> bool:
    absolute = path.absolute()
    return any(_is_link_or_junction(component) for component in (absolute, *absolute.parents))


def _rmtree_readonly_retry(function: Callable[..., Any], path: str, error_info: tuple[Any, BaseException, Any]) -> None:
    error = error_info[1]
    if not isinstance(error, PermissionError):
        raise error
    target = Path(path)
    try:
        if not _is_link_or_junction(target):
            os.chmod(target, stat.S_IREAD | stat.S_IWRITE)
        function(path)
    except OSError:
        raise error


def _manifest_has_video(folder: Path) -> bool:
    path = folder / "manifest.json"
    try:
        if path.is_symlink() or not path.is_file():
            return False
        manifest = json.loads(path.read_text(encoding="utf-8"))
        return any(isinstance(item, dict) and item.get("media_type") == "video" for item in manifest.get("photos", [])) if isinstance(manifest, dict) else False
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False


def _clean_state(
    state: dict[str, Any],
    *,
    base: dict[str, Any] | None = None,
    voice_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    from .tts import VOICE_PRESETS, default_voice_id
    allowed_voice_ids = list(dict.fromkeys(
        voice_id for voice_id in (voice_ids or ()) if isinstance(voice_id, str)
    )) or list(VOICE_PRESETS)
    default_voice = default_voice_id(allowed_voice_ids)
    previous = dict(base or {})
    text_fields = {
        "project_name": 120, "title": 120, "source_dir": 2048, "music_path": 2048, "notes": 4000, "answers": 4000,
        "created_at": 64,
        "subtitle": 100, "year": 100, "focus_person": 240,
        "credit_people": 500, "credit_places": 500, "credit_other": 2000,
    }
    for key, limit in text_fields.items():
        if key not in state:
            continue
        value = state[key]
        if not isinstance(value, str) or len(value) > limit:
            raise ValueError(f"Nieprawidłowa wartość pola {key}.")
        previous[key] = value.strip() if key != "notes" else value
    if "project_name" not in previous:
        # Compatibility for direct app callers using the pre-project_name shape.
        previous["project_name"] = previous.get("title", "")
    choices = {
        "narration_mode": {"subtitles", "voiceover"},
        "voice_speed": {"slow", "normal", "fast"},
        "pace": {"spokojne", "naturalne", "dynamiczne"},
        "ordering_mode": {"auto", "chronological", "thematic", "person"},
        "duration_preset": {"short", "standard", "long", "custom"},
        "transitions": {"classic", "mixed", "dynamic"},
        "motion": {"soft", "standard", "off"},
        "portrait_background": {"blur", "black"},
        "landscape_fit": {"blur", "fill"},
        "caption_style": {"cinema", "adaptive", "box"},
        "video_encoder": {"auto", "libx264", "h264_qsv"},
        "narrator_mode": {"auto", "we", "i", "impersonal"},
        "story_style": set(STORY_STYLE_CHOICES),
    }
    for key, allowed in choices.items():
        if key in state:
            if state[key] not in allowed:
                raise ValueError(f"Nieprawidłowa wartość pola {key}.")
            previous[key] = state[key]
    if "selected_concept" in state:
        value = state["selected_concept"]
        if value is not None and (isinstance(value, bool) or value not in (1, 2, 3)):
            raise ValueError("Wybierz jedną z trzech opowieści.")
        previous["selected_concept"] = value
    if "answers_by_question" in state:
        mapping = state["answers_by_question"]
        if not isinstance(mapping, dict) or len(mapping) > 40:
            raise ValueError("Nieprawidłowa mapa odpowiedzi na pytania.")
        normalized_mapping = {}
        for question, answer in mapping.items():
            if not isinstance(question, str) or not isinstance(answer, str) or len(question) > 500 or len(answer) > 400:
                raise ValueError("Nieprawidłowa mapa odpowiedzi na pytania.")
            key = " ".join(question.split()).casefold()
            value = answer.strip()
            if key and value:
                normalized_mapping[key] = value
        if sum(len(key) + len(value) for key, value in normalized_mapping.items()) > 16000:
            raise ValueError("Mapa odpowiedzi na pytania jest za długa.")
        previous["answers_by_question"] = normalized_mapping
    for key in ("include_intro", "include_credits", "include_outro", "ai_include_videos", "ai_manual_edit_since_ai",
                "use_gps_locations", "auto_place_facts"):
        if key in state:
            if not isinstance(state[key], bool):
                raise ValueError(f"Pole {key} musi być włączone albo wyłączone.")
            previous[key] = state[key]
    if "ai_undo_count" in state:
        value = state["ai_undo_count"]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= AI_HISTORY_LIMIT:
            raise ValueError("Nieprawidłowa liczba cofnięć AI.")
        previous["ai_undo_count"] = value
    for key, limit in (("last_ai_feedback_preview", FEEDBACK_PREVIEW_CHARS), ("last_ai_saved_at", 64)):
        if key in state:
            value = state[key]
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError(f"Nieprawidłowa wartość pola {key}.")
            previous[key] = value
    for key in ("min_scenes", "max_scenes"):
        if key in state:
            value = state[key]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 1000:
                raise ValueError("Liczba scen musi mieścić się w zakresie 1–1000.")
            previous[key] = value
    if "music_volume" in state:
        value = state["music_volume"]
        if value in (None, ""):
            volume = 0.4
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) > 1:
            raise ValueError("Głośność muzyki musi być liczbą z zakresu 0–1.")
        else:
            volume = normalize_music_volume(value)
        previous["music_volume"] = volume
    else:
        previous["music_volume"] = normalize_music_volume(previous.get("music_volume", 0.4))
    if previous.get("min_scenes", 1) > previous.get("max_scenes", 65):
        raise ValueError("Minimalna liczba scen nie może przekraczać maksymalnej.")
    previous.setdefault("pace", "naturalne")
    previous.setdefault("ordering_mode", "auto")
    previous.setdefault("duration_preset", "standard")
    previous.setdefault("min_scenes", 15)
    previous.setdefault("max_scenes", 35)
    previous.setdefault("include_intro", True)
    previous.setdefault("include_credits", True)
    previous.setdefault("include_outro", True)
    previous.setdefault("ai_include_videos", False)
    previous.setdefault("auto_place_facts", True)
    previous.setdefault("transitions", "mixed")
    previous.setdefault("motion", "standard")
    previous.setdefault("portrait_background", "blur")
    previous.setdefault("landscape_fit", "fill")
    previous.setdefault("caption_style", "cinema")
    previous.setdefault("narration_mode", "subtitles")
    if "voice_id" in state:
        previous["voice_id"] = state["voice_id"]
    if previous.get("voice_id") not in allowed_voice_ids:
        # Compatibility: projects saved when only `marek`/`piotr` existed keep
        # working and smoothly switch to the default voice of the current config.
        previous["voice_id"] = default_voice
    previous.setdefault("voice_speed", "normal")
    previous.setdefault("video_encoder", "auto")
    previous.setdefault("narrator_mode", "auto")
    return previous


def _ruamel_yaml() -> Any:
    try:
        from ruamel.yaml import YAML
    except ImportError as exc:
        raise ValueError(
            'Brakuje pakietu ruamel.yaml potrzebnego do zapisu config.yaml. '
            'Zainstaluj go poleceniem: python -m pip install -e ".[ai]"'
        ) from exc
    yaml_rt = YAML(typ="rt")
    yaml_rt.preserve_quotes = True
    yaml_rt.width = 4096
    return yaml_rt


_PROVIDER_LABELS = {"google+osm": "Google + OSM", "google": "Google Places", "osm": "OpenStreetMap", "cache": "Cache"}


def _masked_maps_key(key: str) -> str:
    """Shows only the public prefix and the last 4 characters, e.g. 'AIza…1234'."""
    return f"{key[:4]}…{key[-4:]}" if len(key) >= 12 else "••••" + key[-4:]


def _clean_custom_label(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > 300:
        raise ValueError("Nazwa miejsca jest nieprawidłowa.")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Nazwa miejsca nie może zawierać znaków sterujących.")
    cleaned = " ".join(value.split())
    if len(cleaned) > 120:
        raise ValueError("Nazwa miejsca może mieć najwyżej 120 znaków.")
    return cleaned


def _locations_completion_message(result: Any) -> str:
    if not isinstance(result, dict):
        return "Gotowe."
    if result.get("status") == "ok":
        label = _PROVIDER_LABELS.get(str(result.get("provider_summary")), "brak")
        return f"Rozpoznano miejsca z GPS: {result.get('stops', 0)} przystanków (źródło: {label})."
    if result.get("status") == "off":
        return str(result.get("message") or "Gotowe.")
    return str(result.get("message") or "Gotowe.")


class _ProgressPlaceResolver(_locations.PlaceResolver):
    """PlaceResolver that reports one step per stop to the background job."""

    def __init__(self, *args: Any, progress: Callable[[int, int, str], None] | None = None,
                 total: int = 0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._progress = progress
        self._total = total
        self._done = 0

    def place_for(self, lat: float, lon: float) -> dict[str, Any]:
        place = super().place_for(lat, lon)
        self._done += 1
        if self._progress is not None:
            total = max(self._total, self._done)
            self._progress(self._done, total, f"Nazwy miejsc GPS: {self._done} z {total}")
        return place


# Cloud TTS keys live in the repository .env next to GEMINI_API_KEY; the UI only sees masked status.
_CLOUD_KEY_FIELDS = (
    ("google_cloud", "google_cloud_api_key", "GOOGLE_CLOUD_TTS_API_KEY"),
    ("elevenlabs", "elevenlabs_api_key", "ELEVENLABS_API_KEY"),
    ("google_maps", "google_maps_api_key", "GOOGLE_MAPS_API_KEY"),
)
_SECRET_ENV_NAMES = ("GEMINI_API_KEY", "GOOGLE_CLOUD_TTS_API_KEY", "ELEVENLABS_API_KEY", "GOOGLE_MAPS_API_KEY")


def _env_file_text(existing: str, updates: dict[str, str | None]) -> str:
    """Return .env text with KEY=value lines replaced, appended, or removed (value None).

    Other lines, comments and their order are kept as they are.
    """
    remaining = dict(updates)
    output: list[str] = []
    for line in existing.splitlines():
        name = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else ""
        if name and name in remaining:
            value = remaining.pop(name)
            if value is not None:
                output.append(f"{name}={value}")
            continue
        output.append(line)
    output.extend(f"{name}={value}" for name, value in remaining.items() if value is not None)
    return "\n".join(output) + "\n" if output else ""


def _new_commented_map() -> Any:
    from ruamel.yaml.comments import CommentedMap
    return CommentedMap()


def _load_config_document(text: str) -> Any:
    """Parse YAML keeping comments; an empty file is an empty mapping."""
    loaded = _ruamel_yaml().load(text)
    if loaded is None:
        return _new_commented_map()
    if not isinstance(loaded, dict):
        raise ValueError("korzeń config.yaml musi być mapą")
    return loaded


def _dump_config_document(document: Any) -> str:
    import io
    buffer = io.StringIO()
    _ruamel_yaml().dump(document, buffer)
    return buffer.getvalue()


class ProjectBusyError(RuntimeError):
    """Raised when a project is being modified by a background job."""


class ProjectExistsError(ValueError):
    """Raised when a duplicate would overwrite an existing project folder."""


# Analysis and plan files that a duplicate keeps. Render output (output_*.mp4,
# .creator_last_output), TTS cache, locks/temp files, storyboard_preview.html
# (regenerated by the pipeline) and symlinks are deliberately not copied.
PROJECT_DUPLICATE_FILES = (
    "creator_state.json",
    "manifest.json",
    "moments.json",
    "vision_notes.json",
    "story_concepts.json",
    "storyboard.json",
    "embeddings.npz",
    "user_notes.txt",
    "locations.json",
)


def _open_folder_in_file_manager(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _auto_place_facts_choice(payload: dict[str, Any], state: dict[str, Any]) -> bool:
    """The request's value when it is a boolean, else the project's saved choice. A missing key means True."""
    value = payload.get("auto_place_facts")
    if isinstance(value, bool):
        return value
    return state.get("auto_place_facts") is not False


def _skipped_duplicate_count(manifest: dict[str, Any]) -> int:
    """How many identical copies the last scan skipped; 0 for manifests written before this was recorded."""
    summary = manifest.get("summary") if isinstance(manifest.get("summary"), dict) else {}
    value = summary.get("skipped_duplicate_count", 0)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


class CreatorApp:
    def __init__(
        self,
        repo_root: str | os.PathLike[str] | None = None,
        *,
        folder_opener: Callable[[Path], None] | None = None,
    ):
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
        self.data_root = self.repo_root / "data"
        if self.data_root.is_symlink():
            raise ValueError("Katalog danych nie może być linkiem symbolicznym.")
        self.project_root = self.data_root / "story_projects"
        if self.project_root.is_symlink():
            raise ValueError("Katalog projektów nie może być linkiem symbolicznym.")
        self.project_root.mkdir(parents=True, exist_ok=True)
        if self.project_root.resolve(strict=True).parent != self.data_root.resolve(strict=True):
            raise ValueError("Katalog projektów musi znajdować się bezpośrednio w lokalnym katalogu data.")
        self.config_path = self.repo_root / "config.yaml"
        self.secret_path = self.repo_root / "data" / "creator_secrets.json"
        self.jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = threading.RLock()
        self.active_project_jobs: dict[str, str] = {}
        self.active_render_jobs: set[str] = set()
        self.project_mutation_locks: dict[str, threading.RLock] = {}
        self.last_rendered_outputs: dict[str, str] = {}
        self._merge_probe_cache: dict[tuple[str, int, int], Any] = {}
        self.source_folder_opener = folder_opener or _open_folder_in_file_manager

    def _default_landscape_fit(self) -> str:
        try:
            import yaml
            if self.config_path.is_file() and not self.config_path.is_symlink():
                document = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
                render = document.get("render", {}) if isinstance(document, dict) else {}
                value = render.get("landscape_fit", "fill") if isinstance(render, dict) else "fill"
                return value if value in {"blur", "fill"} else "fill"
        except Exception:
            pass
        return "fill"

    def _tts_config(self) -> Any | None:
        """Active TTS config from config.yaml, or `None` when it is unusable."""
        from .tts import load_tts_config
        try:
            return load_tts_config(self.config_path)
        except (OSError, ValueError):
            # `TTSError` is a `ValueError`; the Creator falls back to the bundled
            # default voices so the UI and stored state stay usable.
            return None

    def _tts_voice_catalog(self) -> dict[str, dict[str, str]]:
        from .tts import VOICE_PRESETS
        config = self._tts_config()
        voices = (config.voices if config is not None else None) or {}
        return dict(voices) if voices else {key: dict(value) for key, value in VOICE_PRESETS.items()}

    def _tts_voice_ids(self) -> list[str]:
        return list(self._tts_voice_catalog())

    def _tts_default_voice_id(self) -> str:
        from .tts import default_voice_id
        return default_voice_id(self._tts_voice_ids())

    def _tts_voice_options(self, catalog: dict[str, dict[str, str]] | None = None) -> list[dict[str, str]]:
        active = catalog if catalog is not None else self._tts_voice_catalog()
        return [
            {"id": voice_id, "label": entry.get("label") or voice_id}
            for voice_id, entry in active.items()
        ]

    def _tts_voice_payload(self) -> dict[str, Any]:
        """Dynamic voice list for the Creator UI, read once from config.yaml."""
        from .tts import default_voice_id
        catalog = self._tts_voice_catalog()
        return {
            "tts_voices": self._tts_voice_options(catalog),
            "default_voice_id": default_voice_id(catalog),
        }

    def _project_lock(self, project_id: str) -> threading.RLock:
        with self._jobs_lock:
            return self.project_mutation_locks.setdefault(project_id, threading.RLock())

    def _project_busy_message(self, project_id: str) -> str:
        with self._jobs_lock:
            job_id = self.active_project_jobs.get(project_id)
            job = self.jobs.get(job_id, {}) if job_id else {}
            kind = job.get("kind")
        messages = {
            "vision_index": "Trwa indeksowanie zdjęć lokalnym modelem wizualnym — poczekaj na zakończenie.",
            "rescan": "Trwa odświeżanie folderu źródłowego — poczekaj na zakończenie.",
            "prepare": "Trwa analiza zdjęć i przygotowywanie pomysłów — poczekaj na zakończenie.",
            "describe": "Trwa analiza wizualna zdjęć — poczekaj na zakończenie.",
            "concepts": "Trwa przygotowywanie pomysłów — poczekaj na zakończenie.",
            "storyboard": "Trwa układanie scenariusza — poczekaj na zakończenie.",
            "render": "Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.",
            "merge": "Trwa łączenie filmów — poczekaj na zakończenie.",
        }
        return messages.get(kind, "Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.")

    def _assert_project_idle(self, project_id: str) -> None:
        with self._jobs_lock:
            if project_id in self.active_project_jobs:
                raise ProjectBusyError(self._project_busy_message(project_id))

    def _project_output(self, project_id: str, preferred_profile: str | None = None) -> str | None:
        folder = self._project_dir(project_id)
        last = self.last_rendered_outputs.get(project_id)
        if not last:
            marker = folder / ".creator_last_output"
            if marker.is_file() and not marker.is_symlink():
                try:
                    last = marker.read_text(encoding="utf-8").strip()
                except (OSError, UnicodeError):
                    last = None
        preferred = preferred_profile if isinstance(preferred_profile, str) and preferred_profile in RENDER_PROFILES else None
        title = self._output_title(folder)
        candidates = [last]
        if preferred:
            candidates += _render_output_candidates(project_id, preferred, title)
        for profile in ("final", "draft"):
            candidates += _render_output_candidates(project_id, profile, title)
        for filename in candidates:
            if filename and Path(filename).name == filename and filename.casefold().endswith(".mp4"):
                path = folder / filename
                if path.is_file() and not path.is_symlink():
                    return filename
        return None

    def _project_dir(self, project_id: str, *, require: bool = True) -> Path:
        slug = safe_project_id(project_id)
        candidate = self.project_root / slug
        if candidate.is_symlink():
            raise ValueError("Nie można otworzyć projektu będącego linkiem symbolicznym.")
        resolved = candidate.resolve(strict=require)
        root = self.project_root.resolve(strict=True)
        if resolved.parent != root or not resolved.is_dir():
            raise ValueError("Nieprawidłowy katalog projektu.")
        return resolved

    def delete_project(self, project_id: str) -> None:
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            data_root_path = self.data_root
            root_path = self.project_root
            if _is_link_or_junction(data_root_path) or _is_link_or_junction(root_path):
                raise ValueError("Odmówiono usunięcia: katalog danych lub projektów jest symlinkiem albo junction.")
            data_root = data_root_path.resolve(strict=True)
            root = root_path.resolve(strict=True)
            if root == root.parent or root.parent != data_root or root.name != "story_projects" or not root.is_dir():
                raise ValueError("Nieprawidłowy katalog projektów.")
            candidate = root / slug
            if _is_link_or_junction(candidate):
                raise ValueError("Odmówiono usunięcia projektu będącego symlinkiem lub junction.")
            if not candidate.exists() or not candidate.is_dir():
                raise ValueError("Nie znaleziono katalogu projektu do usunięcia.")
            resolved = candidate.resolve(strict=True)
            if resolved in {root, root.parent} or resolved.parent != root or not resolved.is_dir():
                raise ValueError("Nieprawidłowy katalog projektu — poza katalogiem projektów.")
            shutil.rmtree(resolved, onerror=_rmtree_readonly_retry)
            self.last_rendered_outputs.pop(slug, None)

    def open_source_folder(self, project_id: str) -> Path:
        folder = self._project_dir(project_id)
        manifest = self._manifest(folder)
        source_root = manifest.get("source_root")
        display_path = source_root if isinstance(source_root, str) else ""
        unavailable = (
            "Nie można otworzyć katalogu źródłowego — folder nie istnieje lub dysk "
            f"(np. dysk sieciowy / Dysk Google) jest obecnie niedostępny: {display_path or '(brak ścieżki)'}"
        )
        if not display_path.strip():
            raise ValueError(unavailable)
        try:
            path = Path(display_path).expanduser()
            if _path_has_link_component(path):
                raise ValueError(unavailable)
            if not os.path.exists(path) or not os.path.isdir(path):
                raise ValueError(unavailable)
            resolved = path.resolve(strict=True)
            if not resolved.is_dir():
                raise ValueError(unavailable)
            self.source_folder_opener(resolved)
            return resolved
        except ValueError as exc:
            if str(exc) == unavailable:
                raise
            raise ValueError(unavailable) from exc
        except (OSError, RuntimeError) as exc:
            raise ValueError(unavailable) from exc

    @staticmethod
    def _read_json(path: Path, description: str) -> dict[str, Any]:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Nie znaleziono {description}.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Nieprawidłowy plik {description}.")
        return data

    def _state(self, folder: Path) -> dict[str, Any]:
        path = folder / "creator_state.json"
        voice_ids = self._tts_voice_ids()
        default_state = {
            "landscape_fit": self._default_landscape_fit(),
            "story_style": DEFAULT_STORY_STYLE,
            "use_gps_locations": True,
            "ai_undo_count": 0,
            "ai_manual_edit_since_ai": False,
        }
        if path.is_symlink():
            return _clean_state({}, base=default_state, voice_ids=voice_ids)
        if not path.is_file():
            state = _clean_state({}, base=default_state, voice_ids=voice_ids)
            if _manifest_has_video(folder):
                state["ai_include_videos"] = True
            else:
                state.pop("ai_include_videos", None)
            if (folder / "manifest.json").is_file() and not (folder / "manifest.json").is_symlink():
                _write_json_keep_mtime(
                    path, {"schema_version": CREATOR_STATE_SCHEMA, "state": state},
                    (folder / "manifest.json").stat().st_mtime_ns,
                )
            return state
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema_version") == CREATOR_STATE_SCHEMA and isinstance(data.get("state"), dict):
                raw_state = dict(data["state"])
                if "project_name" not in raw_state:
                    # Old creators used `title` for the project name and
                    # `subtitle` for the intro title. Move those values once.
                    raw_state["project_name"] = raw_state.get("title", "")
                    raw_state["title"] = raw_state.get("subtitle", "")
                    raw_state["subtitle"] = ""
                if "ai_include_videos" not in raw_state and _manifest_has_video(folder):
                    raw_state["ai_include_videos"] = True
                    _write_json_keep_mtime(path, {"schema_version": CREATOR_STATE_SCHEMA, "state": _clean_state(raw_state, voice_ids=voice_ids)})
                state = _clean_state(raw_state, base=default_state, voice_ids=voice_ids)
                if "ai_include_videos" not in raw_state:
                    state.pop("ai_include_videos", None)
                return state
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            pass
        state = _clean_state({}, base=default_state, voice_ids=voice_ids)
        if _manifest_has_video(folder):
            state["ai_include_videos"] = True
        else:
            state.pop("ai_include_videos", None)
        return state

    def _save_state(self, folder: Path, changes: dict[str, Any]) -> dict[str, Any]:
        base_state = self._state(folder)
        state = _clean_state(changes, base=base_state, voice_ids=self._tts_voice_ids())
        if ("ai_include_videos" not in changes and "ai_include_videos" not in base_state
                and not _manifest_has_video(folder)):
            state.pop("ai_include_videos", None)
        _atomic_write_json(folder / "creator_state.json", {"schema_version": CREATOR_STATE_SCHEMA, "state": state})
        notes = state.get("notes", "")
        self._write_text_atomic(folder / "user_notes.txt", notes)
        self._write_project_render_files(folder, state)
        return state

    @staticmethod
    def _write_text_atomic(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            os.replace(temp_name, path)
        finally:
            try:
                os.unlink(temp_name)
            except OSError:
                pass

    def _write_project_render_files(self, folder: Path, state: dict[str, Any]) -> None:
        try:
            import yaml
        except ImportError:
            yaml = None
        if yaml is not None:
            dumper: Callable[[Any], str] = lambda value: yaml.safe_dump(value, allow_unicode=True, sort_keys=False)
            base_render: dict[str, Any] = {}
            try:
                if self.config_path.is_file():
                    config_doc = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
                    render_section = config_doc.get("render") if isinstance(config_doc, dict) else None
                    if isinstance(render_section, dict):
                        base_render = dict(render_section)
            except (OSError, UnicodeError, yaml.YAMLError):
                base_render = {}
        else:
            dumper = lambda value: json.dumps(value, ensure_ascii=False, indent=2)
            base_render = {}
        if state.get("include_credits", True):
            sections = []
            for heading, line in (
                ("Wystąpili", state.get("credit_people", "")),
                ("Lokalizacja", state.get("credit_places", "")),
                ("Muzyka", state.get("credit_other", "")),
            ):
                if line:
                    sections.append({"heading": heading, "lines": [line]})
            credits = {"subtitle": state.get("subtitle") or None, "year": state.get("year") or None, "sections": sections}
            self._write_text_atomic(folder / "credits.yaml", dumper(credits))
        transitions = {
            "classic": ["fade"],
            "mixed": ["fade", "smoothleft", "fade", "smoothright"],
            "dynamic": ["fade", "wipeleft", "fade", "zoomin"],
        }[state.get("transitions", "mixed")]
        motion = state.get("motion", "standard")
        configured_fit = base_render.get("landscape_fit", "fill")
        if configured_fit not in {"blur", "fill"}:
            configured_fit = "fill"
        effective_fit = state.get("landscape_fit", configured_fit)
        if effective_fit not in {"blur", "fill"}:
            effective_fit = configured_fit
        motion_defaults = (
            {
                "soft": (0.06, 0.55),
                "standard": (0.15, 0.95),
                "off": (0.0, 0.0),
            }
            if effective_fit == "fill"
            else {
                "soft": (0.06, 0.30),
                "standard": (0.15, 0.60),
                "off": (0.0, 0.0),
            }
        )[motion]
        render_values = {
            **base_render,
            "include_intro": bool(state.get("include_intro", True)),
            "include_credits": bool(state.get("include_credits", True)),
            "include_outro": bool(state.get("include_outro", True)),
            "portrait_background": state.get("portrait_background", "blur"),
            "landscape_fit": state.get("landscape_fit", configured_fit),
            "caption_style": state.get("caption_style", "cinema"),
            "video_encoder": state.get("video_encoder", "auto"),
            "subtitle": state.get("subtitle") or "",
            "year": state.get("year") or "",
            "transitions": transitions,
            # The Creator preset selects its base amplitudes; fill-only scales
            # from config.yaml are retained above and applied by the renderer.
            "ken_burns_zoom": motion_defaults[0],
            "ken_burns_pan": motion_defaults[1],
            "music_volume": normalize_music_volume(state.get("music_volume", 0.4)),
            "narration_mode": state.get("narration_mode", "subtitles"),
            "voice_id": state.get("voice_id") or self._tts_default_voice_id(),
            "voice_speed": state.get("voice_speed", "normal"),
        }
        self._write_text_atomic(folder / "creator_render_config.yaml", dumper({"render": render_values}))

    def _manifest(self, folder: Path) -> dict[str, Any]:
        doc = self._read_json(folder / "manifest.json", "manifestu projektu")
        if not isinstance(doc.get("photos"), list):
            raise ValueError("Manifest nie zawiera listy zdjęć.")
        return doc

    def _stage(self, folder: Path, manifest: dict[str, Any]) -> str:
        if any(self._profile_output_file(folder, profile) for profile in RENDER_PROFILES) or any(folder.glob("output_*.mp4")):
            return "film"
        storyboard = folder / "storyboard.json"
        if storyboard.is_file():
            return "storyboard"
        if (folder / "story_concepts.json").is_file():
            return "concepts"
        notes_path = folder / "vision_notes.json"
        if notes_path.is_file():
            try:
                notes = self._read_json(notes_path, "opisów zdjęć").get("photos", [])
                moments = self._read_json(folder / "moments.json", "epizodów")
                selected = moments.get("vision_photo_ids") or [p["photo_id"] for p in manifest["photos"]]
                if len(notes) >= len(selected):
                    return "described"
            except (OSError, ValueError):
                pass
        return "scanned"

    def _video_default_clip_s(self) -> float:
        try:
            from .render import load_render_config
            config, _profiles, _directory = load_render_config(self.config_path)
            return config.video_default_clip_s
        except Exception:
            return 5.0

    def _crop_vertical_bias(self) -> float:
        try:
            from .render import load_render_config
            config, _profiles, _directory = load_render_config(self.config_path)
            return config.crop_vertical_bias
        except Exception:
            return 0.38

    def _summary(
        self, project_id: str, folder: Path, *, include_tts_voices: bool = True,
    ) -> dict[str, Any]:
        manifest = self._manifest(folder)
        photos = manifest["photos"]
        moments = self._read_json(folder / "moments.json", "epizodów") if (folder / "moments.json").is_file() else {"episodes": []}
        state = self._state(folder)
        stage = self._stage(folder, manifest)
        photo_only = [photo for photo in photos if photo.get("media_type", "photo") != "video"]
        photo_only_ids = {photo.get("photo_id") for photo in photo_only}
        selected = moments.get("vision_photo_ids") or []
        selected_ids = [
            photo_id for photo_id in selected
            if isinstance(photo_id, str) and photo_id in photo_only_ids
        ] if isinstance(selected, list) else []
        selected_count = len(selected_ids) if selected_ids else min(len(photo_only), 150)
        vision_completed = 0
        notes_path = folder / "vision_notes.json"
        if notes_path.is_file() and not notes_path.is_symlink():
            try:
                notes_doc = self._read_json(notes_path, "opisów zdjęć")
                noted_ids = {item.get("photo_id") for item in notes_doc.get("photos", []) if isinstance(item, dict)}
                vision_completed = len(noted_ids.intersection(selected_ids)) if selected_ids else min(len(noted_ids), selected_count)
            except (OSError, ValueError, json.JSONDecodeError):
                vision_completed = 0
        cover_id = next((p.get("photo_id") for p in photo_only if p.get("photo_id")), None) or next((p.get("photo_id") for p in photos if p.get("photo_id")), None)
        with self._jobs_lock:
            active_job_id = self.active_project_jobs.get(project_id)
            busy = active_job_id is not None
            busy_message = self._project_busy_message(project_id) if busy else ""
        storyboard = None
        concepts = None
        if (folder / "storyboard.json").is_file():
            try:
                storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
            except ValueError:
                storyboard = None
        if (folder / "story_concepts.json").is_file():
            try:
                concepts = self._read_json(folder / "story_concepts.json", "pomysłów na opowieść")
            except ValueError:
                concepts = None
        crop_bias = self._crop_vertical_bias()
        render_timing = self._render_config_for(folder, state)
        photos_by_id = {item.get("photo_id"): item for item in photos if isinstance(item, dict)}
        if isinstance(storyboard, dict) and isinstance(storyboard.get("scenes"), list):
            for scene in storyboard["scenes"]:
                if not isinstance(scene, dict):
                    continue
                media = photos_by_id.get(scene.get("photo_id"), {})
                dimensions = media.get("dimensions") if isinstance(media.get("dimensions"), dict) else {}
                width = media.get("width") or dimensions.get("width") or dimensions.get("width_px")
                height = media.get("height") or dimensions.get("height") or dimensions.get("height_px")
                scene["width"] = width if isinstance(width, int) and not isinstance(width, bool) else None
                scene["height"] = height if isinstance(height, int) and not isinstance(height, bool) else None
                crop = crop_eligibility_and_bands(scene["width"], scene["height"], crop_bias) if scene["width"] and scene["height"] else {
                    "crop_eligible": False, "top_crop_percent": 0.0, "bottom_crop_percent": 0.0,
                    "crop_vertical_bias": crop_bias,
                }
                scene.update(crop)
                scene["min_reading_s"] = self._scene_min_reading_s(scene, render_timing)
                if scene.get("scene_type", "photo") != "photo" or scene.get("preserve_full_frame") is not True:
                    scene.pop("preserve_full_frame", None)
        voices_payload = self._tts_voice_payload() if include_tts_voices else {}
        return {
            **voices_payload,
            "project_id": project_id,
            "title": state.get("project_name") or project_id,
            "photo_count": len(photos),
            "total_photo_count": len(photos),
            "video_count": sum(1 for photo in photos if photo.get("media_type") == "video"),
            "video_default_clip_s": self._video_default_clip_s(),
            "crop_vertical_bias": crop_bias,
            "episode_count": len(moments.get("episodes", [])),
            "selected_count": selected_count,
            # Non-blocking scan notes (e.g. identical copies skipped on the last scan), shown next to the summary.
            "scan_warnings": [text for text in manifest.get("warnings", []) if isinstance(text, str) and text],
            "skipped_duplicate_count": _skipped_duplicate_count(manifest),
            **self._pin_snapshot(folder, manifest, state),
            "vision_completed_count": vision_completed,
            "vision_pending_count": max(0, selected_count - vision_completed),
            "stage": stage,
            "busy": busy,
            "busy_message": busy_message,
            "active_job_id": active_job_id,
            "last_rendered_output": self._project_output(project_id),
            "render_tests": self._render_tests(folder, storyboard, render_timing),
            **self._remux_summary(folder, state),
            "state": state,
            "storyboard": storyboard,
            "concepts": concepts,
            "cover_url": f"/api/projects/{project_id}/preview/{cover_id}" if cover_id else None,
        }

    def list_projects(self) -> list[dict[str, Any]]:
        result = []
        if not self.project_root.exists():
            return []
        for folder in self.project_root.iterdir():
            try:
                if _is_link_or_junction(folder) or not folder.is_dir():
                    continue
                slug = safe_project_id(folder.name)
                resolved_folder = folder.resolve(strict=True)
                summary = self._summary(slug, resolved_folder, include_tts_voices=False)
                manifest = self._manifest(resolved_folder)
                state = summary.get("state") or {}
                storyboard = summary.get("storyboard") or {}
                scenes = storyboard.get("scenes", []) if isinstance(storyboard, dict) else []
                summary["used_photo_count"] = len({
                    scene["photo_id"] for scene in scenes
                    if isinstance(scene, dict)
                    and scene.get("scene_type", "photo") in {"photo", "video"}
                    and isinstance(scene.get("photo_id"), str)
                    and bool(scene["photo_id"].strip())
                }) if isinstance(scenes, list) else 0
                summary["total_photo_count"] = len(manifest["photos"])
                source_root = manifest.get("source_root")
                summary["source_root"] = source_root if isinstance(source_root, str) else ""

                manifest_summary = manifest.get("summary")
                date_candidates = [state.get("created_at")]
                for container in (manifest, manifest_summary if isinstance(manifest_summary, dict) else {}):
                    date_candidates.extend((container.get("created_at"), container.get("scanned_at")))
                created = next((parsed for value in date_candidates if (parsed := _parse_project_datetime(value)) is not None), None)
                if created is None:
                    folder_stat = resolved_folder.stat()
                    fallback_timestamp = (
                        getattr(folder_stat, "st_birthtime", None)
                        or folder_stat.st_ctime
                        or folder_stat.st_mtime
                    )
                    created = datetime.fromtimestamp(fallback_timestamp, tz=timezone.utc)
                local_created = created.astimezone()
                summary["created_at"] = created.isoformat()
                summary["created_at_label"] = local_created.strftime("%d.%m.%Y · %H:%M")
                try:
                    raw_state_file = json.loads((resolved_folder / "creator_state.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    raw_state_file = None
                updated = _project_activity_at(resolved_folder, raw_state_file)
                local_updated = updated.astimezone()
                summary["updated_at"] = updated.isoformat(timespec="seconds")
                summary["updated_at_label"] = local_updated.strftime("%d.%m.%Y · %H:%M")
                summary["group_key"] = local_updated.strftime("%Y-%m")
                summary["_updated_sort"] = updated.timestamp()
                summary.pop("state", None)
                summary.pop("storyboard", None)
                summary.pop("concepts", None)
                result.append(summary)
            except (OSError, ValueError, json.JSONDecodeError, OverflowError):
                continue
        result.sort(key=lambda item: (item["_updated_sort"], item["project_id"]), reverse=True)
        for item in result:
            item.pop("_updated_sort", None)
        return result

    def project(self, project_id: str) -> dict[str, Any]:
        folder = self._project_dir(project_id)
        return self._summary(project_id, folder)

    def _pin_snapshot(self, folder: Path, manifest: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        """Pin state for the UI. Every id is limited to media that exists in the manifest (photos and clips)."""
        from .ai.pipeline import MAX_PINNED_VISION_PHOTOS

        media_by_id = {
            photo["photo_id"]: photo for photo in manifest.get("photos", [])
            if isinstance(photo, dict) and isinstance(photo.get("photo_id"), str)
        }
        try:
            moments = self._read_json(folder / "moments.json", "epizodów") if (folder / "moments.json").is_file() else {}
        except (OSError, ValueError):
            moments = {}
        if not isinstance(moments, dict):
            moments = {}

        def known_unique(values: Any) -> list[str]:
            if not isinstance(values, list):
                return []
            return list(dict.fromkeys(value for value in values if isinstance(value, str) and value in media_by_id))

        pinned = known_unique(moments.get("pinned_photo_ids"))
        vision = known_unique(moments.get("vision_photo_ids"))
        # Same effective flag that run_describe receives: clips only count when ai_include_videos is on.
        include_videos = state.get("ai_include_videos") is True
        described: set[str] = set()
        notes_path = folder / "vision_notes.json"
        if notes_path.is_file() and not notes_path.is_symlink():
            try:
                notes_doc = self._read_json(notes_path, "opisów zdjęć")
            except (OSError, ValueError, json.JSONDecodeError):
                notes_doc = {}
            items = notes_doc.get("photos", []) if isinstance(notes_doc, dict) else []
            described = {
                item["photo_id"] for item in items
                if isinstance(item, dict) and isinstance(item.get("photo_id"), str)
                and isinstance(item.get("vision_notes"), str) and item["vision_notes"].strip()
            }
        pending = []
        for photo_id in pinned:
            if media_by_id[photo_id].get("media_type", "photo") == "video" and not include_videos:
                continue
            if photo_id not in vision or photo_id not in described:
                pending.append(photo_id)
        return {
            "pinned_photo_ids": pinned,
            "pinned_max": MAX_PINNED_VISION_PHOTOS,
            "vision_photo_ids": vision,
            "pending_pinned_ids": pending,
        }

    def set_project_pin(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Idempotent pin/unpin under the project lock, so it cannot race with a starting AI job."""
        from .ai.client import AiError
        from .ai.pipeline import get_pinned_photo_ids, set_pinned_photo_ids

        photo_id = payload.get("photo_id")
        pinned = payload.get("pinned")
        if not isinstance(photo_id, str) or not photo_id.strip():
            raise ValueError("Wybierz zdjęcie lub klip, który chcesz przypiąć.")
        if not isinstance(pinned, bool):
            raise ValueError("Pole pinned musi mieć wartość true albo false.")
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            folder = self._project_dir(slug)
            manifest = self._manifest(folder)
            photos = [item for item in manifest.get("photos", []) if isinstance(item, dict)]
            if not any(item.get("photo_id") == photo_id for item in photos):
                raise ValueError("Nie znaleziono tego zdjęcia lub klipu w projekcie.")
            try:
                current = get_pinned_photo_ids(folder, photos)
                if pinned:
                    target = current if photo_id in current else [*current, photo_id]
                else:
                    target = [item for item in current if item != photo_id]
                if target != current:
                    set_pinned_photo_ids(folder, photos, target)
            except AiError as exc:
                raise ValueError(str(exc)) from exc
            return self._pin_snapshot(folder, manifest, self._state(folder))

    def start_pinned_describe(self, project_id: str) -> dict[str, Any]:
        """Describe only pinned media that are still missing from the Vision pool (photo_ids= path, pins untouched)."""
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            folder = self._project_dir(slug)
            manifest = self._manifest(folder)
            state = self._state(folder)
            missing = self._pin_snapshot(folder, manifest, state)["pending_pinned_ids"]
            if not missing:
                return {"job_id": None, "message": "Wszystkie przypięte kadry są już w puli analizy AI."}
            include_videos = state.get("ai_include_videos") is True

            def do_pinned_describe(update):
                from .ai.pipeline import run_describe
                output = io.StringIO()
                result = run_describe(
                    slug, project_dir=folder, config_path=self.config_path,
                    execute=True, stream=output, progress_callback=update,
                    include_videos=include_videos, photo_ids=list(missing),
                )
                return {"completed_count": result.get("completed_count", 0), "log": output.getvalue()[-1000:]}

            job_id = self._start_job(
                "Opisuję przypięte kadry…", do_pinned_describe, project_id=slug, job_type="describe",
            )
            return {"job_id": job_id}

    def save_project_state(self, project_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        with self._project_lock(project_id):
            self._assert_project_idle(project_id)
            folder = self._project_dir(project_id)
            previous_title = self._state(folder).get("title")
            state = self._save_state(folder, changes)
            if "use_gps_locations" in changes and state.get("use_gps_locations") is False:
                self._disable_saved_locations(folder)
            if "title" in changes and state.get("title") != previous_title and (folder / "storyboard.json").is_file():
                storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
                storyboard["title"] = state.get("title") or storyboard.get("title") or project_id
                self.save_storyboard(project_id, storyboard)
            return state

    def _project_photos(self, project_id: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        folder = self._project_dir(project_id)
        manifest = self._manifest(folder)
        moments = self._read_json(folder / "moments.json", "epizodów") if (folder / "moments.json").is_file() else {"episodes": []}
        return folder, manifest, moments

    def storyboard_preview(self, project_id: str) -> str:
        folder = self._project_dir(project_id)
        path = folder / "storyboard_preview.html"
        if path.is_symlink() or not path.is_file() or path.resolve(strict=True).parent != folder:
            raise ValueError("Nie ma jeszcze podglądu scenariusza.")
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _is_within_path(path: Path, root: Path) -> bool:
        """Compare resolved filesystem paths portably (including Windows case/separators)."""
        path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
        root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
        try:
            return os.path.commonpath((path_text, root_text)) == root_text
        except (OSError, ValueError):
            return False

    def thumbnail(self, project_id: str, photo_id: str) -> bytes:
        if not PHOTO_ID_RE.fullmatch(photo_id):
            raise ValueError("Nieprawidłowy identyfikator zdjęcia.")
        folder, manifest, _moments = self._project_photos(project_id)
        photo = next((photo for photo in manifest["photos"] if photo.get("photo_id") == photo_id), None)
        stored_preview = str(photo.get("preview_path", "")).replace("\\", "/") if photo else ""
        expected_preview = f"previews/{photo_id}.jpg"
        if photo is None or stored_preview != expected_preview:
            raise ValueError("Nie znaleziono miniatury.")

        # Build from the validated POSIX-relative manifest path, while accepting
        # legacy Windows separators. Never let manifest text escape this project.
        preview_root = folder / "previews"
        path = folder.joinpath(*Path(expected_preview).parts)
        if preview_root.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Nie znaleziono miniatury.")
        resolved_root = preview_root.resolve(strict=True)
        resolved_path = path.resolve(strict=True)
        if not self._is_within_path(resolved_path, resolved_root):
            raise ValueError("Nie znaleziono miniatury.")
        return resolved_path.read_bytes()

    def original_media_path(self, project_id: str, photo_id: str) -> Path:
        if not isinstance(photo_id, str) or not PHOTO_ID_RE.fullmatch(photo_id):
            raise ValueError("Nieprawidłowy identyfikator oryginalnego pliku.")
        _folder, manifest, _moments = self._project_photos(project_id)
        media = next((item for item in manifest["photos"] if item.get("photo_id") == photo_id), None)
        if not media or media.get("media_type", "photo") not in {"photo", "video"} or not isinstance(media.get("relative_path"), str):
            raise FileNotFoundError("Nie znaleziono oryginalnego pliku.")
        source_value = manifest.get("source_root")
        if not isinstance(source_value, str) or not source_value:
            raise FileNotFoundError("Nie znaleziono folderu źródłowego.")
        source_candidate = Path(source_value).expanduser()
        if _path_has_link_component(source_candidate):
            raise ValueError("Folder źródłowy zawiera symlink/junction.")
        source_root = source_candidate.resolve(strict=True)
        if not source_root.is_dir():
            raise FileNotFoundError("Folder źródłowy jest niedostępny.")
        relative_text = media["relative_path"]
        relative = PurePosixPath(relative_text.replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(relative_text).is_absolute() or PureWindowsPath(relative_text).drive or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError("Nieprawidłowa ścieżka oryginalnego pliku.")
        target = source_root.joinpath(*relative.parts)
        for component in (target, *target.parents):
            if component == source_root.parent:
                break
            if _is_link_or_junction(component):
                raise ValueError("Odmówiono odczytu pliku źródłowego będącego symlinkiem/junction.")
        if not target.is_file():
            raise FileNotFoundError("Oryginalny plik źródłowy jest niedostępny.")
        resolved = target.resolve(strict=True)
        if not self._is_within_path(resolved, source_root):
            raise ValueError("Nieprawidłowa ścieżka oryginalnego pliku.")
        return resolved

    def original_photo_path(self, project_id: str, photo_id: str) -> Path:
        path = self.original_media_path(project_id, photo_id)
        _folder, manifest, _moments = self._project_photos(project_id)
        media = next((item for item in manifest["photos"] if item.get("photo_id") == photo_id), None)
        if media and media.get("media_type", "photo") == "video":
            raise ValueError("Wskazany oryginalny plik jest wideo.")
        return path

    def open_original_media(self, project_id: str, photo_id: str) -> None:
        target = self.original_media_path(project_id, photo_id)
        try:
            if sys.platform == "win32":
                os.startfile(str(target))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            if sys.platform == "win32":
                message = f"Nie udało się otworzyć pliku w domyślnej aplikacji systemu — sprawdź skojarzenie plików {target.suffix or 'dla tego pliku'} w Windows."
            else:
                message = "Nie udało się otworzyć pliku w domyślnej aplikacji systemu. Sprawdź, czy plik jest dostępny i czy zainstalowano aplikację obsługującą jego format."
            raise OSError(message) from exc

    def open_original_photo(self, project_id: str, photo_id: str) -> None:
        """Backward-compatible photo-only entry point."""
        self.original_photo_path(project_id, photo_id)
        self.open_original_media(project_id, photo_id)

    def _resolve_used_photo_ids(
        self,
        folder: Path,
        by_id: dict[str, dict[str, Any]],
        supplied: list[str] | None,
    ) -> set[str]:
        if supplied is None:
            try:
                storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
                scenes = storyboard.get("scenes", []) if isinstance(storyboard, dict) else []
                supplied = [scene.get("photo_id") for scene in scenes if isinstance(scene, dict) and scene.get("scene_type", "photo") != "title_card"]
            except (OSError, ValueError, json.JSONDecodeError):
                supplied = []
        return {
            photo_id for photo_id in supplied
            if isinstance(photo_id, str) and PHOTO_ID_RE.fullmatch(photo_id) and photo_id in by_id
            and by_id[photo_id].get("media_type", "photo") != "video"
        }

    @staticmethod
    def _alternative_base_offset(media: dict[str, Any], supplied: float | None) -> float | None:
        """Photos keep their EXIF time; video bases default to the full clip length."""
        if media.get("media_type") != "video":
            return None
        if supplied is not None:
            return supplied
        duration = media.get("duration_s")
        if (
            isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(float(duration)) or duration < 0
        ):
            return 0.0
        return float(duration)

    def alternatives(
        self,
        project_id: str,
        photo_id: str,
        query: str | None = None,
        *,
        exclude_ids: list[str] | None = None,
        base_offset_s: float | None = None,
    ) -> dict[str, Any]:
        """Return same-moment cards plus chronological or query-ranked alternatives."""
        if query is not None and (not isinstance(query, str) or len(query) > 200):
            raise ValueError("Hasło wyszukiwania może mieć maksymalnie 200 znaków.")
        query = query.strip() if isinstance(query, str) else ""
        if not isinstance(photo_id, str) or not PHOTO_ID_RE.fullmatch(photo_id):
            raise ValueError("Nieprawidłowy identyfikator zdjęcia.")
        folder, manifest, moments = self._project_photos(project_id)
        by_id = {photo["photo_id"]: photo for photo in manifest["photos"]}
        if photo_id not in by_id:
            raise ValueError("Nie znaleziono zdjęcia.")
        embeddings: dict[str, Any] = {}
        query_embedding = None
        vision_config: dict[str, Any] = {}
        index_available = False
        try:
            from .vision_index import load_vision_config
            vision_config = load_vision_config(self.config_path)
            if query:
                from .vision_index import (
                    create_embedder, embedding_map, load_cached_embedding_index,
                    model_status,
                )
                status = model_status(self.config_path, repository_root=self.repo_root)
                if status["ready"]:
                    index = load_cached_embedding_index(
                        project_id, folder / "embeddings.npz", model_id=status["model_id"],
                    )
                    embeddings = embedding_map(index)
                    index_available = bool(embeddings)
                    embedder = create_embedder(self.config_path, repository_root=self.repo_root)
                    query_embedding = embedder.encode_text([query])[0]
            else:
                # Show the index action accurately without opening or decoding
                # embeddings.npz; chronological recommendations need no ONNX data.
                embedding_path = folder / "embeddings.npz"
                index_available = embedding_path.is_file() and not embedding_path.is_symlink()
        except (ImportError, OSError, ValueError, RuntimeError):
            embeddings = {}
            query_embedding = None
            index_available = False
        offset_s = self._alternative_base_offset(by_id[photo_id], base_offset_s)
        excluded = self._resolve_used_photo_ids(folder, by_id, exclude_ids)
        result = rank_alternatives(
            project_id, photo_id, folder, by_id, moments, query,
            base_offset_s=offset_s,
            embeddings=embeddings, query_embedding=query_embedding, vision_config=vision_config,
            exclude_ids=excluded,
            max_per_burst=(vision_config.get("text_max_per_burst_alternatives", 2) if query else 1),
        )
        if not query:
            result["matching_mode"] = "Kolejność czasowa (czas i GPS)"
        elif query_embedding is not None and embeddings:
            result["matching_mode"] = "ONNX · tekst→obraz"
        else:
            result["matching_mode"] = "Lokalny fallback leksykalny"
        result["index_available"] = index_available
        return result

    def search_photos(
        self,
        project_id: str,
        query: str,
        *,
        exclude_ids: list[str] | None = None,
        media_type: str = "all",
    ) -> dict[str, Any]:
        if media_type not in {"all", "photo", "video"}:
            raise ValueError("media_type musi mieć wartość all, photo albo video.")
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise ValueError("Wpisz hasło wyszukiwania (maksymalnie 200 znaków).")
        query = query.strip()
        folder, manifest, moments = self._project_photos(project_id)
        by_id = {photo["photo_id"]: photo for photo in manifest["photos"]}
        excluded = self._resolve_used_photo_ids(folder, by_id, exclude_ids)
        embeddings: dict[str, Any] = {}
        query_embedding = None
        vision_config: dict[str, Any] = {}
        index_available = False
        try:
            from .vision_index import (
                create_embedder, embedding_map, load_cached_embedding_index,
                load_vision_config, model_status,
            )
            status = model_status(self.config_path, repository_root=self.repo_root)
            if status["ready"]:
                index = load_cached_embedding_index(project_id, folder / "embeddings.npz", model_id=status["model_id"])
                embeddings = embedding_map(index)
                index_available = bool(embeddings)
                if embeddings:
                    embedder = create_embedder(self.config_path, repository_root=self.repo_root)
                    query_embedding = embedder.encode_text([query])[0]
            vision_config = load_vision_config(self.config_path)
        except (ImportError, OSError, ValueError, RuntimeError):
            embeddings = {}
            query_embedding = None
            index_available = False
        from .creator_alternatives import rank_alternatives
        result = rank_alternatives(
            project_id, "gallery-search-base", folder, by_id, moments, query,
            embeddings=embeddings, query_embedding=query_embedding, vision_config=vision_config,
            exclude_ids=excluded, result_limit=24, media_type=media_type,
            max_per_burst=vision_config.get("text_max_per_burst_gallery", 3),
        )
        result["matching_mode"] = (
            "ONNX · tekst→obraz" if query_embedding is not None and embeddings
            else "Lokalny fallback leksykalny"
        )
        result["index_available"] = index_available
        return result

    def tts_preview(self, payload: dict[str, Any]) -> bytes:
        from .tts import prepare_tts_clip, preview_cache_dir
        catalog = self._tts_voice_catalog()
        voice_id = payload.get("voice_id") or self._tts_default_voice_id()
        speed = payload.get("voice_speed", payload.get("speed", "normal"))
        if not isinstance(voice_id, str) or voice_id not in catalog or speed not in {"slow", "normal", "fast"}:
            raise ValueError("Wybierz prawidłowy głos i tempo lektora.")
        clip = prepare_tts_clip(
            "Cześć, tak brzmi mój głos, gdy opowiadam historię z Twojej wyprawy.",
            cache_dir=preview_cache_dir(self.repo_root),
            voice_id=voice_id,
            speed=speed,
            config_path=self.config_path,
            backend=getattr(self, "tts_backend", None),
        )
        return clip.path.read_bytes()

    def vision_status(self) -> dict[str, Any]:
        from .vision_index import model_status
        return model_status(self.config_path, repository_root=self.repo_root)

    def start_vision_download(self) -> str:
        from .vision_index import download_vision_model
        return self._start_job(
            "Pobieranie lokalnego modelu wizualnego",
            lambda update: {"model_dir": str(download_vision_model(
                self.config_path, repository_root=self.repo_root,
                progress_callback=lambda done, total, message: update(done, total, message),
            ))},
        )

    def start_vision_index(self, project_id: str) -> str:
        from .vision_index import build_project_index
        folder, _manifest, _moments = self._project_photos(project_id)
        return self._start_job(
            "Indeksowanie zdjęć lokalnym modelem ONNX",
            lambda update: build_project_index(
                folder, config_path=self.config_path, repository_root=self.repo_root,
                progress_callback=lambda done, total, message: update(done, total, message),
            ),
            project_id=project_id,
            job_type="vision_index",
        )


    def _photo_card(self, project_id: str, photo: dict[str, Any]) -> dict[str, Any]:
        return {
            "photo_id": photo["photo_id"],
            "relative_path": photo.get("relative_path", ""),
            "taken_at": photo.get("taken_at"),
            "media_type": photo.get("media_type", "photo"),
            "duration_s": photo.get("duration_s"),
            "width": photo.get("width") or (photo.get("dimensions") or {}).get("width"),
            "height": photo.get("height") or (photo.get("dimensions") or {}).get("height"),
            "has_audio": bool(photo.get("has_audio", False)),
            "thumb_url": f"/api/projects/{project_id}/preview/{photo['photo_id']}",
            "media_url": f"/api/projects/{project_id}/original/{photo['photo_id']}",
        }

    def start_rescan(self, project_id: str) -> str:
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            folder = self._project_dir(slug)

            def rescan(update: Callable[[int, int, str], None]) -> dict[str, Any]:
                from .project_scan import _normalized_relative_path, scan_project

                manifest = self._manifest(folder)
                source_value = manifest.get("source_root")
                unavailable = (
                    "Nie można odświeżyć folderu źródłowego — folder nie istnieje lub dysk "
                    f"(np. dysk sieciowy / Dysk Google) jest niedostępny: {source_value or '(brak ścieżki)'}"
                )
                if not isinstance(source_value, str) or not source_value.strip():
                    raise ValueError(unavailable)
                try:
                    source = Path(source_value).expanduser()
                    if _path_has_link_component(source) or not source.exists() or not source.is_dir():
                        raise ValueError(unavailable)
                    source = source.resolve(strict=True)
                    if not source.is_dir():
                        raise ValueError(unavailable)
                except (OSError, RuntimeError, ValueError) as exc:
                    if isinstance(exc, ValueError) and str(exc) == unavailable:
                        raise
                    raise ValueError(unavailable) from exc

                storyboard_path = folder / "storyboard.json"
                referenced_ids: set[str] = set()
                if storyboard_path.exists() or storyboard_path.is_symlink():
                    storyboard = self._read_json(storyboard_path, "scenariusza")
                    scenes = storyboard.get("scenes", [])
                    if not isinstance(scenes, list):
                        raise ValueError("Nie można odświeżyć folderu: scenariusz ma nieprawidłowy format.")
                    referenced_ids = {
                        scene["photo_id"] for scene in scenes
                        if isinstance(scene, dict) and isinstance(scene.get("photo_id"), str)
                    }

                old_records = [item for item in manifest["photos"] if isinstance(item, dict)]
                old_ids = {
                    item["photo_id"] for item in old_records
                    if isinstance(item.get("photo_id"), str) and PHOTO_ID_RE.fullmatch(item["photo_id"])
                }
                old_paths = {
                    normalized for item in old_records
                    if (normalized := _normalized_relative_path(item.get("relative_path"))) is not None
                }
                old_moments = {}
                moments_path = folder / "moments.json"
                if moments_path.is_file() and not moments_path.is_symlink():
                    try:
                        old_moments = self._read_json(moments_path, "chwil")
                    except (OSError, ValueError, json.JSONDecodeError):
                        old_moments = {}
                gap = old_moments.get("moment_gap_minutes", 60)
                if isinstance(gap, bool) or not isinstance(gap, int) or not 5 <= gap <= 360:
                    gap = 60
                burst_gap = old_moments.get("burst_gap_seconds", 90)
                if isinstance(burst_gap, bool) or not isinstance(burst_gap, int) or not 1 <= burst_gap <= 600:
                    burst_gap = 90
                selected_ids = old_moments.get("vision_photo_ids", [])
                if not isinstance(selected_ids, list):
                    selected_ids = []
                pinned_ids = old_moments.get("pinned_photo_ids", [])
                if not isinstance(pinned_ids, list):
                    pinned_ids = []

                updated = scan_project(
                    source, slug, project_dir=folder,
                    moment_gap_minutes=gap,
                    burst_gap_seconds=burst_gap,
                    vision_photo_ids=selected_ids,
                    pinned_photo_ids=pinned_ids,
                    progress_callback=update,
                    existing_manifest=manifest,
                    preserve_missing_ids=referenced_ids & old_ids,
                    allow_empty=True,
                    strict_video_tools=True,
                )
                current_paths = set()
                for item in updated["photos"]:
                    relative = item.get("relative_path")
                    if not isinstance(relative, str):
                        continue
                    try:
                        candidate = source / relative
                        if not _path_has_link_component(candidate) and candidate.is_file():
                            current_paths.add(_normalized_relative_path(relative))
                    except OSError:
                        continue
                new_records = [
                    item for item in updated["photos"]
                    if _normalized_relative_path(item.get("relative_path")) not in old_paths
                    and item.get("photo_id") not in old_ids
                ]
                missing_referenced = sum(
                    1 for item in updated["photos"]
                    if item.get("photo_id") in (referenced_ids & old_ids)
                    and _normalized_relative_path(item.get("relative_path")) not in current_paths
                )
                removed_count = sum(
                    1 for item in old_records
                    if item.get("photo_id") not in {record.get("photo_id") for record in updated["photos"]}
                )
                added_videos = sum(item.get("media_type") == "video" for item in new_records)
                added_photos = len(new_records) - added_videos
                def counted(value: int, forms: tuple[str, str, str]) -> str:
                    last_two, last = value % 100, value % 10
                    form = forms[0] if value == 1 else forms[1] if 2 <= last <= 4 and not 12 <= last_two <= 14 else forms[2]
                    return f"{value} {form}"

                if added_videos or added_photos:
                    additions = []
                    if added_videos:
                        additions.append(counted(added_videos, ("klip wideo", "klipy wideo", "klipów wideo")))
                    if added_photos:
                        additions.append(counted(added_photos, ("zdjęcie", "zdjęcia", "zdjęć")))
                    summary = "Odświeżono folder: dodano " + " i ".join(additions) + "."
                else:
                    summary = "Folder jest aktualny — nie znaleziono nowych plików."
                if missing_referenced:
                    summary += f" Uwaga: {missing_referenced} plików użytych w scenariuszu nie ma już na dysku; zachowano je w projekcie."
                locations_summary = self._run_locations_refresh(folder, update)
                return {
                    "locations": locations_summary,
                    "added_videos": added_videos,
                    "added_photos": added_photos,
                    "removed_count": removed_count,
                    "missing_referenced_count": missing_referenced,
                    "total_count": len(updated["photos"]),
                    "summary": summary,
                }

            return self._start_job("Odświeżanie folderu źródłowego…", rescan, project_id=slug, job_type="rescan")

    def photo_groups(self, project_id: str) -> dict[str, Any]:
        _folder, manifest, moments = self._project_photos(project_id)
        by_id = {photo["photo_id"]: photo for photo in manifest["photos"]}
        episodes = []
        assigned = set()
        for index, episode in enumerate(moments.get("episodes", []), start=1):
            if not isinstance(episode, dict):
                continue
            ids = episode.get("photo_ids", [])
            assigned.update(ids)
            episodes.append({"title": f"Chwila {index} · {episode.get('taken_at_start') or 'bez daty'}", "photos": [self._photo_card(project_id, by_id[pid]) for pid in ids if pid in by_id]})
        leftovers = [photo for photo in manifest["photos"] if photo.get("photo_id") not in assigned]
        if leftovers:
            episodes.append({"title": "Pozostałe zdjęcia", "photos": [self._photo_card(project_id, photo) for photo in leftovers]})
        return {"photos": [self._photo_card(project_id, photo) for photo in manifest["photos"]], "episodes": episodes}

    def save_storyboard(
        self,
        project_id: str,
        storyboard: dict[str, Any],
        *,
        allow_duplicates: bool = False,
        preserve_plan_checks: bool = False,
    ) -> dict[str, Any]:
        folder, manifest, _moments = self._project_photos(project_id)
        photos = manifest["photos"]
        by_id = {photo["photo_id"]: photo for photo in photos}
        scenes = storyboard.get("scenes")
        if not isinstance(scenes, list) or not 1 <= len(scenes) <= 1000:
            raise ValueError("Scenariusz musi zawierać od 1 do 1000 scen.")
        old = None
        try:
            old = self._read_json(folder / "storyboard.json", "scenariusza")
        except ValueError:
            pass
        old_scenes = old.get("scenes", []) if isinstance(old, dict) else []
        old_photo_ids = [
            scene.get("photo_id") for scene in old_scenes
            if isinstance(scene, dict) and scene.get("scene_type", "photo") == "photo"
            and isinstance(scene.get("photo_id"), str)
        ] if isinstance(old_scenes, list) else []
        preexisting_duplicates = {photo_id for photo_id in old_photo_ids if old_photo_ids.count(photo_id) > 1}
        seen = set()
        seen_scene_ids: set[str] = set()
        cleaned = []
        for index, scene in enumerate(scenes, start=1):
            if not isinstance(scene, dict):
                raise ValueError("Nieprawidłowa scena.")
            scene_type = scene.get("scene_type", "photo")
            if scene_type not in {"photo", "video", "title_card"}:
                raise ValueError("Nieznany typ sceny.")
            photo_id = scene.get("photo_id")
            video_fields: dict[str, Any] = {}
            if scene_type == "title_card":
                if photo_id is not None:
                    raise ValueError("Plansza musi mieć photo_id: null.")
                duration = scene.get("duration_s", 2.5)
                minimum, maximum = 0.5, 120
            elif scene_type == "video":
                media = by_id.get(photo_id)
                if media is None or media.get("media_type", "photo") != "video":
                    raise ValueError("Scena wideo musi wskazywać klip wideo z manifestu.")
                media_duration = media.get("duration_s")
                if isinstance(media_duration, bool) or not isinstance(media_duration, (int, float)) or not math.isfinite(float(media_duration)) or media_duration <= 0:
                    raise ValueError("Manifest zawiera nieprawidłowy czas trwania klipu.")
                start = scene.get("clip_start_s", 0.0)
                end = scene.get("clip_end_s", min(float(media_duration), self._video_default_clip_s()))
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (start, end)):
                    raise ValueError("Początek i koniec wycinka muszą być skończonymi sekundami.")
                start, end = float(start), float(end)
                if start < 0 or end <= start or end > float(media_duration):
                    raise ValueError("Wycinek wideo musi mieścić się w granicach pliku.")
                duration = end - start
                if duration + 1e-9 < min(1.0, float(media_duration)):
                    raise ValueError("Wycinek wideo jest krótszy niż dozwolone minimum.")
                supplied_duration = scene.get("duration_s", duration)
                if isinstance(supplied_duration, bool) or not isinstance(supplied_duration, (int, float)) or not math.isfinite(float(supplied_duration)) or not math.isclose(float(supplied_duration), duration, rel_tol=0.0, abs_tol=1e-6):
                    raise ValueError("duration_s sceny wideo musi dokładnie odpowiadać wybranemu wycinkowi.")
                audio = scene.get("video_audio", "muted")
                if audio not in {"muted", "on"}:
                    raise ValueError("video_audio musi mieć wartość muted albo on.")
                if not media.get("has_audio", False):
                    audio = "muted"
                try:
                    comments = normalize_comments(scene.get("comments"))
                except ValueError as exc:
                    raise ValueError(f"Scena wideo {index}: {exc}") from exc
                video_fields = {"clip_start_s": start, "clip_end_s": end, "video_audio": audio, "comments": comments}
                minimum, maximum = 0, float(media_duration)
            else:
                media = by_id.get(photo_id)
                if media is None or media.get("media_type", "photo") == "video":
                    raise ValueError("Każda scena zdjęciowa musi wskazywać zdjęcie z tego projektu.")
                if photo_id in seen and not allow_duplicates and photo_id not in preexisting_duplicates:
                    raise ValueError("Każda scena musi wskazywać inne zdjęcie z tego projektu, chyba że powtórzenie zostało wybrane jawnie.")
                seen.add(photo_id)
                duration = scene.get("duration_s", 5.0)
                minimum, maximum = 2, 12
            caption = scene.get("caption", "")
            if scene_type == "video":
                caption = ""
            if not isinstance(caption, str):
                raise ValueError("Podpis musi mieć maksymalnie 500 znaków.")
            caption = caption.strip()
            if len(caption) > 500:
                raise ValueError("Podpis musi mieć maksymalnie 500 znaków.")
            if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or not minimum <= float(duration) <= maximum:
                raise ValueError("Czas sceny jest poza dozwolonym zakresem.")
            cleaned_scene = {"scene_order": index, "scene_type": scene_type, "photo_id": photo_id, "caption": caption, "duration_s": float(duration), **video_fields, "uncertain": bool(scene.get("uncertain", False)), "facts_used": scene.get("facts_used", []) if isinstance(scene.get("facts_used", []), list) else []}
            scene_id = scene.get("scene_id")
            if isinstance(scene_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scene_id) and scene_id not in seen_scene_ids:
                cleaned_scene["scene_id"] = scene_id
                seen_scene_ids.add(scene_id)
            elif scene_type != "title_card":
                generated_scene_id = secrets.token_hex(12)
                while generated_scene_id in seen_scene_ids:
                    generated_scene_id = secrets.token_hex(12)
                cleaned_scene["scene_id"] = generated_scene_id
                seen_scene_ids.add(generated_scene_id)
            if scene_type == "photo":
                preserve = scene.get("preserve_full_frame", False)
                if not isinstance(preserve, bool):
                    raise ValueError("preserve_full_frame musi mieć wartość logiczną.")
                if preserve:
                    dimensions = media.get("dimensions") if isinstance(media.get("dimensions"), dict) else {}
                    width = dimensions.get("width") or dimensions.get("width_px")
                    height = dimensions.get("height") or dimensions.get("height_px")
                    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
                        raise ValueError("Nie można włączyć pełnego kadru bez prawidłowych wymiarów zdjęcia.")
                    if not crop_eligibility_and_bands(width, height, self._crop_vertical_bias())["crop_eligible"]:
                        raise ValueError("Pełny kadr jest dostępny tylko dla zdjęć poziomych kwalifikujących się do przycięcia 16:9.")
                    cleaned_scene["preserve_full_frame"] = True
            beat_index = scene.get("beat_index")
            if isinstance(beat_index, int) and not isinstance(beat_index, bool) and 1 <= beat_index <= 5:
                cleaned_scene["beat_index"] = beat_index
            raw_warnings = scene.get("warnings", [])
            clean_warnings = []
            if isinstance(raw_warnings, list):
                for warning in raw_warnings[:5]:
                    if not isinstance(warning, dict):
                        continue
                    field, message = warning.get("field"), warning.get("message")
                    if field in {"caption", "facts_used", "photo_id", "duration_s", "scene_order"} and isinstance(message, str) and message.strip():
                        clean_warnings.append({"field": field, "message": message.strip()[:240]})
            if clean_warnings:
                cleaned_scene["warnings"] = clean_warnings
            cleaned.append(cleaned_scene)
        saved_state = self._state(folder)
        title = storyboard.get("title") or saved_state.get("title") or saved_state.get("project_name") or project_id
        if not isinstance(title, str) or len(title) > 140:
            raise ValueError("Tytuł scenariusza jest nieprawidłowy.")
        result = {"schema_version": "storyboard-v1", "title": title.strip(), "scenes": cleaned}
        for key in ("pace", "concept_id", "concept_title", "ordering_mode", "focus_person", "narrator_mode", "narrator_voice", "participants"):
            if key in storyboard:
                result[key] = storyboard[key]
            elif isinstance(old, dict) and key in old:
                result[key] = old[key]
        story_plan = storyboard.get("story_plan", old.get("story_plan") if isinstance(old, dict) else None)
        if isinstance(story_plan, list):
            result["story_plan"] = [
                {"beat_index": item["beat_index"], "title": item["title"],
                 "moment_ids": [value for value in (item.get("moment_ids") if isinstance(item.get("moment_ids"), list) else []) if isinstance(value, str)],
                 "note": item.get("note", "") if isinstance(item.get("note", ""), str) else ""}
                for item in story_plan[:5]
                if isinstance(item, dict) and isinstance(item.get("beat_index"), int)
                and not isinstance(item.get("beat_index"), bool) and isinstance(item.get("title"), str)
            ]
        generation_review = storyboard.get("visual_review")
        is_generation_result = isinstance(generation_review, dict) and (
            generation_review.get("used") is True or generation_review.get("fallback") is True
        )
        for field, cleaner in (("story_threads", _clean_story_threads), ("style_metrics", _clean_style_metrics)):
            if field in storyboard:
                value = cleaner(storyboard.get(field))
            elif isinstance(old, dict) and not is_generation_result:
                value = cleaner(old.get(field))
            else:
                value = None
            if value is not None:
                result[field] = value
        visual_review = _clean_visual_review_diagnostics(storyboard.get("visual_review"))
        if visual_review is not None:
            result["visual_review"] = visual_review
        elif isinstance(old, dict):
            old_visual_review = _clean_visual_review_diagnostics(old.get("visual_review"))
            if old_visual_review is not None:
                result["visual_review"] = old_visual_review
        if preserve_plan_checks and isinstance(storyboard.get("plan_checks"), dict):
            result["plan_checks"] = storyboard["plan_checks"]
        _atomic_write_json(folder / "storyboard.json", result)
        from .ai.pipeline import _write_storyboard_preview
        _write_storyboard_preview(folder, result, photos)
        return result

    def edit_scene(self, project_id: str, operation: dict[str, Any]) -> dict[str, Any]:
        with self._project_lock(project_id):
            self._assert_project_idle(project_id)
            return self._edit_scene_unlocked(project_id, operation)

    def _ai_history(self, folder: Path) -> list[dict[str, Any]]:
        path = folder / AI_HISTORY_FILE
        if path.is_symlink() or not path.is_file():
            return []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return []
        if not isinstance(data, dict) or data.get("schema_version") != AI_HISTORY_SCHEMA or not isinstance(data.get("snapshots"), list):
            return []
        snapshots = [
            item for item in data["snapshots"]
            if isinstance(item, dict) and isinstance(item.get("storyboard"), dict)
        ]
        return snapshots[-AI_HISTORY_LIMIT:]

    @staticmethod
    def _write_ai_history(folder: Path, stack: list[dict[str, Any]]) -> None:
        _atomic_write_json(folder / AI_HISTORY_FILE, {"schema_version": AI_HISTORY_SCHEMA, "snapshots": stack[-AI_HISTORY_LIMIT:]})

    def _sync_ai_undo_state(self, folder: Path, stack: list[dict[str, Any]]) -> None:
        top = stack[-1] if stack else {}
        self._save_state(folder, {
            "ai_undo_count": len(stack),
            "last_ai_feedback_preview": str(top.get("feedback_preview", "") or ""),
            "last_ai_saved_at": str(top.get("saved_at", "") or ""),
            "ai_manual_edit_since_ai": False,
        })

    def _push_ai_snapshot(self, folder: Path, previous_storyboard: dict[str, Any], feedback: str) -> None:
        stack = self._ai_history(folder)
        stack.append({
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "feedback_preview": _feedback_preview(feedback),
            "storyboard": previous_storyboard,
        })
        stack = stack[-AI_HISTORY_LIMIT:]
        self._write_ai_history(folder, stack)
        self._sync_ai_undo_state(folder, stack)

    def undo_ai_storyboard(self, project_id: str) -> dict[str, Any]:
        with self._project_lock(project_id):
            self._assert_project_idle(project_id)
            folder = self._project_dir(project_id)
            stack = self._ai_history(folder)
            if not stack:
                raise ValueError("Nie ma poprzedniej wersji scenariusza po poprawce AI do cofnięcia.")
            saved = self.save_storyboard(project_id, copy.deepcopy(stack[-1]["storyboard"]), preserve_plan_checks=True)
            remaining = stack[:-1]
            self._write_ai_history(folder, remaining)
            self._sync_ai_undo_state(folder, remaining)
            decorated = self._summary(project_id, folder).get("storyboard") or saved
            return {"storyboard": decorated, "ai_undo_count": len(remaining)}

    def _edit_scene_unlocked(self, project_id: str, operation: dict[str, Any]) -> dict[str, Any]:
        folder = self._project_dir(project_id)
        storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
        scenes = storyboard.get("scenes")
        if not isinstance(scenes, list):
            raise ValueError("Nie znaleziono scenariusza do edycji.")
        action = operation.get("action")
        index = operation.get("index")
        if action == "title":
            title = operation.get("title")
            if not isinstance(title, str) or not title.strip() or len(title) > 140:
                raise ValueError("Tytuł filmu musi mieć od 1 do 140 znaków.")
            storyboard["title"] = title.strip()
        elif action in {"add", "add-title-card", "add-video"}:
            position = max(0, min(len(scenes), int(index) + 1 if isinstance(index, int) and not isinstance(index, bool) else len(scenes)))
            if action == "add-title-card":
                scenes.insert(position, {"scene_type": "title_card", "photo_id": None, "caption": "", "duration_s": 2.5, "facts_used": [], "uncertain": False})
            elif action == "add-video":
                photo_id = operation.get("photo_id")
                media = next((item for item in self._manifest(folder)["photos"] if item.get("photo_id") == photo_id), None)
                if not media or media.get("media_type", "photo") != "video":
                    raise ValueError("Nie znaleziono klipu wideo w projekcie.")
                media_duration = media.get("duration_s")
                if isinstance(media_duration, bool) or not isinstance(media_duration, (int, float)) or not math.isfinite(float(media_duration)) or media_duration <= 0:
                    raise ValueError("Manifest zawiera nieprawidłowy czas klipu.")
                clip_start = operation.get("clip_start_s", 0.0)
                clip_end = operation.get("clip_end_s", min(float(media_duration), self._video_default_clip_s()))
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (clip_start, clip_end)):
                    raise ValueError("Nieprawidłowe granice wycinka wideo.")
                clip_start, clip_end = float(clip_start), float(clip_end)
                scenes.insert(position, {"scene_type": "video", "photo_id": photo_id, "caption": "", "clip_start_s": clip_start, "clip_end_s": clip_end, "duration_s": clip_end - clip_start, "video_audio": operation.get("video_audio", "muted"), "facts_used": [], "uncertain": False})
            else:
                photo_id = operation.get("photo_id")
                scenes.insert(position, {"scene_type": "photo", "photo_id": photo_id, "caption": operation.get("caption", ""), "duration_s": self._default_scene_duration_s(folder, operation.get("caption", "")), "facts_used": [], "uncertain": False})
        else:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(scenes):
                raise ValueError("Nieprawidłowa scena.")
            if action == "delete":
                scenes.pop(index)
            elif action in {"move-up", "move-down"}:
                target = index + (-1 if action == "move-up" else 1)
                if 0 <= target < len(scenes):
                    scenes[index], scenes[target] = scenes[target], scenes[index]
            elif action == "replace":
                current_type = scenes[index].get("scene_type", "photo")
                if current_type not in {"photo", "video"}:
                    raise ValueError("Tę scenę można podmienić tylko zdjęciem albo klipem wideo.")
                new_photo_id = operation.get("photo_id")
                if current_type == "video":
                    media = next((item for item in self._manifest(folder)["photos"] if item.get("photo_id") == new_photo_id), None)
                    if not media or media.get("media_type", "photo") != "photo":
                        raise ValueError("Nie znaleziono zdjęcia w projekcie.")
                    scenes[index] = {"scene_type": "photo", "photo_id": new_photo_id, "caption": "", "duration_s": self._default_scene_duration_s(folder, ""), "facts_used": [], "uncertain": False}
                else:
                    if new_photo_id != scenes[index].get("photo_id"):
                        scenes[index].pop("preserve_full_frame", None)
                    scenes[index]["photo_id"] = new_photo_id
            elif action == "replace-video":
                if scenes[index].get("scene_type", "photo") not in {"photo", "video"}:
                    raise ValueError("Klip może zastąpić tylko scenę zdjęciową albo inny klip.")
                photo_id = operation.get("photo_id")
                media = next((item for item in self._manifest(folder)["photos"] if item.get("photo_id") == photo_id), None)
                if not media or media.get("media_type", "photo") != "video":
                    raise ValueError("Nie znaleziono klipu wideo w projekcie.")
                media_duration = media.get("duration_s")
                clip_start = operation.get("clip_start_s", 0.0)
                clip_end = operation.get("clip_end_s", min(float(media_duration or 0), self._video_default_clip_s()))
                if isinstance(media_duration, bool) or not isinstance(media_duration, (int, float)) or not math.isfinite(float(media_duration)) or media_duration <= 0 or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (clip_start, clip_end)):
                    raise ValueError("Nieprawidłowe granice klipu wideo.")
                clip_start, clip_end = float(clip_start), float(clip_end)
                if clip_start < 0 or clip_end <= clip_start or clip_end > float(media_duration) or clip_end - clip_start < min(1.0, float(media_duration)):
                    raise ValueError("Wycinek wideo musi mieścić się w granicach pliku.")
                scenes[index] = {"scene_type": "video", "photo_id": photo_id, "caption": "", "clip_start_s": clip_start, "clip_end_s": clip_end, "duration_s": clip_end - clip_start, "video_audio": "muted", "facts_used": [], "uncertain": False}
            elif action == "update":
                if scenes[index].get("scene_type", "photo") == "video":
                    for key in ("clip_start_s", "clip_end_s", "video_audio"):
                        if key in operation:
                            scenes[index][key] = operation[key]
                    if "comments" in operation:
                        try:
                            scenes[index]["comments"] = normalize_comments(operation["comments"])
                        except ValueError as exc:
                            raise ValueError(f"Scena wideo {index + 1}: {exc}") from exc
                    if "clip_start_s" in operation or "clip_end_s" in operation:
                        start, end = scenes[index].get("clip_start_s"), scenes[index].get("clip_end_s")
                        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (start, end)):
                            raise ValueError("Nieprawidłowe granice wycinka wideo.")
                        scenes[index]["duration_s"] = float(end) - float(start)
                    scenes[index]["caption"] = ""
                else:
                    if "preserve_full_frame" in operation:
                        preserve = operation["preserve_full_frame"]
                        if not isinstance(preserve, bool):
                            raise ValueError("preserve_full_frame musi mieć wartość logiczną.")
                        if preserve:
                            scenes[index]["preserve_full_frame"] = True
                        else:
                            scenes[index].pop("preserve_full_frame", None)
                    if "caption" in operation:
                        scenes[index]["caption"] = operation["caption"]
                        warnings = scenes[index].get("warnings", [])
                        if isinstance(warnings, list):
                            remaining = [warning for warning in warnings if not (isinstance(warning, dict) and warning.get("field") == "caption")]
                            if remaining:
                                scenes[index]["warnings"] = remaining
                            else:
                                scenes[index].pop("warnings", None)
                        scenes[index]["uncertain"] = False
                    if "duration_s" in operation:
                        scenes[index]["duration_s"] = operation["duration_s"]
            else:
                raise ValueError("Nieznana zmiana sceny.")
        saved = self.save_storyboard(
            project_id, {**storyboard, "scenes": scenes},
            allow_duplicates=operation.get("allow_duplicate") is True,
        )
        current_state = self._state(folder)
        if current_state.get("ai_undo_count", 0) > 0 and not current_state.get("ai_manual_edit_since_ai"):
            self._save_state(folder, {"ai_manual_edit_since_ai": True})
        decorated = self._summary(project_id, folder).get("storyboard") or saved
        return {"storyboard": decorated, "total_duration_s": sum(scene["duration_s"] for scene in saved["scenes"])}

    # --- GPS place names: one scene caption rewritten around its place (Część 3 / e) ---
    def rewrite_scene_location(self, project_id: str, index: Any, payload: dict[str, Any]) -> dict[str, Any]:
        """Save the file's place override, then rewrite only this scene's caption (one text request)."""
        if not isinstance(payload, dict):
            raise ValueError("Nieprawidłowe dane miejsca.")
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            folder = self._project_dir(slug)
            storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
            scenes = storyboard.get("scenes")
            if not isinstance(scenes, list):
                raise ValueError("Nie znaleziono scenariusza do edycji.")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(scenes):
                raise ValueError("Nieprawidłowa scena.")
            scene = scenes[index]
            if not isinstance(scene, dict) or scene.get("scene_type", "photo") != "photo":
                raise ValueError("Opis z GPS można przepisać tylko przy scenie ze zdjęciem.")
            manifest_photos = self._manifest(folder).get("photos", [])
            media = next((photo for photo in manifest_photos if photo.get("photo_id") == scene.get("photo_id")), None)
            name = _locations.validate_item_name(payload.get("item"))
            if not media or media.get("relative_path") != name:
                raise ValueError("To zdjęcie nie należy do tej sceny.")
            disabled = payload.get("disabled")
            if not isinstance(disabled, bool):
                raise ValueError("Pole disabled musi być włączone albo wyłączone.")
            place_label = _clean_custom_label(payload.get("place_label"))
            if not disabled and not place_label:
                raise ValueError("Ta lokalizacja nie ma nazwy do wpisania. Wybierz nazwę miejsca albo „Brak”.")
            category = _clean_custom_label(payload.get("category"))
            region = _clean_custom_label(payload.get("region"))
            altitude = payload.get("altitude_m")
            if altitude is not None:
                if isinstance(altitude, bool) or not isinstance(altitude, (int, float)) or not math.isfinite(float(altitude)):
                    raise ValueError("Nieprawidłowa wysokość.")
                altitude = float(altitude) if float(altitude) >= _locations.ALTITUDE_LABEL_MIN_M else None
            caption = payload.get("caption", scene.get("caption", ""))
            if caption is None:
                caption = ""
            if not isinstance(caption, str) or len(caption) > 500:
                raise ValueError("Podpis sceny jest nieprawidłowy.")
            caption = caption.strip()

            # 1) The place choice is saved first; a later AI failure never loses it.
            document = _locations.load_project_locations(folder)
            if document is None:
                raise ValueError("Nie ma jeszcze rozpoznanych miejsc. Najpierw uruchom rozpoznawanie z GPS.")
            _locations.update_item_override(
                document, name, custom_label=place_label, disabled=disabled,
                label_given=not disabled, disabled_given=True,
            )
            _locations.save_project_locations(folder, document)
            info = _locations.resolve_item_location(document, name)

            if not caption:
                raise ValueError("Ta scena nie ma podpisu do przepisania. Miejsce zostało zapisane, podpis bez zmian.")
            from .ai import location_rewrite, place_facts
            from .ai.client import AiError
            from .ai.config import load_ai_config
            # The scene uses the fact the user picked for this file (also a commercial one), else the automatic
            # choice for a non-commercial place. Only the cache is read here.
            fact_text = ""
            if not disabled:
                record, _is_stop = _locations._locate(document, name)
                place = place_facts.place_for_info(info, (record or {}).get("lat"), (record or {}).get("lon"))
                if place is not None:
                    entry = place_facts.PlaceFactsCache(self._place_facts_path()).get(place_facts.fact_key(place))
                    chosen = place_facts.choose_fact(
                        entry, selected_fact_id=info.get("selected_fact_id"),
                        commercial=place_facts.is_commercial_place(place), region_used=False,
                    )
                    fact_text = str(chosen.get("text") or "") if chosen else ""
            try:
                api_key = load_api_key(self.repo_root / ".env")
                model = load_ai_config().model
                new_caption = location_rewrite.rewrite_caption(
                    caption, place_label=place_label, disabled=disabled,
                    category=category, region=region, altitude_m=altitude, fact=fact_text,
                    api_key=api_key, model=model,
                )
            except AiError as exc:
                raise ValueError(str(exc)) from None

            scene["caption"] = new_caption
            warnings = scene.get("warnings") if isinstance(scene.get("warnings"), list) else []
            remaining = [w for w in warnings if not (isinstance(w, dict) and w.get("field") == "caption")]
            if remaining:
                scene["warnings"] = remaining
            else:
                scene.pop("warnings", None)
            scene["uncertain"] = False
            scenes[index] = scene
            saved = self.save_storyboard(slug, {**storyboard, "scenes": scenes})
            decorated = self._summary(slug, folder).get("storyboard") or saved
            return {"storyboard": decorated, "caption": new_caption, "item": self._location_item_view(document, name)}

    # --- GPS place names (Część 2): settings key, privacy switch, scan, edits --------

    def _google_maps_key_status(self) -> dict[str, Any]:
        try:
            key = _locations.load_google_maps_key(self.repo_root / ".env")
        except _locations.LocationError:
            return {"set": False, "masked": None}
        if not key:
            return {"set": False, "masked": None}
        return {"set": True, "masked": _masked_maps_key(key)}

    def _gps_enabled(self, folder: Path) -> bool:
        return self._state(folder).get("use_gps_locations") is not False

    def _name_translation(self) -> tuple[Any, Callable[[list[str]], list[str]] | None]:
        """The place-name cache and, only when a Gemini key is set, the batch translator. Never raises."""
        cache = _locations.PlaceNameCache(self.data_root / _locations.NAME_CACHE_FILENAME)
        translator = None
        try:
            from .ai import place_names
            from .ai.config import load_ai_config

            translator = place_names.make_name_translator(load_api_key(self.repo_root / ".env"),
                                                          load_ai_config(self.config_path).model)
        except Exception:  # no key or no model: names stay untranslated, so they stay hidden
            translator = None
        return cache, translator

    def _ai_location_context(self, folder: Path, *, facts: bool = False,
                             auto_place_facts: bool = True) -> dict[str, Any] | None:
        """Fresh, filtered place context for the AI prompts; None when GPS is off or unavailable (no GPS data sent).

        With facts=True, a verified fact from the local cache is added per file (no network call here).
        With auto_place_facts=False and facts=False, a file gets only the fact the user picked for it.
        """
        if not self._gps_enabled(folder):
            return None
        try:
            data = _locations.load_project_locations(folder)
            if not data:
                return None
            names = [photo.get("relative_path") for photo in self._manifest(folder)["photos"]
                     if isinstance(photo, dict) and isinstance(photo.get("relative_path"), str)]
            context = _locations.build_ai_location_context(data, names)
            if context.get("enabled") is True:
                from .ai import place_facts

                # Cache reads only. Without `facts` (no documentary style, no request) a file gets facts only when
                # the user picked one explicitly, so a chosen fact (also for a commercial place) always reaches
                # the model, and nothing is added automatically.
                found = place_facts.document_fact_entries(data, place_facts.PlaceFactsCache(self._place_facts_path()))
                for name, info in found.items():
                    item = context["by_item"].get(name)
                    if not isinstance(item, dict) or not item.get("place") or item.get("user_disabled") is True:
                        continue
                    selected = _locations.resolve_item_location(data, name).get("selected_fact_id")
                    if not facts and selected is None:
                        continue
                    entry = info["entry"]
                    commercial = place_facts.is_commercial_place(info["place"])
                    # A commercial place sends no cached fact unless the user explicitly picked one ("none" is a pick
                    # of no fact). The card still shows the cached facts: _location_item_view does not read this.
                    explicit_choice = selected not in (None, "", "none")
                    if entry is not None and entry.get("status") == "ok" and (explicit_choice or not commercial):
                        only_chosen = not facts and not auto_place_facts
                        item["facts"] = [{"id": f["id"], "scope": f["scope"], "text": f["text"]}
                                         for f in place_facts.entry_facts(entry)
                                         if not only_chosen or f.get("id") == selected]
                    item["selected_fact_id"] = selected
                    item["commercial"] = commercial
            return context
        except Exception:  # GPS context is optional and must never block an AI job
            return None

    def _place_facts_path(self) -> Path:
        return self.data_root / "place_facts_cache.json"

    def _ensure_translated_place_names(self, folder: Path) -> bool:
        """Translate the untranslated non-Latin place names of a saved project, whatever the curiosity setting.

        Runs before the AI context is built. Only the translator (one batched request, and none when every name
        is already cached) and the saved file change; custom labels and item overrides are never touched.
        True when a stop changed. Never raises.
        """
        try:
            if not self._gps_enabled(folder):
                return False
            document = _locations.load_project_locations(folder)
            if not document:
                return False
            cache, translator = self._name_translation()
            changed = _locations.translate_stop_names(document.get("stops") or [], cache, translator)
            if changed:
                _locations.save_project_locations(folder, document)
            return bool(changed)
        except Exception:  # a translation problem never blocks the AI job
            return False

    def _prepare_place_facts(self, folder: Path, update: Callable[[int, int, str], None]) -> None:
        """Search verified curiosities for the project's places (network, cached). Never raises.

        Names are translated beforehand by _ensure_translated_place_names, so no translation happens here.
        """
        from .ai import place_facts
        from .ai.config import load_ai_config

        try:
            document = _locations.load_project_locations(folder)
            if not document:
                return
            model = load_ai_config(self.config_path).model
            place_facts.prepare_place_facts(document, self._place_facts_path(), model=model, progress=update)
        except Exception:  # a failed search leaves the storyboard without facts, never without a storyboard
            return

    def _place_facts_by_item(self, document: Any) -> dict[str, dict[str, Any]]:
        """Read-only: the verified fact of each file's current place, from the local cache only."""
        from .ai import place_facts

        try:
            return place_facts.facts_for_document(document, place_facts.PlaceFactsCache(self._place_facts_path()))
        except Exception:
            return {}

    @staticmethod
    def _disable_saved_locations(folder: Path) -> None:
        """Keep locations.json (manual edits survive) but mark it disabled."""
        document = _locations.load_project_locations(folder)
        if document is not None and document.get("enabled") is not False:
            document["enabled"] = False
            _locations.save_project_locations(folder, document)

    def _run_locations_refresh(self, folder: Path, update: Callable[[int, int, str], None] | None = None) -> dict[str, Any]:
        """Best-effort GPS step after a photo scan. Never raises: problems come back as a status."""
        if not self._gps_enabled(folder):
            self._disable_saved_locations(folder)
            return {"status": "off", "message": "Rozpoznawanie miejsc z GPS jest wyłączone w tym projekcie."}
        try:
            items, item_warnings = _locations.items_from_manifest(folder)
            working = [item.copy() for item in items]
            _locations.resolve_video_locations(working)
            total = len(_locations.group_stops(working))
            key = _locations.load_google_maps_key(self.repo_root / ".env")
            cache = _locations.GeocodeCache(self.data_root / _locations.CACHE_FILENAME)
            resolver = _ProgressPlaceResolver(cache, google_api_key=key, live=True, progress=update, total=total)
            previous = _locations.load_project_locations(folder)
            name_cache, name_translator = self._name_translation()
            try:
                document = _locations.build_project_locations(
                    items, resolver=resolver, previous=previous, name_cache=name_cache, name_translator=name_translator,
                )
                name_cache.save()
            except OSError:
                item_warnings.append("Nie udało się zapisać data/place_names_cache.json.")
            finally:
                try:
                    cache.save()
                except OSError:
                    item_warnings.append("Nie udało się zapisać pamięci podręcznej nazw miejsc (data/geocode_cache.json).")
            document["warnings"] = _locations._unique(list(item_warnings) + list(document.get("warnings", [])))
            _locations.save_project_locations(folder, document)
        except Exception as exc:  # noqa: BLE001 - a GPS problem must never break the photo scan
            return {"status": "error", "message": f"Nie udało się rozpoznać miejsc z GPS: {self._friendly_error(exc)}"}
        return {
            "status": "ok",
            "stops": len(document["stops"]),
            "provider_summary": document["provider_summary"],
            "warnings": document["warnings"],
            "message": _locations_completion_message({"status": "ok", "stops": len(document["stops"]),
                                                      "provider_summary": document["provider_summary"]}),
        }

    def start_locations_scan(self, project_id: str) -> dict[str, Any]:
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            folder = self._project_dir(slug)
            if not self._gps_enabled(folder):
                self._disable_saved_locations(folder)
                return {"job_id": None, "skipped": True,
                        "message": "Rozpoznawanie miejsc z GPS jest wyłączone w tym projekcie. "
                                   "Włącz przełącznik w kroku 1, aby je uruchomić."}
            job_id = self._start_job(
                "Rozpoznaję miejsca z GPS…",
                lambda update: self._run_locations_refresh(folder, update),
                project_id=slug,
                completion_message=_locations_completion_message,
            )
        return {"job_id": job_id, "skipped": False}

    def locations_document(self, project_id: str) -> dict[str, Any]:
        slug = safe_project_id(project_id)
        folder = self._project_dir(slug)
        document = _locations.load_project_locations(folder)
        return {
            "project_id": slug,
            "use_gps_locations": self._gps_enabled(folder),
            "google_maps_key": self._google_maps_key_status(),
            "locations": document,
            "items": self._location_items(document),
        }

    def _facts_by_file(self, document: Any) -> dict[str, dict[str, Any]]:
        """File name -> {"place", "entry"} from the local cache only (no network, no SDK)."""
        from .ai import place_facts

        try:
            return place_facts.document_fact_entries(document, place_facts.PlaceFactsCache(self._place_facts_path()))
        except Exception:
            return {}

    def _location_item_view(self, document: Any, name: str, found: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """One file as the UI needs it: the resolved place plus its cached facts. The same shape from every
        endpoint (/locations, a saved change, a rewrite), so the card never loses its ℹ Źródła link."""
        from .ai import place_facts

        if found is None:
            found = self._facts_by_file(document)
        info = _locations.resolve_item_location(document, name)
        facts_entry = found.get(name)
        entry = facts_entry["entry"] if facts_entry else None
        if entry is not None and entry.get("status") == "ok":
            info["facts"] = place_facts.facts_view(entry)
            info["fact"] = str(entry.get("fact") or "")
            info["fact_sources"] = [domain for fact in info["facts"][:1] for domain in fact["domains"]]
        else:
            info["facts"] = []  # no verified fact: no fact keys at all (the legacy contract)
        info["fact_status"] = str(entry.get("status") or "") if entry is not None else ""
        info["is_commercial"] = bool(facts_entry and place_facts.is_commercial_place(facts_entry["place"]))
        return info

    def _location_items(self, document: Any) -> list[dict[str, Any]]:
        """Per file, from the cache only: facts, fact_status, selected_fact_id, is_commercial."""
        found = self._facts_by_file(document)
        return [self._location_item_view(document, name, found) for name in _locations.gps_item_names(document)]

    def search_location_facts(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Manual 🔍 search for the file's active place. It bypasses the commercial filter and the review threshold.

        Order matters for speed: the local cache is read FIRST. A fresh entry ('ok' or 'brak') is returned at once
        with from_cache=True, without loading the key, the config or the Gemini SDK. Only without an entry, or with
        force=True, is the client created and Google Search called. A 'Brak' file never calls the API.
        """
        if not isinstance(payload, dict):
            raise ValueError("Nieprawidłowe dane wyszukiwania.")
        from .ai import place_facts, usage_log

        slug = safe_project_id(project_id)
        folder = self._project_dir(slug)
        document = _locations.load_project_locations(folder)
        if document is None:
            raise ValueError("Nie ma jeszcze rozpoznanych miejsc. Najpierw uruchom rozpoznawanie z GPS.")
        force = payload.get("force", False)
        if not isinstance(force, bool):
            raise ValueError("Pole force musi być włączone albo wyłączone.")
        photo_id = payload.get("photo_id")
        media = next((photo for photo in self._manifest(folder).get("photos", [])
                      if isinstance(photo, dict) and photo.get("photo_id") == photo_id), None)
        if media is None or not isinstance(media.get("relative_path"), str):
            raise ValueError("Nie ma takiego zdjęcia w tym projekcie.")
        name = media["relative_path"]
        info = _locations.resolve_item_location(document, name)
        if not info["has_gps"]:
            raise ValueError("Nie ma GPS dla tego zdjęcia, więc nie ma miejsca do wyszukania.")
        selected = info.get("selected_fact_id")
        if info["disabled"]:
            return {"status": "disabled", "fact_status": "", "facts": [], "selected_fact_id": selected,
                    "from_cache": False, "message": "Dla tego zdjęcia wybrano „Brak”, więc nie szukam ciekawostek."}
        record, _is_stop = _locations._locate(document, name)
        place = place_facts.place_for_info(info, (record or {}).get("lat"), (record or {}).get("lon"))
        if place is None:
            return {"status": "none", "fact_status": "", "facts": [], "selected_fact_id": selected,
                    "from_cache": False, "message": "To zdjęcie nie ma nazwy miejsca do wyszukania."}

        cache = place_facts.PlaceFactsCache(self._place_facts_path())
        label = f"place_facts_single ({place_facts._safe_text(place.get('name'), 60)})"
        if not force:
            entry = cache.get(place_facts.fact_key(place))
            if entry is not None:  # answered locally: no key, no config, no SDK, no tokens
                usage_log.record_cache_hit(label)
                return self._search_answer(entry, selected, from_cache=True)

        try:
            from .ai.config import load_ai_config

            api_key = load_api_key(self.repo_root / ".env")
            model = load_ai_config(self.config_path).model
            from .ai.client import create_client

            client = create_client(api_key)
        except Exception as exc:  # AiError carries a safe Polish message; anything else gets a generic one
            message = str(exc) if type(exc).__name__ == "AiError" else "Nie udało się uruchomić wyszukiwania ciekawostek."
            return {"status": "error", "fact_status": "", "facts": [], "selected_fact_id": selected,
                    "from_cache": False, "message": message}
        result = place_facts.fetch_single_place_facts(
            place, client=client, model=model, cache=cache, bypass_gate=True, force_refresh=force,
        )
        if result.get("status") not in ("ok", "brak"):
            return {"status": "error", "fact_status": "", "facts": [], "selected_fact_id": selected,
                    "from_cache": False, "message": str(result.get("message") or "Nie udało się wyszukać ciekawostek.")}
        return self._search_answer(result, selected, from_cache=False)

    @staticmethod
    def _search_answer(entry: dict[str, Any], selected: Any, *, from_cache: bool) -> dict[str, Any]:
        from .ai import place_facts

        status = str(entry.get("status") or "")
        facts = place_facts.facts_view(entry) if status == "ok" else []
        if status == "ok":
            message = f"Znaleziono sprawdzonych faktów: {len(facts)}." + (" (z pamięci)" if from_cache else "")
        else:
            message = "Brak zweryfikowanych faktów dla tego miejsca."
        return {"status": status, "fact_status": status, "facts": facts, "selected_fact_id": selected,
                "from_cache": from_cache, "message": message}

    def update_project_locations(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Save the user's edits only: enabled, custom_label and disabled per stop. Atomic write."""
        if not isinstance(payload, dict):
            raise ValueError("Nieprawidłowe dane zmian miejsc.")
        slug = safe_project_id(project_id)
        with self._project_lock(slug):
            self._assert_project_idle(slug)
            folder = self._project_dir(slug)
            document = _locations.load_project_locations(folder)
            if document is None:
                raise ValueError("Nie ma jeszcze rozpoznanych miejsc. Najpierw uruchom rozpoznawanie z GPS.")
            if "item" in payload:
                return self._update_item_location(folder, document, payload)
            if "enabled" in payload:
                if not isinstance(payload["enabled"], bool):
                    raise ValueError("Pole enabled musi być włączone albo wyłączone.")
                document["enabled"] = payload["enabled"]
            changes = payload.get("stops", [])
            if not isinstance(changes, list) or len(changes) > 1000:
                raise ValueError("Nieprawidłowa lista zmian przystanków.")
            by_id = {stop.get("stop_id"): stop for stop in document.get("stops", []) if isinstance(stop, dict)}
            for change in changes:
                if not isinstance(change, dict):
                    raise ValueError("Nieprawidłowa zmiana przystanku.")
                stop = by_id.get(change.get("stop_id"))
                if stop is None:
                    raise ValueError("Nie znaleziono tego przystanku w locations.json.")
                if "custom_label" in change:
                    stop["custom_label"] = _clean_custom_label(change["custom_label"])
                if "disabled" in change:
                    if not isinstance(change["disabled"], bool):
                        raise ValueError("Pole disabled musi być włączone albo wyłączone.")
                    stop["disabled"] = change["disabled"]
            _locations.save_project_locations(folder, document)
            return document

    def _update_item_location(self, folder: Path, document: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        """Per-file override for one photo or clip: {"item", "custom_label"?, "disabled"?}. Atomic write."""
        name = _locations.validate_item_name(payload.get("item"))
        if name not in _locations.known_item_names(document):
            raise ValueError("Nie ma takiego zdjęcia ani klipu w rozpoznanych miejscach.")
        label_given = "custom_label" in payload
        disabled_given = "disabled" in payload
        selected_given = "selected_fact_id" in payload
        if disabled_given and not isinstance(payload["disabled"], bool):
            raise ValueError("Pole disabled musi być włączone albo wyłączone.")
        label = _clean_custom_label(payload.get("custom_label")) if label_given else None
        info = _locations.update_item_override(
            document, name,
            custom_label=label, disabled=payload.get("disabled"),
            label_given=label_given, disabled_given=disabled_given,
            selected_fact_id=payload.get("selected_fact_id"), selected_given=selected_given,
        )
        _locations.save_project_locations(folder, document)
        return {"item": self._location_item_view(document, name), "locations": document}

    def _mask_key(self) -> dict[str, Any]:
        try:
            key = load_api_key()
        except Exception:
            return {"set": False, "masked": None}
        return {"set": True, "masked": "••••" + key[-4:]}

    def settings(self) -> dict[str, Any]:
        raw: dict[str, Any] = {}
        if self.config_path.is_file() and not self.config_path.is_symlink():
            try:
                import yaml
                loaded = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
            except Exception:
                raw = {}
        model = raw.get("model", "")
        vision_model = raw.get("vision_model", "") or ""
        ai_options = raw.get("ai", {})
        use_folder_tags = ai_options.get("use_folder_tags", False) if isinstance(ai_options, dict) else False
        tts_options = raw.get("tts", {})
        if not isinstance(tts_options, dict):
            tts_options = {}
        from .tts import ELEVENLABS_MODEL_CHOICES, DEFAULT_ELEVENLABS_MODEL, ELEVENLABS_MODEL_RE, cloud_api_key_status
        elevenlabs_model = tts_options.get("elevenlabs_model", DEFAULT_ELEVENLABS_MODEL)
        if not isinstance(elevenlabs_model, str) or not ELEVENLABS_MODEL_RE.fullmatch(elevenlabs_model.strip()):
            elevenlabs_model = DEFAULT_ELEVENLABS_MODEL
        tts_model = tts_options.get("model", "gemini-2.5-flash-preview-tts")
        rpm = tts_options.get("max_requests_per_minute", 9.0)
        if not isinstance(tts_model, str) or not tts_model.strip():
            tts_model = "gemini-2.5-flash-preview-tts"
        if isinstance(rpm, bool) or not isinstance(rpm, (int, float)) or not math.isfinite(float(rpm)) or rpm < 0:
            rpm = 9.0
        render_options = raw.get("render", {})
        if not isinstance(render_options, dict):
            render_options = {}
        landscape_fit_default = render_options.get("landscape_fit", "fill")
        if landscape_fit_default not in {"blur", "fill"}:
            landscape_fit_default = "fill"
        tail_margin_s = tts_options.get("tail_margin_s", 1.5)
        if (isinstance(tail_margin_s, bool) or not isinstance(tail_margin_s, (int, float))
                or not math.isfinite(float(tail_margin_s)) or not 0 <= float(tail_margin_s) <= 60):
            tail_margin_s = 1.5
        voice_payload = self._tts_voice_payload()
        return {
            "key": self._mask_key(),
            "model": normalize_model_name(model) if isinstance(model, str) else "",
            "vision_model": normalize_model_name(vision_model) if isinstance(vision_model, str) else "",
            "tts_model": tts_model.strip(),
            "elevenlabs_model": elevenlabs_model.strip(),
            "elevenlabs_models": list(ELEVENLABS_MODEL_CHOICES),
            "google_cloud_key": cloud_api_key_status("google_cloud"),
            "elevenlabs_key": cloud_api_key_status("elevenlabs"),
            "google_maps_key": self._google_maps_key_status(),
            "tts_max_requests_per_minute": float(rpm),
            "tts_tail_margin_s": float(tail_margin_s),
            "tts_voices": voice_payload["tts_voices"],
            "tts_default_voice_id": voice_payload["default_voice_id"],
            "landscape_fit_default": landscape_fit_default,
            "use_folder_tags": use_folder_tags is True,
        }

    def save_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.save_settings_impl(payload)

    def save_settings_impl(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("clear_key") is True:
            if self.secret_path.exists() and not self.secret_path.is_symlink():
                self.secret_path.unlink()
        clear_provider = payload.get("clear_provider_key")
        if clear_provider is not None and clear_provider not in {"google_cloud", "elevenlabs", "google_maps"}:
            raise ValueError("Nieznany dostawca lektora do usunięcia klucza.")
        env_updates: dict[str, str | None] = {}
        for provider, field, env_name in _CLOUD_KEY_FIELDS:
            if clear_provider == provider:
                env_updates[env_name] = None
            value = payload.get(field, "")
            if value:
                cleaned = value.strip() if isinstance(value, str) else ""
                if (len(cleaned) < 8 or len(value) > 500 or any(ch.isspace() for ch in cleaned)
                        or any(ch in cleaned for ch in "#'\"")):
                    raise ValueError("Klucz API ma nieprawidłowy format.")
                env_updates[env_name] = cleaned
        if env_updates:
            self._update_env(env_updates)
        api_key = payload.get("api_key", "")
        if api_key:
            if not isinstance(api_key, str) or len(api_key.strip()) < 12 or len(api_key) > 500:
                raise ValueError("Klucz API ma nieprawidłowy format.")
            self.secret_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(self.secret_path, {"GEMINI_API_KEY": api_key.strip()})
            try:
                self.secret_path.chmod(0o600)
            except OSError:
                pass
        from .tts import ELEVENLABS_MODEL_CHOICES
        elevenlabs_model = payload.get("elevenlabs_model")
        if elevenlabs_model is not None and (
            not isinstance(elevenlabs_model, str) or elevenlabs_model.strip() not in ELEVENLABS_MODEL_CHOICES
        ):
            raise ValueError("Wybierz jeden z dostępnych modeli ElevenLabs.")
        model = payload.get("model", "")
        vision_model = payload.get("vision_model", "")
        for label, value in (("model", model), ("vision_model", vision_model)):
            if not isinstance(value, str) or len(value) > 180:
                raise ValueError(f"Nieprawidłowa nazwa {label}.")
        model = normalize_model_name(model)
        vision_model = normalize_model_name(vision_model)
        tts_model = payload.get("tts_model")
        if tts_model is not None and (
            not isinstance(tts_model, str) or not tts_model.strip() or len(tts_model) > 160
        ):
            raise ValueError("Nieprawidłowa nazwa modelu TTS.")
        tts_rpm = payload.get("tts_max_requests_per_minute")
        if tts_rpm is not None and (
            isinstance(tts_rpm, bool)
            or not isinstance(tts_rpm, (int, float))
            or not math.isfinite(float(tts_rpm))
            or float(tts_rpm) < 0
        ):
            raise ValueError("Limit zapytań TTS musi być liczbą większą lub równą 0.")
        use_folder_tags = payload.get("use_folder_tags")
        if use_folder_tags is not None and not isinstance(use_folder_tags, bool):
            raise ValueError("use_folder_tags musi być wartością logiczną.")
        if (model or use_folder_tags is not None or tts_model is not None or tts_rpm is not None
                or elevenlabs_model is not None):
            # Round-trip edit: only the changed values are touched, so comments and
            # the layout of the user's config.yaml survive the save.
            document = self._config_document_for_update()
            if model:
                document["model"] = model.strip()
                document["vision_model"] = vision_model.strip()
            if use_folder_tags is not None:
                ai_options = document.get("ai")
                if not isinstance(ai_options, dict):
                    ai_options = _new_commented_map()
                ai_options["use_folder_tags"] = use_folder_tags
                document["ai"] = ai_options
            if tts_model is not None or tts_rpm is not None or elevenlabs_model is not None:
                tts_options = document.get("tts")
                if not isinstance(tts_options, dict):
                    tts_options = _new_commented_map()
                if tts_model is not None:
                    tts_options["model"] = tts_model.strip()
                if elevenlabs_model is not None:
                    tts_options["elevenlabs_model"] = elevenlabs_model.strip()
                if tts_rpm is not None:
                    tts_options["max_requests_per_minute"] = float(tts_rpm)
                document["tts"] = tts_options
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_text_atomic(self.config_path, _dump_config_document(document))
        return self.settings()

    def _update_env(self, updates: dict[str, str | None]) -> None:
        """Write cloud TTS keys to the repository .env; never to config.yaml."""
        path = self.repo_root / ".env"
        if path.is_symlink():
            raise ValueError(".env jest dowiązaniem symbolicznym; nie zapisuję przez nie kluczy.")
        try:
            existing = path.read_text(encoding="utf-8") if path.is_file() else ""
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Nie można odczytać .env ({type(exc).__name__}).") from exc
        self._write_text_atomic(path, _env_file_text(existing, updates))
        try:
            path.chmod(0o600)
        except OSError:
            pass

    def _config_document_for_update(self) -> Any:
        """Load config.yaml for a round-trip edit, or a fresh copy of the example template.

        An unreadable or non-mapping config.yaml is never replaced: the save is refused
        so that existing settings are not silently lost.
        """
        if self.config_path.is_symlink():
            raise ValueError("config.yaml jest dowiązaniem symbolicznym; nie zapisuję przez nie ustawień.")
        _ruamel_yaml()  # missing package is reported as itself, not as a broken file
        if self.config_path.is_file():
            try:
                document = _load_config_document(self.config_path.read_text(encoding="utf-8"))
            except Exception as exc:  # ruamel raises its own YAMLError hierarchy, plus OSError/ValueError
                raise ValueError(
                    "Nie można zapisać ustawień: config.yaml nie daje się odczytać jako mapa YAML. "
                    f"Popraw plik ręcznie albo usuń go, a program utworzy nowy. ({type(exc).__name__})"
                ) from exc
            return document
        template = self.repo_root / "config.example.yaml"
        if template.is_file() and not template.is_symlink():
            try:
                return _load_config_document(template.read_text(encoding="utf-8"))
            except Exception:
                pass
        return _new_commented_map()

    def _friendly_error(self, error: Exception) -> str:
        message = str(error)[:1200]
        if isinstance(error, _merge.MergeError):
            # Merge messages are already specific Polish text (names the mismatching parts).
            return message
        folded = message.casefold()
        if "storyboard.json" in folded and "już istnieje" in folded:
            return "Scenariusz jest już zapisany. Potwierdź zastąpienie go nowym scenariuszem w Kreatorze."
        if "503" in folded or "service unavailable" in folded:
            return "Gemini jest chwilowo niedostępny (503). Zapisane opisy są bezpieczne — możesz wznowić analizę bez powtarzania ukończonych zdjęć."
        if "429" in folded or "resource_exhausted" in folded:
            if any(term in folded for term in ("per minute", "rpm", "requests per minute")):
                return "Gemini chwilowo ograniczył liczbę zapytań na minutę. Odczekaj chwilę i spróbuj ponownie; w Ustawieniach możesz wybrać inny model."
            if any(term in folded for term in ("per day", "daily", "per_day")):
                return "Wykorzystano dzienny limit Gemini dla tego modelu. Spróbuj jutro albo wybierz model z dostępnym limitem w Ustawieniach."
            return "Gemini zgłosił limit zapytań (429) — może chodzić o limit na minutę albo na dzień. Odczekaj lub otwórz Ustawienia i wybierz inny model."
        if "brak klucza gemini" in folded or "gemini_api_key" in folded:
            return "Aby użyć funkcji AI, zapisz klucz Gemini w Ustawieniach. Klucz pozostaje tylko na tym komputerze."
        if "config.yaml" in folded or "prawidłową nazwę modelu" in folded or "nie znaleziono config" in folded:
            return "Wybierz model Gemini w Ustawieniach Kreatora, a potem spróbuj ponownie."
        if "ffmpeg" in folded or "ffprobe" in folded:
            return "Do zapisania filmu MP4 brakuje składnika renderującego. Sprawdź sekcję instalacji Kreatora w README."
        # Never echo credentials even if a third-party error includes request details.
        candidates = [os.environ.get(name, "") for name in _SECRET_ENV_NAMES]
        try:
            from dotenv import dotenv_values
            env_values = dotenv_values(self.repo_root / ".env")
            candidates.extend(env_values.get(name, "") for name in _SECRET_ENV_NAMES)
        except (ImportError, OSError, UnicodeError):
            pass
        try:
            secret = json.loads(self.secret_path.read_text(encoding="utf-8"))
            if isinstance(secret, dict):
                candidates.append(secret.get("GEMINI_API_KEY", ""))
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
        for credential in candidates:
            if isinstance(credential, str) and credential:
                message = message.replace(credential, "[ukryty klucz]")
        return message

    def _start_job(
        self,
        label: str,
        action: Callable[[Callable[[int, int, str], None]], Any],
        *,
        project_id: str | None = None,
        job_type: str | None = None,
        completion_message: Callable[[Any], str] | None = None,
        also_project_ids: Iterable[str] = (),
    ) -> str:
        job_id = secrets.token_urlsafe(15)
        project_lock = self._project_lock(project_id) if project_id else None
        if project_lock:
            project_lock.acquire()
        # Extra projects are marked busy for the job's whole lifetime (e.g. merge sources),
        # so a render or edit cannot change files that the job is still reading.
        owned_ids = [pid for pid in dict.fromkeys([project_id, *also_project_ids]) if pid]
        try:
            with self._jobs_lock:
                for pid in owned_ids:
                    if pid in self.active_project_jobs:
                        raise ProjectBusyError(self._project_busy_message(pid))
                self.jobs[job_id] = {"job_id": job_id, "label": label, "status": "queued", "progress": 0, "message": "W kolejce…", "result": None, "created": time.time(), "kind": job_type}
                if job_type == "render":
                    self.active_render_jobs.add(job_id)
                for pid in owned_ids:
                    self.active_project_jobs[pid] = job_id
        finally:
            if project_lock:
                project_lock.release()

        def set_phase(phase: str) -> None:
            with self._jobs_lock:
                self.jobs[job_id]["phase"] = phase

        def update(done: int, total: int, message: str) -> None:
            with self._jobs_lock:
                job = self.jobs[job_id]
                job["progress"] = max(0, min(100, int(done * 100 / total))) if total else 0
                job["message"] = str(message)[:500]
                job["completed"] = max(0, int(done))
                job["total"] = max(0, int(total))

        update.set_phase = set_phase  # type: ignore[attr-defined]

        def worker() -> None:
            with self._jobs_lock:
                self.jobs[job_id]["status"] = "running"
                self.jobs[job_id]["message"] = label
            try:
                result = action(update)
            except Exception as exc:
                safe_error = self._friendly_error(exc)
                with self._jobs_lock:
                    job = self.jobs[job_id]
                    job.update({"status": "error", "message": safe_error, "error": safe_error})
            else:
                try:
                    done_message = completion_message(result) if completion_message else "Gotowe."
                except Exception:
                    done_message = "Gotowe."
                with self._jobs_lock:
                    self.jobs[job_id].update({"status": "done", "message": str(done_message)[:500], "progress": 100, "result": result})
            finally:
                with self._jobs_lock:
                    self.active_render_jobs.discard(job_id)
                    for pid in owned_ids:
                        if self.active_project_jobs.get(pid) == job_id:
                            self.active_project_jobs.pop(pid, None)

        threading.Thread(target=worker, name=f"creator-{label[:20]}", daemon=True).start()
        return job_id

    def job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            if job_id not in self.jobs:
                raise ValueError("Nie znaleziono zadania.")
            return dict(self.jobs[job_id])

    def create_project(self, payload: dict[str, Any]) -> tuple[str, str]:
        source = payload.get("source_dir")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Wybierz folder ze zdjęciami.")
        source_path = Path(source).expanduser().resolve(strict=True)
        if not source_path.is_dir():
            raise ValueError("Wybrany folder ze zdjęciami nie istnieje.")
        legacy_form = "project_name" not in payload
        name = payload.get("project_name") if not legacy_form else payload.get("title")
        name = name or source_path.name or "Nowy film"
        if not isinstance(name, str) or len(name) > 120:
            raise ValueError("Nazwa projektu jest za długa.")
        base = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip(), flags=re.ASCII).strip("._-") or "film"
        base = base[:70]
        project_id = base
        counter = 2
        while (self.project_root / project_id).exists():
            project_id = f"{base}-{counter}"
            counter += 1
        project_dir = self.project_root / project_id
        project_dir.mkdir(parents=True, exist_ok=False)
        initial = dict(payload)
        if legacy_form:
            initial["project_name"] = name.strip()
            initial["title"] = payload.get("subtitle", "") or ""
            initial["subtitle"] = ""
        else:
            initial["project_name"] = name.strip()
        initial["source_dir"] = str(source_path)
        initial["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        state = _clean_state(
            initial, base={"landscape_fit": self._default_landscape_fit()},
            voice_ids=self._tts_voice_ids(),
        )
        self._save_state(project_dir, state)

        def scan(update: Callable[[int, int, str], None]) -> dict[str, Any]:
            from .project_scan import scan_project
            manifest = scan_project(
                source_path, project_id, project_dir=project_dir,
                progress_callback=update,
            )
            if "ai_include_videos" not in payload:
                state["ai_include_videos"] = any(
                    isinstance(item, dict) and item.get("media_type") == "video"
                    for item in manifest.get("photos", [])
                )
            self._save_state(project_dir, state)
            locations_summary = self._run_locations_refresh(project_dir, update)
            return {"photo_count": manifest["summary"]["photo_count"], "project_id": project_id,
                    "locations": locations_summary}

        return project_id, self._start_job("Skanuję zdjęcia i tworzę podglądy…", scan, project_id=project_id)

    def duplicate_project(self, project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Clone a project's analysis and plan into a new project, without re-scanning or re-running AI."""
        source_slug = safe_project_id(project_id)
        raw_name = payload.get("new_name", payload.get("target_project_id"))
        if raw_name is None or (isinstance(raw_name, str) and not raw_name.strip()):
            raw_name = f"{source_slug}-kopia"
        if not isinstance(raw_name, str):
            raise ValueError("Nazwa nowego projektu musi być tekstem.")
        name = raw_name.strip()
        if len(name) > 120:
            raise ValueError("Nazwa projektu jest za długa.")
        if re.search(r"[\\/\x00]|\.\.", name):
            raise ValueError("Nazwa projektu nie może zawierać ukośników, odwrotnych ukośników ani „..”.")
        target_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name, flags=re.ASCII).strip("._-")[:70]
        if not target_slug:
            raise ValueError("Nazwa projektu musi zawierać co najmniej jedną literę lub cyfrę (ASCII).")
        target_slug = safe_project_id(target_slug)
        if target_slug == source_slug:
            raise ProjectExistsError("Projekt o tej nazwie już istnieje. Wybierz inną nazwę.")
        with self._project_lock(source_slug):
            self._assert_project_idle(source_slug)
            if not (self.project_root / source_slug).exists():
                raise ValueError("Nie znaleziono projektu do skopiowania.")
            source = self._project_dir(source_slug)
            source_manifest = self._manifest(source)
            target = self.project_root / target_slug
            if target.exists() or target.is_symlink():
                raise ProjectExistsError("Projekt o tej nazwie już istnieje. Wybierz inną nazwę.")
            try:
                target.mkdir(exist_ok=False)
            except FileExistsError as exc:
                raise ProjectExistsError("Projekt o tej nazwie już istnieje. Wybierz inną nazwę.") from exc
            try:
                self._copy_project_files(source, target, source_manifest, target_slug)
                state = self._state(target)
                state["project_name"] = name
                state["created_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                self._save_state(target, state)
            except BaseException:
                try:
                    shutil.rmtree(target, onerror=_rmtree_readonly_retry)
                except OSError:
                    pass
                raise
        return {"project_id": target_slug, "source_project_id": source_slug, "title": state.get("title") or name, "project_name": name}

    def _copy_project_files(self, source: Path, target: Path, manifest: dict[str, Any], target_slug: str) -> None:
        for filename in PROJECT_DUPLICATE_FILES:
            if filename == "manifest.json":
                continue  # written last, with the new project_id
            path = source / filename
            if _is_link_or_junction(path) or not path.is_file():
                continue
            shutil.copy2(path, target / filename)
        source_previews = source / "previews"
        if source_previews.is_dir() and not _is_link_or_junction(source_previews):
            (target / "previews").mkdir()
            for entry in source_previews.iterdir():
                if _is_link_or_junction(entry) or not entry.is_file() or entry.suffix.casefold() != ".jpg":
                    continue
                shutil.copy2(entry, target / "previews" / entry.name)
        # manifest.json keeps source_root (the user's photo folder); only the project_id changes.
        duplicated_manifest = dict(manifest)
        duplicated_manifest["project_id"] = target_slug
        _atomic_write_json(target / "manifest.json", duplicated_manifest)

    def _facts_path(self, folder: Path) -> Path | None:
        notes = folder / "user_notes.txt"
        return notes if notes.is_file() and notes.read_text(encoding="utf-8").strip() else None

    def start_ai_job(self, project_id: str, action: str, payload: dict[str, Any]) -> str:
        folder = self._project_dir(project_id)
        state = self._state(folder)
        if action == "prepare":
            def do_prepare(update):
                import io
                from .ai.pipeline import run_concepts, run_describe
                output = io.StringIO()
                self._ensure_translated_place_names(folder)
                location_context = self._ai_location_context(folder)
                set_phase = getattr(update, "set_phase", lambda _phase: None)
                set_phase("describe")
                described = run_describe(
                    project_id, project_dir=folder, config_path=self.config_path,
                    execute=True, stream=output, progress_callback=update,
                    include_videos=state.get("ai_include_videos", False),
                )
                completed = int(described.get("completed_count", 0))
                total = completed + int(described.get("skipped_count", 0))
                if total:
                    update(completed, total, f"Analiza zdjęć: zapisano {completed} z {total}; przygotowuję pomysły.")
                if described.get("skipped_count", 0):
                    remaining = int(described["skipped_count"])
                    raise RuntimeError(f"Analiza nie ukończyła {remaining} zdjęć. Wznów ją, aby dokończyć opisy przed pomysłami.")
                set_phase("concepts")
                update(total or 1, total or 1, "Analiza zdjęć gotowa. Przygotowuję trzy pomysły na opowieść…")
                concepts_path = folder / "story_concepts.json"
                if concepts_path.is_file():
                    concepts_doc = self._read_json(concepts_path, "pomysłów na opowieść")
                else:
                    run_concepts(
                        project_id, facts_path=self._facts_path(folder), config_path=self.config_path,
                        project_dir=folder, ordering_mode=state.get("ordering_mode", "auto"),
                        focus_person=state.get("focus_person"), narrator_mode=state.get("narrator_mode", "auto"),
                        participants=state.get("credit_people", ""), execute=True, stream=io.StringIO(),
                        location_context=location_context,
                    )
                    concepts_doc = self._read_json(concepts_path, "pomysłów na opowieść")
                return {"concepts": concepts_doc, "completed_count": completed, "total_count": total}
            return self._start_job("Analizuję zdjęcia, a potem przygotuję pomysły…", do_prepare, project_id=project_id, job_type="prepare")
        if action == "describe":
            def do_describe(update):
                from .ai.pipeline import run_describe
                output = io.StringIO()
                result = run_describe(
                    project_id, project_dir=folder, config_path=self.config_path,
                    execute=True, stream=output,
                    progress_callback=update,
                    include_videos=state.get("ai_include_videos", False),
                )
                return {"completed_count": result.get("completed_count", 0), "log": output.getvalue()[-1000:]}
            return self._start_job("Opisuję wybrane zdjęcia…", do_describe, project_id=project_id, job_type="describe")
        if action == "concepts":
            def do_concepts(_update):
                from .ai.pipeline import run_concepts
                self._ensure_translated_place_names(folder)
                result = run_concepts(
                    project_id, facts_path=self._facts_path(folder), config_path=self.config_path,
                    project_dir=folder, ordering_mode=payload.get("ordering_mode", state.get("ordering_mode", "auto")),
                    focus_person=payload.get("focus_person", state.get("focus_person")),
                    narrator_mode=payload.get("narrator_mode", state.get("narrator_mode", "auto")),
                    participants=payload.get("participants", state.get("credit_people", "")),
                    answers=payload.get("answers", state.get("answers", "")),
                    story_style=payload.get("story_style", state.get("story_style", DEFAULT_STORY_STYLE)),
                    execute=True, force=bool(payload.get("force")), stream=io.StringIO(),
                    location_context=self._ai_location_context(folder),
                )
                return json.loads((folder / "story_concepts.json").read_text(encoding="utf-8"))
            return self._start_job("Przygotowuję trzy różne pomysły…", do_concepts, project_id=project_id, job_type="concepts")
        if action == "storyboard":
            def do_storyboard(update):
                feedback = payload.get("feedback")
                if isinstance(feedback, str) and feedback.strip():
                    storyboard_path = folder / "storyboard.json"
                    requested_ids = payload.get("photo_ids")
                    if isinstance(requested_ids, list) and all(isinstance(photo_id, str) for photo_id in requested_ids):
                        known_ids = {photo["photo_id"] for photo in self._manifest(folder)["photos"]}
                        active_ids = list(dict.fromkeys(photo_id for photo_id in requested_ids if photo_id in known_ids))
                    else:
                        try:
                            current_storyboard = self._read_json(storyboard_path, "scenariusza")
                            current_scenes = current_storyboard.get("scenes", []) if isinstance(current_storyboard, dict) else []
                            active_ids = list(dict.fromkeys(
                                scene.get("photo_id") for scene in current_scenes
                                if isinstance(scene, dict) and scene.get("scene_type", "photo") != "title_card" and isinstance(scene.get("photo_id"), str)
                            ))
                        except (OSError, ValueError, json.JSONDecodeError):
                            active_ids = []
                    described_ids: set[str] = set()
                    notes_path = folder / "vision_notes.json"
                    if notes_path.is_file() and not notes_path.is_symlink():
                        try:
                            notes_doc = self._read_json(notes_path, "opisów zdjęć")
                            notes_items = notes_doc.get("photos", []) if isinstance(notes_doc, dict) else []
                            described_ids = {
                                item.get("photo_id") for item in notes_items
                                if isinstance(item, dict) and isinstance(item.get("photo_id"), str)
                                and isinstance(item.get("vision_notes"), str) and item["vision_notes"].strip()
                            } if isinstance(notes_items, list) else set()
                        except (OSError, ValueError, json.JSONDecodeError):
                            described_ids = set()
                    media_by_id = {item.get("photo_id"): item for item in self._manifest(folder)["photos"] if isinstance(item, dict)}
                    missing_ids = [
                        photo_id for photo_id in active_ids if photo_id not in described_ids
                        and (state.get("ai_include_videos", False) or media_by_id.get(photo_id, {}).get("media_type", "photo") != "video")
                    ]
                    if missing_ids:
                        from .ai.pipeline import run_describe
                        update(0, len(missing_ids), f"Opisuję {len(missing_ids)} nowych zdjęć przed poprawą scenariusza…")
                        run_describe(
                            project_id, project_dir=folder, config_path=self.config_path,
                            photo_ids=missing_ids, execute=True, stream=io.StringIO(),
                            progress_callback=update, include_videos=state.get("ai_include_videos", False),
                        )
                        update(len(missing_ids), len(missing_ids), "Nowe zdjęcia opisane; poprawiam scenariusz…")
                include_videos = state.get("ai_include_videos", False)
                if include_videos:
                    manifest_photos = self._manifest(folder).get("photos", [])
                    video_ids = [
                        item.get("photo_id") for item in manifest_photos
                        if isinstance(item, dict) and item.get("media_type") == "video"
                        and isinstance(item.get("photo_id"), str)
                    ]
                    if video_ids:
                        video_described_ids: set[str] = set()
                        notes_path = folder / "vision_notes.json"
                        if notes_path.is_file() and not notes_path.is_symlink():
                            try:
                                notes_doc = self._read_json(notes_path, "opisów zdjęć")
                                notes_items = (
                                    notes_doc.get("photos", [])
                                    if isinstance(notes_doc, dict) and notes_doc.get("schema_version") == "vision-notes-v1"
                                    else []
                                )
                                video_described_ids = {
                                    item.get("photo_id") for item in notes_items
                                    if isinstance(item, dict) and isinstance(item.get("photo_id"), str)
                                    and isinstance(item.get("vision_notes"), str) and item["vision_notes"].strip()
                                } if isinstance(notes_items, list) else set()
                            except (OSError, ValueError, json.JSONDecodeError):
                                video_described_ids = set()
                        missing_video_ids = [photo_id for photo_id in video_ids if photo_id not in video_described_ids]
                        if missing_video_ids:
                            from .ai.pipeline import run_describe
                            update(0, len(missing_video_ids), f"Opisuję {len(missing_video_ids)} klipów bez analizy wizualnej…")
                            run_describe(
                                project_id, project_dir=folder, config_path=self.config_path,
                                photo_ids=missing_video_ids, include_videos=True, execute=True,
                                stream=io.StringIO(), progress_callback=update,
                            )
                prior_flag_scenes: list[dict[str, Any]] = []
                prior_storyboard_snapshot: dict[str, Any] | None = None
                try:
                    prior_storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
                    prior_storyboard_snapshot = copy.deepcopy(prior_storyboard)
                    prior_flag_scenes = [scene for scene in prior_storyboard.get("scenes", []) if isinstance(scene, dict)]
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
                from .ai.pipeline import run_storyboard
                from .ai.place_facts import facts_wanted
                story_style_value = payload.get("story_style", state.get("story_style", DEFAULT_STORY_STYLE))
                auto_place_facts = _auto_place_facts_choice(payload, state)
                skip_auto_facts = story_style_value == "documentary" and not auto_place_facts
                wants_facts = (self._gps_enabled(folder) and facts_wanted(story_style_value, payload.get("feedback"))
                               and not skip_auto_facts)
                self._ensure_translated_place_names(folder)
                if wants_facts:
                    self._prepare_place_facts(folder, update)
                location_context = self._ai_location_context(
                    folder, facts=wants_facts, auto_place_facts=auto_place_facts,
                )
                update(0, 1, "Przygotowuję poprawę storyboardu…" if payload.get("feedback") else "Przygotowuję storyboard…")
                result = run_storyboard(
                    project_id, facts_path=self._facts_path(folder), config_path=self.config_path,
                    project_dir=folder, concept=payload.get("concept"), answers=payload.get("answers"),
                    feedback=payload.get("feedback"), pace=payload.get("pace", state.get("pace")),
                    ordering_mode=payload.get("ordering_mode", state.get("ordering_mode", "auto")),
                    focus_person=payload.get("focus_person", state.get("focus_person")),
                    narrator_mode=payload.get("narrator_mode", state.get("narrator_mode", "auto")),
                    participants=payload.get("participants", state.get("credit_people", "")),
                    narration_mode=payload.get("narration_mode", state.get("narration_mode", "subtitles")),
                    include_videos=state.get("ai_include_videos", False),
                    video_default_clip_s=self._video_default_clip_s(),
                    story_style=payload.get("story_style", state.get("story_style", DEFAULT_STORY_STYLE)),
                    min_scenes=payload.get("min_scenes", state.get("min_scenes", 15)),
                    max_scenes=payload.get("max_scenes", state.get("max_scenes", 35)),
                    execute=True, force=bool(payload.get("feedback") or payload.get("force")), stream=io.StringIO(),
                    progress_callback=update, location_context=location_context,
                )
                storyboard_doc = self._read_json(folder / "storyboard.json", "scenariusza")
                if isinstance(storyboard_doc.get("scenes"), list):
                    storyboard_doc["scenes"] = _restore_preserve_full_frame_flags(
                        [scene for scene in storyboard_doc["scenes"] if isinstance(scene, dict)], prior_flag_scenes,
                    )
                storyboard_doc["title"] = payload.get("title") or storyboard_doc.get("title") or state.get("title") or project_id
                concept_id = payload.get("concept")
                concepts_path = folder / "story_concepts.json"
                if concept_id is not None and concepts_path.is_file():
                    try:
                        concepts_doc = self._read_json(concepts_path, "pomysłów na opowieść")
                        concept = next((item for item in concepts_doc.get("concepts", []) if isinstance(item, dict) and item.get("id") == concept_id), None)
                        if concept and isinstance(concept.get("working_title"), str):
                            storyboard_doc["concept_title"] = concept["working_title"][:200]
                    except (OSError, ValueError, json.JSONDecodeError):
                        pass
                self.save_storyboard(project_id, storyboard_doc, preserve_plan_checks=True)
                feedback_text = payload.get("feedback")
                if isinstance(feedback_text, str) and feedback_text.strip() and prior_storyboard_snapshot is not None:
                    self._push_ai_snapshot(folder, prior_storyboard_snapshot, feedback_text.strip())
                response = {"scene_count": result.get("scene_count", 0)}
                if isinstance(result.get("visual_review"), dict):
                    response["visual_review"] = result["visual_review"]
                if isinstance(result.get("comment_warnings"), list):
                    response["comment_warnings"] = [str(item)[:240] for item in result["comment_warnings"][:5]]
                return response
            return self._start_job(
                "Przygotowuję storyboard…", do_storyboard,
                project_id=project_id, job_type="storyboard",
                completion_message=_storyboard_job_completion,
            )
        if action == "render":
            profile = payload.get("profile", "draft")
            if not isinstance(profile, str) or profile not in {"draft", "final"}:
                raise ValueError("Wybierz jedną z jakości filmu.")
            def do_render(update):
                self._write_project_render_files(folder, state)
                from .render import run_render
                result = run_render(
                    project_id, project_dir=folder,
                    config_path=folder / "creator_render_config.yaml",
                    tts_config_path=self.config_path,
                    profile=profile, music_path=state.get("music_path") or None,
                    include_intro=state.get("include_intro", True),
                    credits_path=folder / "credits.yaml" if state.get("include_credits", True) else None,
                    include_credits=state.get("include_credits", True),
                    include_outro=state.get("include_outro", True),
                    output_path=folder / _render_output_name(folder.name, profile, state.get("project_name")),
                    force=True, progress_callback=update,
                )
                path = Path(result["output"])
                self.last_rendered_outputs[project_id] = path.name
                self._write_text_atomic(folder / ".creator_last_output", path.name)
                return {"output_name": path.name, "size_bytes": path.stat().st_size, "duration_s": result["duration_s"]}
            return self._start_job("Przygotowuję render filmu…", do_render, project_id=project_id, job_type="render")


    def start_models_job(self) -> str:
        def list_models(_update):
            from .ai.pipeline import _CREATOR_DEFAULT_MODELS, filter_creator_models, run_list_models
            discovered = run_list_models(stream=__import__('io').StringIO())
            models = filter_creator_models(discovered)
            if not models:
                models = list(_CREATOR_DEFAULT_MODELS)
            serialize = lambda rows: [
                {"name": normalize_model_name(name), "display_name": display}
                for name, display, _inp, _out in rows
            ]
            return {"models": serialize(models), "tts_models": serialize(discovered)}
        return self._start_job("Pobieram listę modeli…", list_models)

    def start_dialog(self, mode: str) -> str:
        if mode not in {"folder", "music"}:
            raise ValueError("Nieznany rodzaj wyboru pliku.")
        def choose(_update):
            script = (
                "import tkinter as tk\nfrom tkinter import filedialog\n"
                "root=tk.Tk(); root.withdraw(); root.attributes('-topmost', True)\n"
                + ("p=filedialog.askdirectory()" if mode == "folder" else "p=filedialog.askopenfilename(filetypes=[('Muzyka','*.mp3 *.wav *.m4a *.aac *.flac'),('Wszystkie pliki','*.*')])")
                + "\nroot.destroy(); print(p)\n"
            )
            completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=180)
            chosen = completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else ""
            return {"path": chosen, "name": Path(chosen).name if chosen else ""}
        return self._start_job("Otwieram okno wyboru…", choose)

    # ----- Lossless merge of rendered parts ("Połącz filmy") -----

    MERGE_VARIANT_FILES = {"final": "output_final.mp4", "draft": "output_draft.mp4"}
    MERGE_VARIANT_LABELS = {"final": "pełna jakość", "draft": "szybki"}

    def _merged_root(self, *, create: bool) -> Path:
        if _is_link_or_junction(self.data_root):
            raise ValueError("Katalog danych nie może być linkiem symbolicznym.")
        root = self.data_root / "merged_movies"
        if _is_link_or_junction(root):
            raise ValueError("Katalog połączonych filmów nie może być linkiem symbolicznym.")
        if create:
            root.mkdir(parents=True, exist_ok=True)
        if root.exists() and not root.is_dir():
            raise ValueError("Katalog połączonych filmów jest nieprawidłowy.")
        return root

    def _merge_probe(self, path: Path) -> Any:
        """Return ffprobe metadata for a file, cached by (path, size, mtime)."""
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        with self._jobs_lock:
            cached = self._merge_probe_cache.get(key)
        if cached is not None:
            return cached
        _ffmpeg, ffprobe = _merge.require_ffmpeg_binaries()
        info = _merge.probe_video(path, ffprobe)
        with self._jobs_lock:
            if len(self._merge_probe_cache) > 256:
                self._merge_probe_cache.clear()
            self._merge_probe_cache[key] = info
        return info

    def _merge_project_names(self, slug: str, folder: Path) -> tuple[str, str]:
        """(project name, storyboard title). The name follows the project cards: saved project_name, else the id.

        Read the saved name without _state(), which would also load the TTS voice catalog. The state is
        nested under "state", and legacy files keep the name in "title" (same rule as _state()).
        """
        try:
            title = self._read_json(folder / "storyboard.json", "scenariusza").get("title")
        except (ValueError, OSError, json.JSONDecodeError):
            title = None
        try:
            raw = self._read_json(folder / "creator_state.json", "stanu projektu").get("state")
        except (ValueError, OSError, json.JSONDecodeError):
            raw = None
        raw = raw if isinstance(raw, dict) else {}
        name = raw.get("project_name") if "project_name" in raw else raw.get("title")
        name = name.strip() if isinstance(name, str) else ""
        return name or slug, str(title or name or slug)

    def _merge_source(self, project_id: Any, variant: Any) -> dict[str, Any]:
        if not isinstance(project_id, str) or not isinstance(variant, str) or variant not in self.MERGE_VARIANT_FILES:
            raise ValueError("Nieprawidłowa pozycja w kolejce. Wybierz film z listy.")
        slug = safe_project_id(project_id)
        try:
            folder = self._project_dir(slug)
        except OSError as exc:
            raise ValueError("Nie znaleziono projektu tego filmu.") from exc
        path = self._profile_output_file(folder, variant) or folder / self.MERGE_VARIANT_FILES[variant]
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Projekt „{slug}” nie ma już wyrenderowanego filmu w jakości {self.MERGE_VARIANT_LABELS[variant]}. "
                "Wyrenderuj go ponownie albo usuń z kolejki."
            )
        project_name, project_title = self._merge_project_names(slug, folder)
        return {"project_id": slug, "variant": variant, "path": path, "title": project_title, "project_name": project_name}

    def merge_sources(self) -> dict[str, Any]:
        ffmpeg_ok = True
        try:
            _merge.require_ffmpeg_binaries()
        except _merge.MergeError:
            ffmpeg_ok = False
        sources: list[dict[str, Any]] = []
        warnings: list[str] = []
        if self.project_root.is_dir() and not _is_link_or_junction(self.project_root):
            for folder in self.project_root.iterdir():
                try:
                    if _is_link_or_junction(folder) or not folder.is_dir():
                        continue
                    slug = safe_project_id(folder.name)
                except ValueError:
                    continue
                project_activity: float | None = None
                for variant, filename in self.MERGE_VARIANT_FILES.items():
                    path = self._profile_output_file(folder, variant) or folder / filename
                    if path.is_symlink() or not path.is_file():
                        continue  # projects without a rendered MP4 are skipped silently
                    stat = path.stat()
                    if project_activity is None:
                        project_activity = _project_activity_at(folder).timestamp()
                    project_name, project_title = self._merge_project_names(slug, folder)
                    item: dict[str, Any] = {
                        "project_id": slug,
                        "project_name": project_name,
                        "project_title": project_title,
                        "variant": variant,
                        "variant_label": self.MERGE_VARIANT_LABELS[variant],
                        "size_mb": round(stat.st_size / (1024 * 1024), 1),
                        "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                        "resolution": None,
                        "duration_s": None,
                        "video_codec": None,
                        "fps": None,
                        "has_audio": None,
                        "error": None,
                    }
                    if ffmpeg_ok:
                        try:
                            info = self._merge_probe(path)
                            item.update({
                                "resolution": f"{info.height}p",
                                "width": info.width,
                                "height": info.height,
                                "duration_s": round(info.duration_s, 2),
                                "video_codec": info.codec,
                                "fps": round(info.fps, 3),
                                "has_audio": info.audio is not None,
                            })
                        except (OSError, ValueError) as exc:
                            item["error"] = str(exc)[:300]
                    # Newest rendered file first; ties by project activity, then name, id and variant.
                    sort_key = (-stat.st_mtime_ns, -(project_activity or 0.0), project_name.casefold(), slug, variant)
                    sources.append((sort_key, item))
        sources = [item for _key, item in sorted(sources, key=lambda pair: pair[0])]
        if not ffmpeg_ok:
            warnings.append("Nie znaleziono ffmpeg/ffprobe w PATH — nie można odczytać parametrów filmów ani je połączyć.")

        merged: list[dict[str, Any]] = []
        root = self._merged_root(create=False)
        if root.is_dir():
            for path in root.iterdir():
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    filename = _merge.validate_merged_filename(path.name)
                except ValueError:
                    continue
                stat = path.stat()
                entry: dict[str, Any] = {
                    "file_name": filename,
                    "title": filename[:-4],
                    "size_mb": round(stat.st_size / (1024 * 1024), 1),
                    "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(timespec="seconds"),
                    "resolution": None,
                    "duration_s": None,
                }
                if ffmpeg_ok:
                    try:
                        info = self._merge_probe(path)
                        entry["resolution"] = f"{info.height}p"
                        entry["duration_s"] = round(info.duration_s, 2)
                    except (OSError, ValueError):
                        pass
                merged.append(((-stat.st_mtime_ns, filename), entry))
        merged = [entry for _key, entry in sorted(merged, key=lambda pair: pair[0])]
        return {"sources": sources, "merged": merged, "ffmpeg_available": ffmpeg_ok, "warnings": warnings,
                "variants": {key: label for key, label in self.MERGE_VARIANT_LABELS.items()}}

    def start_merge(self, payload: dict[str, Any]) -> str:
        raw_sources = payload.get("sources")
        if not isinstance(raw_sources, list) or len(raw_sources) < _merge.MIN_PARTS:
            raise ValueError("Dodaj co najmniej 2 filmy do kolejki.")
        if len(raw_sources) > _merge.MAX_PARTS:
            raise ValueError(f"Można połączyć najwyżej {_merge.MAX_PARTS} części naraz.")
        sources = []
        for item in raw_sources:
            if not isinstance(item, dict):
                raise ValueError("Nieprawidłowa pozycja w kolejce. Wybierz film z listy.")
            sources.append(self._merge_source(item.get("project_id"), item.get("variant")))
        stem = _merge.safe_output_stem(payload.get("output_name"))
        target = self._merged_root(create=True) / f"{stem}.mp4"
        if target.exists() or target.is_symlink():
            raise ValueError(f"Plik `{target.name}` już istnieje. Wybierz inną nazwę lub usuń poprzedni.")
        source_ids = [source["project_id"] for source in sources]

        def do_merge(update):
            total = len(sources)
            parts = []
            for index, source in enumerate(sources, start=1):
                update(index - 1, total + 1, f"Sprawdzam część {index} z {total}…")
                fresh = self._merge_source(source["project_id"], source["variant"])
                info = _merge.probe_video(fresh["path"], _merge.require_ffmpeg_binaries()[1])
                label = f"Część {index} ({fresh['project_id']} · {self.MERGE_VARIANT_LABELS[fresh['variant']]})"
                parts.append((label, info))
            update(total, total + 1, "Łączę filmy bez ponownego kodowania…")
            ffmpeg, ffprobe = _merge.require_ffmpeg_binaries()
            result = _merge.merge_videos(parts, target, ffmpeg=ffmpeg, ffprobe=ffprobe)
            return {
                "output_name": result.output_path.name,
                "size_mb": round(result.size_bytes / (1024 * 1024), 1),
                "duration_s": round(result.duration_s, 2),
                "part_count": result.part_count,
            }

        return self._start_job(
            "Łączę filmy bez ponownego kodowania…", do_merge,
            job_type="merge", also_project_ids=source_ids,
            completion_message=lambda res: f"Połączono {res['part_count']} części: {res['output_name']}.",
        )

    def merge_source_preview(self, project_id: Any, variant: Any) -> Path:
        """Path of a rendered MP4 for the in-page preview (read-only; validated like merge sources)."""
        return self._merge_source(project_id, variant)["path"]

    def _merged_file(self, name: Any) -> Path:
        filename = _merge.validate_merged_filename(name)
        root = self._merged_root(create=False)
        if not root.is_dir():
            raise ValueError("Nie znaleziono połączonego filmu.")
        path = root / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("Nie znaleziono połączonego filmu.")
        if path.resolve(strict=True).parent != root.resolve(strict=True):
            raise ValueError("Nieprawidłowa ścieżka filmu.")
        return path

    def open_merged_video(self, name: Any) -> None:
        resolved = self._merged_file(name).resolve(strict=True)
        if sys.platform == "win32":
            os.startfile(str(resolved))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def merged_download(self, name: Any) -> tuple[Path, str]:
        path = self._merged_file(name)
        return path, path.name

    def delete_merged_video(self, name: Any) -> None:
        path = self._merged_file(name)
        path.unlink()

    def download_video(self, project_id: str, preferred_profile: str | None = None) -> tuple[Path, str]:
        if preferred_profile is not None and preferred_profile not in {"draft", "final"}:
            raise ValueError("Wybierz jedną z jakości filmu.")
        folder = self._project_dir(project_id)
        output_name = self._project_output(project_id, preferred_profile)
        if not output_name:
            raise ValueError("Nie znaleziono wyrenderowanego filmu w projekcie.")
        output = folder / output_name
        if output.is_symlink() or not output.is_file():
            raise ValueError("Nie znaleziono bezpiecznego pliku filmu.")
        # The download name is the deterministic `<nazwa projektu>_<profil>.mp4`, even for legacy files.
        profile = "final" if output_name.endswith("final.mp4") else "draft"
        return output, _render_output_name(project_id, profile, self._output_title(folder))

    def _output_title(self, folder: Path) -> str:
        try:
            title = self._state(folder).get("project_name")
        except (OSError, ValueError):
            title = None
        return title if isinstance(title, str) and title.strip() else folder.name

    def _profile_output_file(self, folder: Path, profile: str) -> Path | None:
        for name in _render_output_candidates(folder.name, profile, self._output_title(folder)):
            path = folder / name
            if path.is_file() and not path.is_symlink():
                return path
        return None

    def _render_config_for(self, folder: Path, state: dict[str, Any] | None = None) -> Any:
        from .render import RenderConfig, load_render_config
        project_config = folder / "creator_render_config.yaml"
        try:
            config, _profiles, _config_dir = load_render_config(project_config if project_config.is_file() else self.config_path)
        except Exception:
            config = RenderConfig()
        state = state if state is not None else self._state(folder)
        return dataclass_replace(config, narration_mode=state.get("narration_mode", "subtitles"))

    def _default_scene_duration_s(self, folder: Path, caption: Any) -> float:
        config = self._render_config_for(folder)
        has_caption = isinstance(caption, str) and bool(caption.strip())
        return config.default_photo_duration_s if has_caption else config.default_empty_scene_duration_s

    @staticmethod
    def _scene_min_reading_s(scene: dict[str, Any], timing: Any) -> float | None:
        """Reading time a caption needs on screen. Always reported for captioned photos, whatever
        the narration mode, so the UI can show or hide it immediately when the mode changes."""
        from .render import subtitle_min_reading_s
        caption = scene.get("caption") if isinstance(scene.get("caption"), str) else ""
        if scene.get("scene_type", "photo") != "photo" or not caption.strip():
            return None
        return subtitle_min_reading_s(caption, timing)

    def _render_tests(self, folder: Path, storyboard: Any, timing: Any) -> list[dict[str, Any]]:
        from .render import effective_scene_duration_s
        root = folder / RENDER_TEST_DIR
        if root.is_symlink() or not root.is_dir():
            return []
        scenes = [scene for scene in storyboard.get("scenes", []) if isinstance(scene, dict)] if isinstance(storyboard, dict) else []
        items: list[dict[str, Any]] = []
        try:
            entries = list(root.iterdir())
        except OSError:
            return []
        for path in entries:
            match = RENDER_TEST_NAME_RE.fullmatch(path.name)
            if not match or path.is_symlink() or not path.is_file():
                continue
            start, end = int(match.group(1)), int(match.group(2))
            duration = 0.0
            for scene in scenes[start - 1:end]:
                caption = scene.get("caption") if isinstance(scene.get("caption"), str) else ""
                try:
                    scene_duration = float(scene.get("duration_s") or 0)
                except (TypeError, ValueError):
                    scene_duration = 0.0
                duration += effective_scene_duration_s(scene.get("scene_type", "photo"), caption, scene_duration, timing)
            items.append({
                "name": path.name,
                "profile": match.group(3),
                "scene_start": start,
                "scene_end": end,
                "size_bytes": path.stat().st_size,
                "duration_s": round(duration, 1),
                "url": f"/api/project/{folder.name}/render-tests/{path.name}",
            })
        return sorted(items, key=lambda item: (item["scene_start"], item["profile"]))

    def _remux_output_path(self, folder: Path, profile: str, state: dict[str, Any]) -> Path:
        """The deterministic MP4 that full renders write; the fast remux only works on this file."""
        return folder / _render_output_name(folder.name, profile, state.get("project_name"))

    def _remux_status_for(self, folder: Path, state: dict[str, Any], profile: str) -> tuple[bool, str]:
        from .render import RenderError
        from .voiceover_remux import remux_status
        config_path = folder / "creator_render_config.yaml"
        try:
            return remux_status(
                project_dir=folder,
                output_file=self._remux_output_path(folder, profile, state),
                profile_name=profile,
                config_path=config_path if config_path.is_file() else self.config_path,
                config=self._render_config_for(folder, state),
                include_intro=state.get("include_intro", True),
                include_credits=state.get("include_credits", True),
                include_outro=state.get("include_outro", True),
                narration_mode=state.get("narration_mode", "subtitles"),
            )
        except (RenderError, OSError, ValueError, KeyError, TypeError) as exc:
            return False, f"Szybka podmiana lektora jest niedostępna: {exc}"

    def _remux_summary(self, folder: Path, state: dict[str, Any]) -> dict[str, Any]:
        ready: dict[str, bool] = {}
        reason: dict[str, str] = {}
        for profile in RENDER_PROFILES:
            ready[profile], reason[profile] = self._remux_status_for(folder, state, profile)
        return {"voiceover_remux_ready": ready, "voiceover_remux_reason": reason}

    def start_voiceover_remux(self, project_id: str, payload: dict[str, Any]) -> str:
        """Swap only the narration of the finished MP4 for this profile (no video re-encode)."""
        profile = payload.get("profile", "draft")
        if not isinstance(profile, str) or profile not in RENDER_PROFILES:
            raise ValueError("Wybierz jedną z jakości filmu.")
        folder = self._project_dir(project_id)
        state = self._state(folder)
        ready, reason = self._remux_status_for(folder, state, profile)
        if not ready:
            raise ValueError(reason)
        output = self._remux_output_path(folder, profile, state)
        music_path = state.get("music_path") or None

        def do_remux(update):
            from .voiceover_remux import remux_voiceover_audio
            self._write_project_render_files(folder, state)
            result = remux_voiceover_audio(
                project_dir=folder,
                output_file=output,
                profile_name=profile,
                config_path=folder / "creator_render_config.yaml",
                tts_config_path=self.config_path,
                music_path=music_path,
                include_intro=state.get("include_intro", True),
                include_credits=state.get("include_credits", True),
                include_outro=state.get("include_outro", True),
                progress_callback=lambda done, total, message: update(done, total, message),
                output_stream=io.StringIO(),
                tts_backend=getattr(self, "tts_backend", None),
            )
            self.last_rendered_outputs[project_id] = output.name
            self._write_text_atomic(folder / ".creator_last_output", output.name)
            return result
        return self._start_job(
            "Podmieniam lektora w gotowym filmie (bez renderu wideo)…", do_remux,
            project_id=project_id, job_type="render",
        )

    def scene_tts_preview(self, project_id: str, payload: dict[str, Any]) -> bytes:
        """Audition or re-record the narration of ONE scene. At most one TTS request per call.

        Text comes from `caption` when given (the UI's unsaved edit), otherwise from the
        storyboard scene at `scene_index`, which must be a photo scene with a caption.
        """
        from .tts import is_spoken_scene, prepare_tts_clip, project_cache_dir
        folder = self._project_dir(project_id)
        force_refresh = payload.get("force_refresh", False)
        if not isinstance(force_refresh, bool):
            raise ValueError("Parametr force_refresh musi być wartością logiczną.")
        caption = payload.get("caption")
        if caption is not None:
            if not isinstance(caption, str) or not caption.strip():
                raise ValueError("Podpis sceny jest pusty — lektor nie ma czego przeczytać.")
            text = caption.strip()[:600]
        else:
            index = payload.get("scene_index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("Podaj numer sceny albo podpis, który ma zostać odtworzony.")
            storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
            scenes = storyboard.get("scenes") if isinstance(storyboard, dict) else None
            if not isinstance(scenes, list) or not 1 <= index <= len(scenes):
                raise ValueError("Nie ma takiej sceny w scenariuszu.")
            scene = scenes[index - 1]
            if not isinstance(scene, dict) or not is_spoken_scene(scene):
                raise ValueError("Ta scena nie ma podpisu, więc lektor nie ma czego przeczytać.")
            text = scene["caption"].strip()
        catalog = self._tts_voice_catalog()
        voice_id = payload.get("voice_id") or self._tts_default_voice_id()
        speed = payload.get("voice_speed", payload.get("speed", "normal"))
        if not isinstance(voice_id, str) or voice_id not in catalog or speed not in {"slow", "normal", "fast"}:
            raise ValueError("Wybierz prawidłowy głos i tempo lektora.")
        self._assert_project_idle(project_id)
        clip = prepare_tts_clip(
            text,
            cache_dir=project_cache_dir(folder),
            voice_id=voice_id,
            speed=speed,
            config_path=self.config_path,
            backend=getattr(self, "tts_backend", None),
            force_refresh=force_refresh,
        )
        return clip.path.read_bytes()

    def start_render_test(self, project_id: str, payload: dict[str, Any]) -> str:
        from .render import select_preview_scenes
        profile = payload.get("profile", "draft")
        if not isinstance(profile, str) or profile not in RENDER_PROFILES:
            raise ValueError("Wybierz jedną z jakości filmu.")
        start = payload.get("start_scene", 1)
        if isinstance(start, bool) or not isinstance(start, int):
            raise ValueError("Numer sceny musi być liczbą całkowitą.")
        folder = self._project_dir(project_id)
        state = self._state(folder)
        storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
        scenes = [scene for scene in storyboard.get("scenes", []) if isinstance(scene, dict)]
        if not scenes:
            raise ValueError("Najpierw utwórz scenariusz.")
        if not 1 <= start <= len(scenes):
            raise ValueError(f"Numer sceny musi mieścić się w zakresie 1–{len(scenes)}.")
        selected = select_preview_scenes(scenes, start, self._render_config_for(folder, state))
        end = start + len(selected) - 1
        name = f"test_s{start:03d}-{end:03d}_{profile}.mp4"

        def do_render_test(update):
            test_root = folder / RENDER_TEST_DIR
            if test_root.is_symlink():
                raise ValueError("Katalog testów nie może być linkiem symbolicznym.")
            test_root.mkdir(exist_ok=True)
            self._write_project_render_files(folder, state)
            from .render import run_render
            result = run_render(
                project_id, project_dir=folder,
                config_path=folder / "creator_render_config.yaml",
                tts_config_path=self.config_path,
                profile=profile, music_path=state.get("music_path") or None,
                include_intro=False, credits_path=None, include_credits=False, include_outro=False,
                output_path=test_root / name, preview_start_scene=start,
                force=True, progress_callback=update, stream=io.StringIO(),
            )
            return {
                "output_name": name, "scene_start": start, "scene_end": end,
                "size_bytes": Path(result["output"]).stat().st_size,
            }
        return self._start_job(
            f"Przygotowuję szybki test: sceny {start}–{end}…", do_render_test,
            project_id=project_id, job_type="render_test",
        )

    def render_test_path(self, project_id: str, name: str) -> Path:
        if not isinstance(name, str) or not RENDER_TEST_NAME_RE.fullmatch(name):
            raise ValueError("Nieprawidłowa nazwa testu.")
        folder = self._project_dir(project_id)
        root = folder / RENDER_TEST_DIR
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Nie znaleziono testu.")
        path = root / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != root.resolve():
            raise ValueError("Nie znaleziono testu.")
        return path

    def delete_render_test(self, project_id: str, name: str) -> dict[str, Any]:
        with self._project_lock(project_id):
            self._assert_project_idle(project_id)
            path = self.render_test_path(project_id, name)
            path.unlink()
        return {"deleted": name}

    def open_project_folder(self, project_id: str, preferred_profile: str | None = None) -> str | None:
        folder = self._project_dir(project_id)
        selected_output = self._project_output(project_id, preferred_profile)
        target = folder / selected_output if selected_output else None
        try:
            if target and sys.platform == "win32":
                subprocess.Popen(["explorer.exe", "/select,", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif target and sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                self.open_project_path(project_id)
        except (FileNotFoundError, OSError):
            # If selecting/opening the rendered file fails, show the project
            # directory itself instead of surfacing a stale output-path error.
            self.open_project_path(project_id)
        return selected_output

    def open_project_path(self, project_id: str, filename: str | None = None) -> None:
        folder = self._project_dir(project_id)
        target = folder if filename is None else folder / filename
        if filename is not None and (Path(filename).name != filename or not filename.endswith(".mp4")):
            raise ValueError("Nieprawidłowy plik filmu.")
        resolved = target.resolve(strict=True)
        if resolved != folder and resolved.parent != folder:
            raise ValueError("Nieprawidłowa ścieżka filmu.")
        if sys.platform == "win32":
            os.startfile(str(resolved))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _send_download_response(handler: BaseHTTPRequestHandler, download_path: Path, filename: str, *, inline: bool = False) -> None:
    quoted = filename.replace('"', "")
    handler.send_response(200)
    handler.send_header("Content-Type", "video/mp4")
    disposition = "inline" if inline else "attachment"
    handler.send_header("Content-Disposition", f'{disposition}; filename="{quoted}"; filename*=UTF-8\'\'{quote(filename)}')
    handler.send_header("Content-Length", str(download_path.stat().st_size))
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Referrer-Policy", "no-referrer")
    handler.end_headers()
    try:
        with download_path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                handler.wfile.write(chunk)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        # A browser may cancel a large download. The response has already
        # started, so do not try to append a JSON error body to the MP4 stream.
        return


def create_server(app: CreatorApp, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Kreator może nasłuchiwać wyłącznie na komputerze lokalnym.")
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        server_version = "TravelPhotoCreator/1.0"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:
            # Paths can contain local names; avoid logging requests and credentials.
            return

        def send_media_file(self, path: Path) -> None:
            size = path.stat().st_size
            range_header = self.headers.get("Range")
            start, end, status = 0, max(0, size - 1), 200
            if range_header and not (range_header.strip().lower().startswith("bytes=") and "," in range_header):
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip(), flags=re.IGNORECASE)
                if match is None or size == 0 or (not match.group(1) and not match.group(2)):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return
                left, right = match.groups()
                if not left:
                    suffix = int(right)
                    if suffix <= 0:
                        start = size
                    else:
                        start = max(0, size - suffix)
                    end = size - 1
                else:
                    start = int(left)
                    end = int(right) if right else size - 1
                    end = min(end, size - 1)
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    return
                status = 206
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if content_type == "application/octet-stream" and path.suffix.casefold() == ".3gp":
                content_type = "video/3gpp"
            length = max(0, end - start + 1) if size else 0
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                with path.open("rb") as handle:
                    handle.seek(start)
                    remaining = length
                    while remaining:
                        chunk = handle.read(min(128 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def send_bytes(self, status: int, data: bytes, content_type: str = "application/json; charset=utf-8", *, set_creator_cookie: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; media-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'")
            if set_creator_cookie:
                self.send_header("Set-Cookie", f"CreatorToken={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, status: int, payload: Any) -> None:
            self.send_bytes(status, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

        def body(self) -> dict[str, Any]:
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise ValueError("Nieprawidłowe żądanie.") from exc
            if length < 0 or length > 1024 * 1024:
                raise ValueError("Wysłane dane są za duże.")
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("Nieprawidłowe dane formularza.")
            return data

        def valid_host(self) -> bool:
            host_header = self.headers.get("Host", "")
            try:
                parsed = urlsplit("http://" + host_header)
                return parsed.hostname in {"localhost", "127.0.0.1", "::1"} and parsed.port == self.server.server_port
            except ValueError:
                return False

        def authorized(self) -> bool:
            supplied = self.headers.get("X-Creator-Token", "")
            origin = self.headers.get("Origin")
            same_origin = origin is None or (urlsplit(origin).scheme == "http" and urlsplit(origin).netloc.casefold() == self.headers.get("Host", "").casefold())
            cookie_token = ""
            try:
                cookies = SimpleCookie(self.headers.get("Cookie", ""))
                cookie_token = cookies.get("CreatorToken").value if cookies.get("CreatorToken") else ""
            except Exception:
                pass
            supplied = supplied or cookie_token
            return self.valid_host() and same_origin and secrets.compare_digest(supplied, token) and self.client_address[0] in {"127.0.0.1", "::1"}

        def do_GET(self) -> None:
            if not self.valid_host():
                self.json_response(421, {"error": "Otwórz Kreator pod lokalnym adresem podanym w oknie programu."})
                return
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            if path == "/" :
                self.send_bytes(200, render_page(token), "text/html; charset=utf-8", set_creator_cookie=True)
                return
            if not self.authorized():
                self.json_response(403, {"error": "Odśwież stronę Kreatora i spróbuj ponownie."})
                return
            try:
                if re.fullmatch(r"/api/merge/preview/[^/]+/[^/]+", path):
                    parts = path.split("/")
                    self.send_media_file(app.merge_source_preview(parts[4], parts[5]))
                    return
                if re.fullmatch(r"/api/merge/files/[^/]+/download", path):
                    download_path, filename = app.merged_download(path.split("/")[4])
                    _send_download_response(self, download_path, filename)
                    return
                if re.fullmatch(r"/api/project/[^/]+/render-tests/[^/]+", path):
                    _api, _project, project_id, _tests, name = path.strip("/").split("/")
                    _send_download_response(self, app.render_test_path(project_id, name), name, inline=True)
                    return
                if re.fullmatch(r"/api/projects/[^/]+/download", path):
                    project_id = path.split("/")[3]
                    profile_values = parse_qs(parsed.query).get("profile", ["draft"])
                    profile = profile_values[0]
                    download_path, filename = app.download_video(project_id, profile)
                    _send_download_response(self, download_path, filename)
                    return
                if path == "/api/projects":
                    result = {"projects": app.list_projects()}
                elif path == "/api/merge/sources":
                    result = app.merge_sources()
                elif path.startswith("/api/jobs/"):
                    result = app.job(path.rsplit("/", 1)[1])
                elif re.fullmatch(r"/api/projects/[^/]+/locations", path):
                    result = app.locations_document(path.split("/")[3])
                elif path == "/api/settings":
                    result = app.settings()
                elif path == "/api/vision/status":
                    result = app.vision_status()
                elif re.fullmatch(r"/api/project/[^/]+", path):
                    project_id = path.split("/")[3]
                    result = app.project(project_id)
                elif re.fullmatch(r"/api/project/[^/]+/storyboard-preview", path):
                    project_id = path.split("/")[3]
                    self.send_bytes(200, app.storyboard_preview(project_id).encode("utf-8"), "text/html; charset=utf-8")
                    return
                elif re.fullmatch(r"/api/projects/[^/]+/preview/[0-9a-f]{12}", path):
                    _api, _projects, project_id, _preview, photo_id = path.strip("/").split("/")
                    self.send_bytes(200, app.thumbnail(project_id, photo_id), "image/jpeg")
                    return
                elif re.fullmatch(r"/api/projects/[^/]+/original/[0-9a-f]{12}", path):
                    _api, _projects, project_id, _original, photo_id = path.strip("/").split("/")
                    original = app.original_media_path(project_id, photo_id)
                    _folder, manifest, _moments = app._project_photos(project_id)
                    media = next(item for item in manifest["photos"] if item.get("photo_id") == photo_id)
                    if media.get("media_type", "photo") == "video":
                        self.send_media_file(original)
                    else:
                        self.send_bytes(200, original.read_bytes(), mimetypes.guess_type(original.name)[0] or "application/octet-stream")
                    return
                elif re.fullmatch(r"/api/project/[^/]+/thumb/[0-9a-f]{12}", path):
                    _api, _project, project_id, _thumb, photo_id = path.strip("/").split("/")
                    self.send_bytes(200, app.thumbnail(project_id, photo_id), "image/jpeg")
                    return
                elif re.fullmatch(r"/api/project/[^/]+/alternatives/[0-9a-f]{12}", path):
                    _api, _project, project_id, _alt, photo_id = path.strip("/").split("/")
                    query_params = parse_qs(parsed.query, keep_blank_values=True)
                    query_values = query_params.get("query", [""])
                    include_used = query_params.get("include_used") == ["1"]
                    supplied_excludes = [] if include_used else query_params.get("exclude_ids")
                    if supplied_excludes is not None and len(supplied_excludes) > 1000:
                        raise ValueError("Za dużo identyfikatorów wykluczonych zdjęć.")
                    offset_values = query_params.get("offset_s", [])
                    if len(offset_values) > 1:
                        raise ValueError("Podaj jeden czas końca fragmentu.")
                    base_offset_s = None
                    if offset_values and offset_values[0].strip():
                        try:
                            base_offset_s = float(offset_values[0])
                        except ValueError:
                            raise ValueError("Nieprawidłowy czas końca fragmentu.") from None
                    alternatives = app.alternatives(
                        project_id, photo_id, query=query_values[0], exclude_ids=supplied_excludes,
                        base_offset_s=base_offset_s,
                    )
                    result = {"photos": alternatives["same_moment"], "similar_photos": alternatives["similar"], "matching_mode": alternatives["matching_mode"], "index_available": alternatives["index_available"]}
                elif re.fullmatch(r"/api/project/[^/]+/photos/search", path):
                    project_id = path.split("/")[3]
                    query_params = parse_qs(parsed.query, keep_blank_values=True)
                    query_values = query_params.get("query", [""])
                    media_values = query_params.get("media_type", ["all"])
                    if len(media_values) != 1 or media_values[0] not in {"all", "photo", "video"}:
                        raise ValueError("media_type musi mieć wartość all, photo albo video.")
                    include_used = query_params.get("include_used") == ["1"]
                    supplied_excludes = [] if include_used else query_params.get("exclude_ids")
                    if supplied_excludes is not None and len(supplied_excludes) > 1000:
                        raise ValueError("Za dużo identyfikatorów wykluczonych zdjęć.")
                    search = app.search_photos(
                        project_id, query_values[0], exclude_ids=supplied_excludes,
                        media_type=media_values[0],
                    )
                    result = {"photos": search["similar"], "matching_mode": search["matching_mode"], "index_available": search["index_available"]}
                elif re.fullmatch(r"/api/project/[^/]+/photos", path):
                    project_id = path.split("/")[3]
                    result = app.photo_groups(project_id)
                else:
                    self.json_response(404, {"error": "Nie znaleziono tej strony."})
                    return
                self.json_response(200, result)
            except FileNotFoundError:
                self.json_response(404, {"error": "Nie znaleziono oryginalnego pliku lub folder źródłowy jest niedostępny."})
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.json_response(400, {"error": str(exc)[:1000]})

        def do_PATCH(self) -> None:
            if not self.valid_host():
                self.json_response(421, {"error": "Otwórz Kreator pod lokalnym adresem podanym w oknie programu."})
                return
            if not self.authorized():
                self.json_response(403, {"error": "Odśwież stronę Kreatora i spróbuj ponownie."})
                return
            path = unquote(urlsplit(self.path).path)
            try:
                data = self.body()
                if not re.fullmatch(r"/api/projects/[^/]+/locations", path):
                    self.json_response(404, {"error": "Nie znaleziono tej czynności."})
                    return
                self.json_response(200, app.update_project_locations(path.split("/")[3], data))
            except (ProjectBusyError, ProjectExistsError) as exc:
                self.json_response(409, {"error": str(exc)})
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.json_response(400, {"error": app._friendly_error(exc)})

        def do_DELETE(self) -> None:
            if not self.valid_host():
                self.json_response(421, {"error": "Otwórz Kreator pod lokalnym adresem podanym w oknie programu."})
                return
            if not self.authorized():
                self.json_response(403, {"error": "Odśwież stronę Kreatora i spróbuj ponownie."})
                return
            path = unquote(urlsplit(self.path).path)
            if not re.fullmatch(r"/api/project/[^/]+", path):
                self.json_response(404, {"error": "Nie znaleziono tej czynności."})
                return
            project_id = path.split("/")[3]
            try:
                app.delete_project(project_id)
                self.json_response(200, {"deleted": True, "project_id": project_id})
            except ProjectBusyError as exc:
                self.json_response(409, {"error": str(exc)})
            except FileNotFoundError as exc:
                self.json_response(404, {"error": "Nie znaleziono katalogu projektu do usunięcia."})
            except (OSError, ValueError) as exc:
                self.json_response(400, {"error": str(exc)[:1000]})

        def do_POST(self) -> None:
            if not self.valid_host():
                self.json_response(421, {"error": "Otwórz Kreator pod lokalnym adresem podanym w oknie programu."})
                return
            if not self.authorized():
                self.json_response(403, {"error": "Odśwież stronę Kreatora i spróbuj ponownie."})
                return
            path = unquote(urlsplit(self.path).path)
            try:
                data = self.body()
                if re.fullmatch(r"/api/projects/[^/]+/scene-tts-preview", path):
                    with app._jobs_lock:
                        render_active = bool(app.active_render_jobs)
                    if render_active:
                        self.json_response(HTTPStatus.CONFLICT, {"error": "Trwa generowanie filmu — odsłuch lektora jest tymczasowo zablokowany."})
                        return
                    project_id = path.split("/")[3]
                    self.send_bytes(200, app.scene_tts_preview(project_id, data), "audio/wav")
                    return
                if path == "/api/tts/preview":
                    with app._jobs_lock:
                        render_active = bool(app.active_render_jobs)
                    if render_active:
                        self.json_response(HTTPStatus.CONFLICT, {"error": "Trwa generowanie filmu — odsłuch próbki jest tymczasowo zablokowany."})
                        return
                    self.send_bytes(200, app.tts_preview(data), "audio/wav")
                    return
                if path == "/api/projects":
                    project_id, job_id = app.create_project(data)
                    result = {"project_id": project_id, "job_id": job_id}
                elif re.fullmatch(r"/api/projects/[^/]+/locations/scan", path):
                    result = app.start_locations_scan(path.split("/")[3])
                elif re.fullmatch(r"/api/projects/[^/]+/locations/facts/search", path):
                    result = app.search_location_facts(path.split("/")[3], data)
                elif path == "/api/settings":
                    result = app.save_settings(data)
                elif path == "/api/settings/models":
                    result = {"job_id": app.start_models_job()}
                elif re.fullmatch(r"/api/projects/[^/]+/duplicate", path):
                    project_id = path.split("/")[3]
                    result = app.duplicate_project(project_id, data)
                elif path == "/api/merge/start":
                    result = {"job_id": app.start_merge(data)}
                elif re.fullmatch(r"/api/merge/files/[^/]+/open", path):
                    app.open_merged_video(path.split("/")[4])
                    result = {"opened": True}
                elif re.fullmatch(r"/api/merge/files/[^/]+/delete", path):
                    app.delete_merged_video(path.split("/")[4])
                    result = {"deleted": True}
                elif path == "/api/vision/download":
                    result = {"job_id": app.start_vision_download()}
                elif re.fullmatch(r"/api/project/[^/]+/rescan", path):
                    project_id = path.split("/")[3]
                    result = {"job_id": app.start_rescan(project_id)}
                elif re.fullmatch(r"/api/project/[^/]+/vision/index", path):
                    project_id = path.split("/")[3]
                    result = {"job_id": app.start_vision_index(project_id)}
                elif path == "/api/dialog":
                    result = {"job_id": app.start_dialog(data.get("mode", ""))}
                elif re.fullmatch(r"/api/project/[^/]+/state", path):
                    project_id = path.split("/")[3]
                    result = {"state": app.save_project_state(project_id, data)}
                elif re.fullmatch(r"/api/projects/[^/]+/storyboard/undo-ai", path):
                    project_id = path.split("/")[3]
                    result = app.undo_ai_storyboard(project_id)
                elif re.fullmatch(r"/api/projects/[^/]+/scenes/[^/]+/rewrite-location", path):
                    parts = path.strip("/").split("/")
                    if not parts[4].isdigit():
                        raise ValueError("Nieprawidłowa scena.")
                    result = app.rewrite_scene_location(parts[2], int(parts[4]), data)
                elif re.fullmatch(r"/api/project/[^/]+/scene", path):
                    project_id = path.split("/")[3]
                    result = app.edit_scene(project_id, data)
                elif re.fullmatch(r"/api/project/[^/]+/render-test", path):
                    project_id = path.split("/")[3]
                    result = {"job_id": app.start_render_test(project_id, data)}
                elif re.fullmatch(r"/api/project/[^/]+/render-tests/[^/]+/delete", path):
                    parts = path.strip("/").split("/")
                    result = app.delete_render_test(parts[2], parts[4])
                elif re.fullmatch(r"/api/projects/[^/]+/render-remux-voiceover", path):
                    project_id = path.split("/")[3]
                    result = {"job_id": app.start_voiceover_remux(project_id, data)}
                elif re.fullmatch(r"/api/project/[^/]+/pins", path):
                    project_id = path.split("/")[3]
                    result = app.set_project_pin(project_id, data)
                elif re.fullmatch(r"/api/project/[^/]+/describe", path) and data.get("pinned_only") is not None and data.get("pinned_only") is not False:
                    project_id = path.split("/")[3]
                    if data.get("pinned_only") is not True:
                        raise ValueError("Pole pinned_only musi mieć wartość true albo false.")
                    result = app.start_pinned_describe(project_id)
                elif re.fullmatch(r"/api/project/[^/]+/(prepare|describe|concepts|storyboard|render)", path):
                    parts = path.strip("/").split("/")
                    result = {"job_id": app.start_ai_job(parts[2], parts[3], data)}
                elif re.fullmatch(r"/api/project/[^/]+/open-source-folder", path):
                    project_id = path.split("/")[3]
                    app.open_source_folder(project_id)
                    result = {"opened": True}
                elif re.fullmatch(r"/api/projects/[^/]+/open-original", path):
                    project_id = path.split("/")[3]
                    app.open_original_media(project_id, data.get("photo_id", ""))
                    result = {"opened": True}
                elif re.fullmatch(r"/api/project/[^/]+/open-(video|folder)", path):
                    parts = path.strip("/").split("/")
                    project_id = parts[2]
                    profile = data.get("profile", "draft")
                    if not isinstance(profile, str) or profile not in {"draft", "final"}:
                        raise ValueError("Wybierz jedną z jakości filmu.")
                    if parts[3] == "open-folder":
                        output_name = app.open_project_folder(project_id, profile)
                    else:
                        output_name = app._project_output(project_id, profile)
                        if not output_name:
                            raise ValueError("Nie znaleziono wyrenderowanego filmu w folderze projektu.")
                        app.open_project_path(project_id, output_name)
                    result = {"opened": True, "output_name": output_name}
                else:
                    self.json_response(404, {"error": "Nie znaleziono tej czynności."})
                    return
                self.json_response(200, result)
            except (ProjectBusyError, ProjectExistsError) as exc:
                self.json_response(409, {"error": str(exc)})
            except (OSError, ValueError, KeyError, json.JSONDecodeError, ImportError) as exc:
                self.json_response(400, {"error": str(exc)[:1000]})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.creator_token = token  # type: ignore[attr-defined]
    server.creator_app = app  # type: ignore[attr-defined]
    return server


def creator_main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="photo-inventory creator", description="Uruchamia lokalny Kreator filmów z podróży.")
    parser.add_argument("--host", default="127.0.0.1", help="Adres lokalny (wyłącznie loopback).")
    parser.add_argument("--port", type=int, default=8765, help="Port HTTP; 0 wybiera wolny port.")
    parser.add_argument("--no-browser", action="store_true", help="Nie otwieraj automatycznie przeglądarki.")
    args = parser.parse_args(argv)
    try:
        server = create_server(CreatorApp(), args.host, args.port)
    except (OSError, ValueError) as exc:
        print(f"Nie udało się uruchomić Kreatora: {exc}", file=sys.stderr)
        return 2
    address, port = server.server_address[:2]
    url = f"http://127.0.0.1:{port}/"
    print(f"Kreator działa lokalnie: {url}")
    print("To okno pozostaw otwarte. Zatrzymaj Kreator, naciskając Ctrl+C.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\nZamykanie Kreatora…")
    finally:
        server.server_close()
    return 0
