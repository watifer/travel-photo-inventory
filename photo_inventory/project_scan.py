"""Local, read-only scan and EXIF-free preview cache for story projects."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps

from . import core

MANIFEST_SCHEMA = "photo-story-manifest-v1"
MOMENTS_SCHEMA = "photo-moments-v1"
DEFAULT_MOMENT_GAP_MINUTES = 60
DEFAULT_BURST_GAP_SECONDS = 90
SUPPORTED_STORY_EXTENSIONS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".heic", ".heif"})
SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp"})
HEIF_EXTENSIONS = frozenset({".heic", ".heif"})
HASH_CHUNK_SIZE = 1024 * 1024
PREVIEW_MAX_EDGE = 1024


def safe_project_id(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip(), flags=re.ASCII).strip("._-")
    if not slug or slug != value.strip() or len(slug) > 80:
        raise ValueError("project-id musi mieć 1–80 znaków ASCII: litery, cyfry, kropka, podkreślenie lub myślnik.")
    return slug


def project_dir_for(project_id: str, *, repository_root: Path | None = None) -> Path:
    root = repository_root or Path(__file__).resolve().parents[1]
    return root / "data" / "story_projects" / safe_project_id(project_id)


def _is_within(candidate: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath((os.path.normcase(str(candidate)), os.path.normcase(str(parent)))) == os.path.normcase(str(parent))
    except ValueError:
        return False


def _repository_root(path: Path) -> Path | None:
    return next((parent for parent in (path, *path.parents) if (parent / ".git").exists()), None)


def _ensure_private_project_dir(project_dir: Path) -> None:
    repo = _repository_root(project_dir)
    if repo is None:
        return
    try:
        repo_root = repo.resolve(strict=True)
        resolved_dir = project_dir.resolve(strict=False)
        relative_parts = resolved_dir.relative_to(repo_root).parts
    except (OSError, ValueError) as exc:
        raise ValueError("Nie można potwierdzić bezpiecznej lokalizacji katalogu projektu.") from exc
    if ".git" in relative_parts:
        raise ValueError("Nie wolno zapisywać danych projektu w katalogu .git.")
    relative_dir = Path(*relative_parts).as_posix()

    try:
        tracked = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--", relative_dir],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise ValueError("Nie można sprawdzić, czy katalog projektu jest już śledzony przez Git.") from exc
    if tracked.returncode != 0:
        raise ValueError("Nie można sprawdzić, czy katalog projektu jest już śledzony przez Git.")
    if tracked.stdout.strip():
        raise ValueError("Katalog projektu zawiera pliki śledzone przez Git; wybierz prywatny katalog danych.")

    sentinel_paths = (
        project_dir / "manifest.json",
        project_dir / "vision_notes.json",
        project_dir / "storyboard.json",
        project_dir / "moments.json",
        project_dir / "embeddings.npz",
        project_dir / "story_concepts.json",
        project_dir / "previews" / ("a" * 12 + ".jpg"),
        project_dir / "tts_cache" / (("a" * 64) + ".wav"),
    )
    for candidate in sentinel_paths:
        try:
            relative = candidate.resolve(strict=False).relative_to(repo_root).as_posix()
            result = subprocess.run(
                ["git", "-C", str(repo), "check-ignore", "--quiet", "--no-index", relative],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except (OSError, ValueError) as exc:
            raise ValueError("Nie można potwierdzić, że manifest, podglądy i wyniki AI są ignorowane przez Git.") from exc
        if result.returncode != 0:
            raise ValueError("Manifest, podglądy i wyniki AI zawierają prywatne dane; katalog projektu w repozytorium musi być ignorowany przez .gitignore.")


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _taken_at(metadata: dict[str, Any]) -> str | None:
    exif = metadata.get("exif_datetime") or {}
    raw_value = exif.get("value")
    if not isinstance(raw_value, str) or not raw_value.strip():
        return None
    value = raw_value.strip()
    candidates = ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S")
    parsed = None
    for pattern in candidates:
        try:
            from datetime import datetime

            parsed = datetime.strptime(value, pattern)
            break
        except ValueError:
            continue
    if parsed is None:
        try:
            from datetime import datetime

            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None

    offset = exif.get("timezone")
    if parsed.tzinfo is None and isinstance(offset, str) and re.fullmatch(r"[+-](?:0\d|1[0-4]):[0-5]\d", offset.strip()):
        from datetime import timedelta, timezone

        sign = 1 if offset[0] == "+" else -1
        hours, minutes = (int(part) for part in offset[1:].split(":"))
        parsed = parsed.replace(tzinfo=timezone(sign * timedelta(hours=hours, minutes=minutes)))
    return parsed.isoformat()


def _taken_timestamp(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.timestamp()


def _existing_pinned_photo_ids(target_dir: Path) -> list[str]:
    """Pins stored in an existing moments.json; anything unreadable or symlinked yields []."""
    path = target_dir / "moments.json"
    try:
        if not path.is_file() or path.is_symlink():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return []
    pinned = data.get("pinned_photo_ids") if isinstance(data, dict) else None
    return [photo_id for photo_id in pinned if isinstance(photo_id, str)] if isinstance(pinned, list) else []


def build_moments(
    photos: list[dict[str, Any]],
    *,
    gap_minutes: int = DEFAULT_MOMENT_GAP_MINUTES,
    burst_gap_seconds: int = DEFAULT_BURST_GAP_SECONDS,
) -> dict[str, Any]:
    """Group a flat or nested scan into time moments and short adjacent bursts."""
    if isinstance(gap_minutes, bool) or not isinstance(gap_minutes, int) or not 5 <= gap_minutes <= 360:
        raise ValueError("moment_gap_minutes musi mieścić się w zakresie 5–360 minut.")
    if isinstance(burst_gap_seconds, bool) or not isinstance(burst_gap_seconds, int) or not 1 <= burst_gap_seconds <= 600:
        raise ValueError("burst_gap_seconds musi mieścić się w zakresie 1–600 sekund.")

    dated = [photo for photo in photos if _taken_timestamp(photo.get("taken_at")) is not None]
    undated = [photo for photo in photos if _taken_timestamp(photo.get("taken_at")) is None]
    dated.sort(key=lambda photo: (_taken_timestamp(photo.get("taken_at")) or 0, photo["relative_path"].casefold(), photo["relative_path"]))
    groups: list[tuple[str, list[dict[str, Any]]]] = []
    current: list[dict[str, Any]] = []
    previous_time: float | None = None
    for photo in dated:
        taken = _taken_timestamp(photo.get("taken_at"))
        if current and previous_time is not None and taken is not None and taken - previous_time > gap_minutes * 60:
            groups.append(("dated", current))
            current = []
        current.append(photo)
        previous_time = taken
    if current:
        groups.append(("dated", current))

    # EXIF-free files are never assigned guessed dates. Keep known folder groups
    # together; a flat undated folder remains one explicitly unknown moment.
    undated_by_parent: dict[str, list[dict[str, Any]]] = {}
    for photo in sorted(undated, key=lambda item: (item["relative_path"].casefold(), item["relative_path"])):
        parent = str(Path(photo["relative_path"]).parent).replace("\\", "/")
        undated_by_parent.setdefault(parent, []).append(photo)
    groups.extend(("undated", group) for _parent, group in sorted(undated_by_parent.items()))

    episodes: list[dict[str, Any]] = []
    photo_to_moment: dict[str, str] = {}
    for moment_index, (kind, members) in enumerate(groups, start=1):
        moment_id = f"moment-{moment_index:03d}"
        members = sorted(members, key=lambda item: (
            _taken_timestamp(item.get("taken_at")) if kind == "dated" else None,
            item["relative_path"].casefold(), item["relative_path"],
        ))
        bursts: list[list[dict[str, Any]]] = []
        for photo in members:
            taken = _taken_timestamp(photo.get("taken_at")) if kind == "dated" else None
            previous = bursts[-1][-1] if bursts else None
            previous_taken = _taken_timestamp(previous.get("taken_at")) if previous else None
            if not bursts or (kind == "dated" and taken is not None and previous_taken is not None and taken - previous_taken > burst_gap_seconds):
                bursts.append([photo])
            else:
                bursts[-1].append(photo)
        burst_payload = []
        alternatives: dict[str, list[str]] = {}
        for burst_index, burst in enumerate(bursts, start=1):
            burst_id = f"{moment_id}-burst-{burst_index:02d}"
            ids = [photo["photo_id"] for photo in burst]
            burst_payload.append({"burst_id": burst_id, "photo_ids": ids})
            for photo in burst:
                photo_to_moment[photo["photo_id"]] = moment_id
                alternatives[photo["photo_id"]] = [neighbor for neighbor in ids if neighbor != photo["photo_id"]]
        moments = [photo.get("taken_at") for photo in members if photo.get("taken_at")]
        episodes.append({
            "moment_id": moment_id,
            "kind": kind,
            "taken_at_start": members[0].get("taken_at") if moments else None,
            "taken_at_end": members[-1].get("taken_at") if moments else None,
            "photo_ids": [photo["photo_id"] for photo in members],
            "bursts": burst_payload,
            "alternatives": alternatives,
        })
    return {
        "schema_version": MOMENTS_SCHEMA,
        "moment_gap_minutes": gap_minutes,
        "burst_gap_seconds": burst_gap_seconds,
        "episodes": episodes,
        "photo_to_moment": photo_to_moment,
        "vision_photo_ids": [],
        "pinned_photo_ids": [],
    }


def _gps_payload(metadata: dict[str, Any]) -> dict[str, Any]:
    gps = metadata.get("gps") or {}
    latitude = gps.get("latitude_decimal_degrees")
    longitude = gps.get("longitude_decimal_degrees")
    try:
        latitude = float(latitude) if latitude is not None else None
        longitude = float(longitude) if longitude is not None else None
        if latitude is not None and not math.isfinite(latitude):
            latitude = None
        if longitude is not None and not math.isfinite(longitude):
            longitude = None
    except (TypeError, ValueError, OverflowError):
        latitude = longitude = None
    status = gps.get("status")
    if latitude is not None and longitude is not None:
        status = "obecne"
    elif status not in {"brak", "częściowe"}:
        status = "brak"
    return {
        "latitude_decimal_degrees": latitude,
        "longitude_decimal_degrees": longitude,
        "status": status,
    }


# Dot-decimal pairs ("23.1, 56.2"). Comma-decimal pairs need two decimals and are
# covered by _DECIMAL_COORDINATE_PAIR_RE, so Polish durations like "8,3 s" or
# counts like "2, 4" do not look like coordinates.
_COORDINATE_PAIR_RE = re.compile(
    r"(?<![\w.])[+-]?\d{1,3}\.\d+\s*[,;]\s*[+-]?\d{1,3}\.\d+(?![\w.])"
)
_DMS_COORDINATE_RE = re.compile(r"(?i)\d{1,3}\s*[°º]\s*\d{1,2}[^\n,;]*[NS].*\d{1,3}\s*[°º]\s*\d{1,2}[^\n,;]*[EW]")
_DECIMAL_COORDINATE_PAIR_RE = re.compile(
    r"(?<![\w.])[+-]?\d{1,3}[.,]\d{2,}\s*(?:[,;|/]\s*|\s+)"
    r"[+-]?\d{1,3}[.,]\d{2,}(?![\w.])"
)
# Hemisphere letters are case-sensitive: lowercase "s" and "w" are Polish words for seconds and "in".
_HEMISPHERE_COORDINATE_RE = re.compile(
    r"(?:"
    r"\b[NS]\s*[+-]?\d{1,3}(?:[.,]\d+)?\s*°?\s*[EW]\s*[+-]?\d{1,3}(?:[.,]\d+)?|"
    r"\b[+-]?\d{1,3}(?:[.,]\d+)?\s*°?\s*[NS]\b.{0,40}"
    r"\b[+-]?\d{1,3}(?:[.,]\d+)?\s*°?\s*[EW]\b"
    r")"
)
_LOCAL_PATH_RE = re.compile(
    r"(?ix)(?:"
    r"\bfile:[^\s\"'<>]+|"  # file URI
    r"\b[A-Z]:[\\/][^\s\"'<>]+|"  # Windows drive path
    r"\\\\[^\\/\s]+[\\/][^\s\"'<>]+|"  # UNC path
    r"(?<![\w])~[\\/][^\s\"'<>]+|"  # home-relative path
    r"(?<![\w.])\.{1,2}[\\/][^\s\"'<>]+|"  # explicit relative path
    r"(?<![A-Za-z0-9.:/])/(?:[^\s\"'<>/]+/)*[^\s\"'<>]+"  # POSIX absolute path (not https://)
    r")"
)
_COORDINATE_LABEL_RE = re.compile(r"(?i)\b(?:lat(?:itude)?|lon(?:gitude)?|gps)\s*[:=]\s*[+-]?\d{1,3}(?:\.\d+)?")


def _contains_private_location_data(value: str) -> bool:
    """Detect obvious raw coordinates and absolute filesystem paths in user text."""
    return bool(
        _COORDINATE_PAIR_RE.search(value)
        or _DMS_COORDINATE_RE.search(value)
        or _DECIMAL_COORDINATE_PAIR_RE.search(value)
        or _HEMISPHERE_COORDINATE_RE.search(value)
        or _COORDINATE_LABEL_RE.search(value)
        or _LOCAL_PATH_RE.search(value)
    )


def _safe_place_label(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    label = value.strip()
    if not label or len(label) > 160:
        return None
    if _contains_private_location_data(label):
        return None
    return label


def _read_gallery_place_labels(path: Path) -> tuple[dict[str, str], str | None]:
    """Read user-named place labels only; never import raw gallery coordinates."""
    if not path.is_file():
        return {}, None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {}, f"Nie użyto pomocniczego stanu galerii ({type(exc).__name__}); skan działa bez niego."
    photos = state.get("photos") if isinstance(state, dict) else None
    if not isinstance(photos, dict):
        return {}, "Nie użyto pomocniczego stanu galerii (nieprawidłowy format); skan działa bez niego."
    labels: dict[str, str] = {}
    for item in photos.values():
        if not isinstance(item, dict) or not isinstance(item.get("relative_path"), str):
            continue
        label = _safe_place_label(item.get("zone_label")) or _safe_place_label(item.get("visit_label"))
        if label:
            labels[item["relative_path"].replace("\\", "/")] = label
    return labels, None


def _preview_is_valid(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            valid = (
                image.format == "JPEG"
                and max(image.size) <= PREVIEW_MAX_EDGE
                and not dict(image.getexif())
            )
            if not valid:
                return False
            image.verify()
            return True
    except Exception:
        return False


def _write_preview(source: Path, target: Path, *, heif_ready: bool) -> tuple[str, str | None]:
    try:
        if core._is_link_or_junction(source):
            return "failed", "Źródłowy plik stał się linkiem symbolicznym lub junction; odmówiono odczytu."
        if core._is_link_or_junction(target.parent):
            return "failed", "Katalog cache podglądów jest linkiem symbolicznym lub junction; odmówiono zapisu."
        if core._is_link_or_junction(target):
            return "failed", "Docelowy podgląd jest linkiem symbolicznym lub junction; odmówiono odczytu i nadpisania."
    except OSError as exc:
        return "failed", f"Nie można bezpiecznie sprawdzić ścieżki podglądu: {type(exc).__name__}."
    if source.suffix.casefold() in HEIF_EXTENSIONS and not heif_ready:
        return "unsupported", "HEIC/HEIF wymaga opcjonalnego pillow-heif."
    if target.parent.is_symlink():
        return "failed", "Katalog cache podglądów jest symlinkiem; odmówiono zapisu."
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        return "failed", "Docelowy podgląd jest symlinkiem; odmówiono odczytu i nadpisania."
    if _preview_is_valid(target):
        return "ready", None

    temporary_path: Path | None = None
    try:
        with Image.open(source) as original:
            # Orientation must be applied before resize and before stripping EXIF.
            oriented = ImageOps.exif_transpose(original)
            try:
                oriented.thumbnail((PREVIEW_MAX_EDGE, PREVIEW_MAX_EDGE), Image.Resampling.LANCZOS)
                if oriented.mode in {"RGBA", "LA"} or "transparency" in oriented.info:
                    rgba = oriented.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    try:
                        background.alpha_composite(rgba)
                        clean = background.convert("RGB")
                    finally:
                        rgba.close()
                        background.close()
                else:
                    clean = oriented.convert("RGB")
                try:
                    clean.info.clear()
                    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp", dir=target.parent)
                    os.close(descriptor)
                    temporary_path = Path(temporary_name)
                    clean.save(temporary_path, format="JPEG", quality=88, optimize=True, exif=b"")
                finally:
                    clean.close()
            finally:
                if oriented is not original:
                    oriented.close()
            os.replace(temporary_path, target)
            temporary_path = None
        return "ready", None
    except Exception as exc:
        return "failed", f"Nie udało się utworzyć podglądu: {type(exc).__name__}: {exc}"
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _parse_ratio(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        numerator, denominator = value.split("/", 1)
        result = float(numerator) / float(denominator)
    except (ValueError, ZeroDivisionError, OverflowError):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
    return result if math.isfinite(result) and result > 0 else None


VIDEO_PHOTO_OFFSET_WINDOW_SECONDS = 12 * 60 * 60
FILENAME_TIME_WARN_SECONDS = 1800
_VIDEO_FILENAME_TIME_PATTERN = re.compile(r"^(\d{8})_(\d{6})", re.ASCII)


@dataclass(frozen=True)
class _VideoTimeCandidate:
    value: datetime
    source: str
    resolution: str
    raw_value: str | None = None


def _video_metadata_time_candidate(metadata: dict[str, Any]) -> _VideoTimeCandidate | None:
    """Extract a timestamp candidate from ffprobe metadata without using host state."""
    tags = metadata.get("format", {}).get("tags", {}) if isinstance(metadata.get("format"), dict) else {}
    tags = {str(key).casefold(): value for key, value in tags.items()} if isinstance(tags, dict) else {}

    quicktime = tags.get("com.apple.quicktime.creationdate")
    if isinstance(quicktime, str) and quicktime.strip():
        try:
            parsed = datetime.fromisoformat(quicktime.strip().replace("Z", "+00:00"))
            return _VideoTimeCandidate(
                value=parsed.replace(tzinfo=None),
                source="com.apple.quicktime.creationdate",
                resolution="quicktime_wallclock_naive",
                raw_value=quicktime,
            )
        except ValueError:
            pass

    creation = tags.get("creation_time")
    if isinstance(creation, str) and creation.strip():
        normalized = creation.strip()
        if normalized.endswith(("Z", "z")):
            normalized = normalized[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return _VideoTimeCandidate(parsed, "creation_time", "naive_unconverted", creation)
        if parsed.utcoffset() is not None:
            return _VideoTimeCandidate(parsed, "creation_time", "aware_creation_time", creation)
    return None


def _format_utc_offset(offset: timedelta) -> str:
    seconds = int(offset.total_seconds())
    sign = "+" if seconds >= 0 else "-"
    hours, remainder = divmod(abs(seconds), 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    value = f"{sign}{hours:02d}:{minutes:02d}"
    return f"{value}:{seconds:02d}" if seconds else value


def _resolve_aware_video_time(
    candidate: _VideoTimeCandidate,
    photo_records: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Resolve an aware creation_time offset from aware photo records only."""
    if candidate.value.tzinfo is None or candidate.value.utcoffset() is None:
        raise ValueError("Aware video time candidate expected.")

    candidate_instant = candidate.value.astimezone(timezone.utc)
    evidence: list[tuple[datetime, timedelta, str, str | None]] = []
    for record in photo_records:
        if record.get("media_type") != "photo":
            continue
        taken_at = record.get("taken_at")
        if not isinstance(taken_at, str) or not taken_at.strip():
            continue
        try:
            parsed = datetime.fromisoformat(taken_at)
        except ValueError:
            continue
        if parsed.tzinfo is None:
            continue
        try:
            offset = parsed.utcoffset()
            if offset is None:
                continue
            instant = parsed.astimezone(timezone.utc)
        except (OverflowError, ValueError):
            continue
        photo_id = record.get("photo_id")
        evidence.append((instant, offset, _format_utc_offset(offset), photo_id if isinstance(photo_id, str) else None))

    nearby = [
        (abs((instant - candidate_instant).total_seconds()), instant, offset, offset_text, photo_id)
        for instant, offset, offset_text, photo_id in evidence
        if abs((instant - candidate_instant).total_seconds()) <= VIDEO_PHOTO_OFFSET_WINDOW_SECONDS
    ]
    if nearby:
        frequencies = Counter(offset_text for _distance, _instant, _offset, offset_text, _photo_id in nearby)
        largest_count = max(frequencies.values())
        modal_offsets = [offset_text for offset_text, count in frequencies.items() if count == largest_count]
        nearest_distance = {
            offset_text: min(
                distance for distance, _instant, _offset, label, _photo_id in nearby if label == offset_text
            )
            for offset_text in modal_offsets
        }
        winning_offset_text = min(modal_offsets, key=lambda label: (nearest_distance[label], label))
        winning_photos = [item for item in nearby if item[3] == winning_offset_text]
        _distance, _instant, applied_offset, _offset_text, evidence_photo_id = min(
            winning_photos,
            key=lambda item: (item[0], item[4] or ""),
        )
        resolution = "window_photo_offset"
    elif evidence:
        frequencies = Counter(offset_text for _instant, _offset, offset_text, _photo_id in evidence)
        largest_count = max(frequencies.values())
        modal_offsets = [offset_text for offset_text, count in frequencies.items() if count == largest_count]
        earliest_instant = {
            offset_text: min(instant for instant, _offset, label, _photo_id in evidence if label == offset_text)
            for offset_text in modal_offsets
        }
        winning_offset_text = min(modal_offsets, key=lambda label: (earliest_instant[label], label))
        winning_photos = [item for item in evidence if item[2] == winning_offset_text]
        _evidence_instant, applied_offset, _offset_text, evidence_photo_id = min(
            winning_photos,
            key=lambda item: (item[0], item[3] or ""),
        )
        resolution = "project_photo_offset"
    else:
        applied_offset = timedelta(0)
        resolution = "utc_fallback"
        evidence_photo_id = None

    displayed = candidate.value.astimezone(timezone(applied_offset))
    return displayed.isoformat(timespec="seconds"), {
        "source": "creation_time",
        "raw_value": candidate.raw_value,
        "resolution": resolution,
        "applied_offset": _format_utc_offset(applied_offset),
        "evidence_photo_id": evidence_photo_id,
    }


def _video_filename_wallclock(relative_path: Any) -> datetime | None:
    if not isinstance(relative_path, str) or not relative_path.strip():
        return None
    basename = relative_path.replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(basename).stem
    match = _VIDEO_FILENAME_TIME_PATTERN.match(stem)
    if match is None:
        return None
    try:
        return datetime.strptime(f"{match.group(1)}_{match.group(2)}", "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def _video_filename_time_check(record: dict[str, Any]) -> tuple[int | None, str]:
    filename_time = _video_filename_wallclock(record.get("relative_path"))
    taken_at = record.get("taken_at")
    if filename_time is None or not isinstance(taken_at, str) or not taken_at.strip():
        return None, "n/d"
    try:
        taken_time = datetime.fromisoformat(taken_at)
    except ValueError:
        return None, "n/d"
    # Filenames carry a displayed wall clock, so compare clock fields rather
    # than converting an aware taken_at to the host timezone or to UTC.
    taken_wallclock = taken_time.replace(tzinfo=None)
    delta_seconds = int((filename_time - taken_wallclock).total_seconds())
    check = "warn" if abs(delta_seconds) > FILENAME_TIME_WARN_SECONDS else "ok"
    return delta_seconds, check


def _video_time_warning_summary(records: list[dict[str, Any]]) -> str | None:
    provenanced_videos = [
        record for record in records
        if record.get("media_type") == "video" and isinstance(record.get("taken_at_provenance"), dict)
    ]
    warn_count = sum(record["taken_at_provenance"].get("filename_check") == "warn" for record in provenanced_videos)
    utc_fallback_count = sum(record["taken_at_provenance"].get("resolution") == "utc_fallback" for record in provenanced_videos)
    if warn_count == 0 and utc_fallback_count == 0:
        return None
    return f"Kontrola czasu klipów: warn={warn_count}, utc_fallback={utc_fallback_count} (próg warn: {FILENAME_TIME_WARN_SECONDS} s)."


def _apply_video_time_postpass(
    records: list[dict[str, Any]],
    candidates_by_photo_id: dict[str, _VideoTimeCandidate],
) -> None:
    """Attach provenance and resolve aware video candidates before moments are built."""
    photo_records = [record for record in records if record.get("media_type") == "photo"]
    for record in records:
        if record.get("media_type") != "video":
            continue
        candidate = candidates_by_photo_id.get(record.get("photo_id"))
        if not isinstance(candidate, _VideoTimeCandidate):
            continue
        if candidate.resolution == "aware_creation_time":
            record["taken_at"], provenance = _resolve_aware_video_time(candidate, photo_records)
        else:
            provenance = {
                "source": candidate.source,
                "raw_value": candidate.raw_value,
                "resolution": candidate.resolution,
                "applied_offset": None,
                "evidence_photo_id": None,
            }
        filename_delta_s, filename_check = _video_filename_time_check(record)
        provenance["filename_delta_s"] = filename_delta_s
        provenance["filename_check"] = filename_check
        record["taken_at_provenance"] = provenance


def _video_taken_at(metadata: dict[str, Any], path: Path) -> str:
    tags = metadata.get("format", {}).get("tags", {}) if isinstance(metadata.get("format"), dict) else {}
    tags = {str(key).casefold(): value for key, value in tags.items()} if isinstance(tags, dict) else {}
    quicktime = tags.get("com.apple.quicktime.creationdate")
    if isinstance(quicktime, str) and quicktime.strip():
        try:
            parsed = datetime.fromisoformat(quicktime.strip().replace("Z", "+00:00"))
            # QuickTime's namespaced creation date is a camera-local wall clock;
            # keep its displayed hour rather than converting its UTC offset.
            parsed = parsed.replace(tzinfo=None)
            return parsed.isoformat(timespec="seconds")
        except ValueError:
            pass
    creation = tags.get("creation_time")
    if isinstance(creation, str) and creation.strip():
        try:
            parsed = datetime.fromisoformat(creation.strip().replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone().replace(tzinfo=None)
            return parsed.isoformat(timespec="seconds")
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")


def _probe_video(path: Path, ffprobe: str) -> dict[str, Any]:
    completed = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if completed.returncode != 0:
        raise ValueError(completed.stderr.strip() or "ffprobe nie odczytał pliku.")
    try:
        document = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("ffprobe zwrócił nieprawidłowe dane JSON.") from exc
    streams = document.get("streams") if isinstance(document, dict) else None
    if not isinstance(streams, list):
        raise ValueError("ffprobe nie zwrócił strumieni.")
    video = next((stream for stream in streams if isinstance(stream, dict) and stream.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError("Plik nie zawiera strumienia wideo.")
    fmt = document.get("format") if isinstance(document.get("format"), dict) else {}
    selected_tags = video.get("tags") if isinstance(video.get("tags"), dict) else {}
    format_tags = fmt.get("tags") if isinstance(fmt.get("tags"), dict) else {}
    fmt["tags"] = {**selected_tags, **format_tags}
    document["format"] = fmt
    try:
        duration = float(fmt.get("duration", video.get("duration")))
        width, height = int(video["width"]), int(video["height"])
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError("ffprobe nie zwrócił czasu trwania ani wymiarów wideo.") from exc
    if not math.isfinite(duration) or duration <= 0 or width <= 0 or height <= 0:
        raise ValueError("Nieprawidłowy czas trwania lub wymiary wideo.")
    tags = video.get("tags") if isinstance(video.get("tags"), dict) else {}
    rotation: Any = tags.get("rotate")
    for item in video.get("side_data_list", []) if isinstance(video.get("side_data_list"), list) else []:
        if isinstance(item, dict) and item.get("rotation") is not None:
            rotation = item["rotation"]
            break
    try:
        degrees = round(float(rotation)) % 360 if rotation is not None else 0
    except (ValueError, TypeError, OverflowError):
        degrees = 0
    if degrees in {90, 270}:
        width, height = height, width
    fps = _parse_ratio(video.get("avg_frame_rate")) or _parse_ratio(video.get("r_frame_rate")) or 0.0
    # Keep this legacy call intact: for aware creation_time its host-local result
    # is temporary and the scan post-pass replaces it. The metadata candidate
    # below retains the aware instant without consulting the host timezone.
    taken_at = _video_taken_at(document, path)
    time_candidate = _video_metadata_time_candidate(document)
    if time_candidate is None:
        time_candidate = _VideoTimeCandidate(
            datetime.fromisoformat(taken_at),
            "file_mtime",
            "file_mtime_host_local",
        )
    return {
        "duration_s": duration, "width": width, "height": height, "fps": fps,
        "has_audio": any(isinstance(stream, dict) and stream.get("codec_type") == "audio" for stream in streams),
        "taken_at": taken_at,
        "_time_candidate": time_candidate,
    }


def _write_video_preview(source: Path, target: Path, *, ffmpeg: str, duration_s: float) -> tuple[str, str | None]:
    try:
        if core._is_link_or_junction(source) or core._is_link_or_junction(target.parent) or core._is_link_or_junction(target):
            return "failed", "Plik lub ścieżka miniatury wideo jest linkiem symbolicznym/junction."
        target.parent.mkdir(parents=True, exist_ok=True)
        if _preview_is_valid(target):
            return "ready", None
        sample_time = min(duration_s * 0.15, 2.0)
        if sample_time >= duration_s:
            sample_time = 0.0
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".jpg", dir=target.parent)
        os.close(descriptor)
        temporary_path = Path(temporary_name)
        try:
            completed = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{sample_time:.9f}", "-i", str(source),
                 "-frames:v", "1", "-vf", f"scale={PREVIEW_MAX_EDGE}:{PREVIEW_MAX_EDGE}:force_original_aspect_ratio=decrease",
                 "-an", str(temporary_path)],
                check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            if completed.returncode != 0 and sample_time > 0:
                completed = subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", "0", "-i", str(source),
                     "-frames:v", "1", "-vf", f"scale={PREVIEW_MAX_EDGE}:{PREVIEW_MAX_EDGE}:force_original_aspect_ratio=decrease",
                     "-an", str(temporary_path)],
                    check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
            if completed.returncode != 0:
                detail = completed.stderr.decode("utf-8", "replace") if isinstance(completed.stderr, bytes) else str(completed.stderr)
                raise ValueError(detail.strip() or "ffmpeg nie utworzył miniatury.")
            with Image.open(temporary_path) as image:
                clean = image.convert("RGB")
                try:
                    clean.info.clear()
                    clean.save(temporary_path, format="JPEG", quality=88, optimize=True, exif=b"")
                finally:
                    clean.close()
            os.replace(temporary_path, target)
            return "ready", None
        finally:
            temporary_path.unlink(missing_ok=True)
    except Exception as exc:
        return "failed", f"Nie udało się utworzyć miniatury wideo: {type(exc).__name__}: {exc}"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _normalized_relative_path(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return os.path.normcase(os.path.normpath(value.replace("\\", "/"))).casefold()


def _copies_phrase(count: int) -> str:
    """Polish count phrase for identical copies: 1 kopia, 2–4 kopie, 5+ kopii (12–14 are plural genitive)."""
    if count == 1:
        return "1 identyczna kopia"
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return f"{count} identyczne kopie"
    return f"{count} identycznych kopii"


_DUPLICATE_WARNING_SHOWN = 5


def _duplicate_report(duplicate_paths: list[tuple[str, str, str]]) -> tuple[list[dict[str, str]], str | None]:
    """Skipped identical copies: the full pair list for manifest.json and one short Polish warning (or None).

    Each pair is (photo_id, kept_path, skipped_path). The warning lists the first five pairs and counts the rest.
    """
    skipped = [
        {"photo_id": photo_id, "kept_path": kept, "skipped_path": skipped_path}
        for photo_id, kept, skipped_path in duplicate_paths
    ]
    if not skipped:
        return skipped, None
    shown = "; ".join(
        f"{item['skipped_path']} (duplikat {item['kept_path']})" for item in skipped[:_DUPLICATE_WARNING_SHOWN]
    )
    rest = len(skipped) - _DUPLICATE_WARNING_SHOWN
    more = f"; … i {rest} kolejnych" if rest > 0 else ""
    warning = f"Pominięto {_copies_phrase(len(skipped))} (zachowano pierwszy plik): {shown}{more}."
    return skipped, warning


def scan_project(
    source_dir: str | os.PathLike[str],
    project_id: str,
    *,
    project_dir: str | os.PathLike[str] | None = None,
    gallery_state_path: str | os.PathLike[str] | None = None,
    moment_gap_minutes: int = DEFAULT_MOMENT_GAP_MINUTES,
    burst_gap_seconds: int = DEFAULT_BURST_GAP_SECONDS,
    vision_photo_ids: list[str] | None = None,
    pinned_photo_ids: list[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    existing_manifest: dict[str, Any] | None = None,
    preserve_missing_ids: set[str] | None = None,
    allow_empty: bool = False,
    strict_video_tools: bool = False,
) -> dict[str, Any]:
    slug = safe_project_id(project_id)
    source_root = Path(source_dir).expanduser().resolve(strict=True)
    if not source_root.is_dir():
        raise ValueError("Źródło musi być katalogiem.")
    target_dir = Path(project_dir).expanduser().resolve(strict=False) if project_dir else project_dir_for(slug)
    if _is_within(target_dir, source_root) or _is_within(source_root, target_dir):
        raise ValueError("Katalog projektu i źródło muszą być od siebie niezależne; nie zapisuj manifestu ani podglądów wśród zdjęć.")
    _ensure_private_project_dir(target_dir)
    old_records = [
        item for item in (existing_manifest or {}).get("photos", [])
        if isinstance(item, dict) and isinstance(item.get("photo_id"), str)
        and re.fullmatch(r"[0-9a-f]{12}", item["photo_id"])
    ]
    old_by_path = {
        normalized: item for item in old_records
        if (normalized := _normalized_relative_path(item.get("relative_path"))) is not None
    }
    old_by_id = {item["photo_id"]: item for item in old_records}

    scan_errors: list[dict[str, str]] = []
    discovered = core._discover_images(
        source_root, scan_errors, extensions=SUPPORTED_STORY_EXTENSIONS | SUPPORTED_VIDEO_EXTENSIONS,
    )
    if scan_errors:
        first = scan_errors[0]
        raise OSError(
            f"Niekompletny skan ({len(scan_errors)} błędów listowania/sprawdzania wpisów); "
            f"manifest nie został zmieniony. Pierwszy problem: {first['relative_path']}: {first['error']}"
        )
    image_paths = [path for path in discovered if path.suffix.casefold() in SUPPORTED_STORY_EXTENSIONS]
    video_paths = [path for path in discovered if path.suffix.casefold() in SUPPORTED_VIDEO_EXTENSIONS]
    ffmpeg = shutil.which("ffmpeg") if video_paths else None
    ffprobe = shutil.which("ffprobe") if video_paths else None
    video_warnings: list[str] = []
    if video_paths and (not ffmpeg or not ffprobe):
        if strict_video_tools:
            raise OSError("Do odświeżenia plików wideo potrzebne są ffmpeg i ffprobe; manifest nie został zmieniony.")
        video_warnings.append(
            f"Pominięto {len(video_paths)} klipów wideo — do ich skanowania potrzebne są ffmpeg i ffprobe. Zdjęcia zeskanowano normalnie."
        )
        video_paths = []
    paths = sorted((*image_paths, *video_paths), key=lambda path: (path.relative_to(source_root).as_posix().casefold(), path.relative_to(source_root).as_posix()))
    if not paths and not video_warnings and not allow_empty:
        raise ValueError("Nie znaleziono zdjęć JPG/JPEG, PNG, HEIC/HEIF ani obsługiwanych klipów wideo w katalogu źródłowym.")
    if progress_callback is not None:
        progress_callback(0, len(paths), f"Znaleziono {len(image_paths)} zdjęć i {len(video_paths)} klipów wideo; przygotowuję skan i podglądy.")

    heif_ready, heif_note = core._enable_heif()
    if gallery_state_path is not None:
        fallback_path = Path(gallery_state_path).expanduser()
    else:
        fallback_path = project_dir_for(slug).parents[1] / "local_gallery" / slug / "gallery_state.json"
    place_labels, gallery_warning = _read_gallery_place_labels(fallback_path)

    records: list[dict[str, Any]] = []
    video_time_candidates: dict[str, _VideoTimeCandidate] = {}
    seen_ids: dict[str, tuple[str, str]] = {}
    duplicate_paths: list[tuple[str, str, str]] = []
    for path_index, path in enumerate(paths, start=1):
        relative_path = path.relative_to(source_root).as_posix()
        is_video = path.suffix.casefold() in SUPPORTED_VIDEO_EXTENSIONS
        try:
            before = path.stat()
            full_sha256 = _hash_file(path)
            if is_video:
                assert ffprobe and ffmpeg
                metadata = _probe_video(path, ffprobe)
            else:
                metadata = core._inspect_photo(path, source_root, heif_ready, heif_note)
            after = path.stat()
        except (OSError, ValueError) as exc:
            if is_video and strict_video_tools:
                raise OSError(f"Nie udało się bezpiecznie zeskanować klipu {relative_path}; manifest nie został zmieniony: {exc}") from exc
            if is_video:
                video_warnings.append(f"Pominięto klip {relative_path}: {exc}")
                continue
            raise OSError(f"Nie udało się bezpiecznie zeskanować {relative_path}; manifest nie został zmieniony: {exc}") from exc
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            if is_video:
                video_warnings.append(f"Pominięto klip {relative_path}: plik zmienił się podczas skanowania.")
                continue
            raise OSError(f"Plik zmienił się podczas skanowania ({relative_path}); powtórz skan. Manifest nie został zmieniony.")

        deterministic_id = full_sha256[:12]
        normalized_path = _normalized_relative_path(relative_path)
        prior = old_by_path.get(normalized_path) if normalized_path is not None else None
        if prior is None:
            prior = old_by_id.get(deterministic_id)
        photo_id = prior["photo_id"] if prior is not None else deterministic_id
        previous = seen_ids.get(photo_id)
        if previous is not None:
            previous_hash, previous_path = previous
            if previous_hash != full_sha256:
                raise ValueError(
                    f"Kolizja 12-znakowego photo_id {photo_id} dla {previous_path} i {relative_path}; "
                    "manifest nie został zmieniony."
                )
            duplicate_paths.append((photo_id, previous_path, relative_path))
            if progress_callback is not None:
                progress_callback(path_index, len(paths), f"Skanowanie {path_index}/{len(paths)} elementów…")
            continue
        seen_ids[photo_id] = (full_sha256, relative_path)

        preview_relative = f"previews/{photo_id}.jpg"
        preview_path = target_dir / preview_relative
        if is_video:
            preview_status, preview_error = _write_video_preview(path, preview_path, ffmpeg=ffmpeg or "ffmpeg", duration_s=metadata["duration_s"])
            record = {
                "photo_id": photo_id, "media_type": "video", "relative_path": relative_path,
                "folder_tags": list(Path(relative_path).parts[:-1]), "taken_at": metadata["taken_at"],
                "duration_s": metadata["duration_s"], "width": metadata["width"], "height": metadata["height"],
                "fps": metadata["fps"], "has_audio": metadata["has_audio"],
                "dimensions": {"width": metadata["width"], "height": metadata["height"]},
                "orientation": None, "display_orientation": "portrait" if metadata["height"] > metadata["width"] else "landscape",
                "gps": {"latitude": None, "longitude": None, "status": "brak"},
                "place_label": _safe_place_label(place_labels.get(relative_path)),
                "read_status": "video_metadata", "read_error": None,
                "preview_path": preview_relative, "preview_status": preview_status, "preview_error": preview_error,
            }
        else:
            preview_status, preview_error = _write_preview(path, preview_path, heif_ready=heif_ready)
            dimensions = metadata.get("dimensions") or {}
            record = {
                "photo_id": photo_id, "media_type": "photo", "relative_path": relative_path,
                "folder_tags": list(Path(relative_path).parts[:-1]), "taken_at": _taken_at(metadata),
                "dimensions": {"width": dimensions.get("width_px"), "height": dimensions.get("height_px")},
                "orientation": metadata.get("exif_orientation"), "display_orientation": metadata.get("orientation"),
                "gps": _gps_payload(metadata), "place_label": _safe_place_label(place_labels.get(relative_path)),
                "read_status": metadata.get("read_status", "read_error"), "read_error": metadata.get("read_error"),
                "preview_path": preview_relative, "preview_status": preview_status, "preview_error": preview_error,
            }
        records.append(record)
        if is_video:
            candidate = metadata.get("_time_candidate")
            if isinstance(candidate, _VideoTimeCandidate):
                video_time_candidates[photo_id] = candidate
        if progress_callback is not None:
            progress_callback(path_index, len(paths), f"Skanowanie i podglądy: {path_index}/{len(paths)} elementów.")

    skipped_duplicates, duplicate_warning = _duplicate_report(duplicate_paths)

    _apply_video_time_postpass(records, video_time_candidates)
    time_warning = _video_time_warning_summary(records)
    if time_warning is not None:
        video_warnings.append(time_warning)

    present_ids = {record["photo_id"] for record in records}
    for photo_id in sorted(preserve_missing_ids or set()):
        old_record = old_by_id.get(photo_id)
        if old_record is not None and photo_id not in present_ids:
            records.append(dict(old_record))
            present_ids.add(photo_id)

    heif_count = sum(Path(record["relative_path"]).suffix.casefold() in HEIF_EXTENSIONS for record in records)
    unsupported_heif = sum(
        Path(record["relative_path"]).suffix.casefold() in HEIF_EXTENSIONS and record.get("preview_status") == "unsupported"
        for record in records
    )
    failed_previews = sum(record.get("preview_status") == "failed" for record in records)
    moments = build_moments(records, gap_minutes=moment_gap_minutes, burst_gap_seconds=burst_gap_seconds)
    valid_photo_ids = {record["photo_id"] for record in records if record.get("media_type", "photo") != "video"}
    moments["vision_photo_ids"] = [
        photo_id for photo_id in (vision_photo_ids or [])
        if isinstance(photo_id, str) and photo_id in valid_photo_ids
    ]
    # Pins cover photos and clips. When the caller passes None (e.g. the CLI rescan), keep the
    # pins already stored in this project's moments.json so a rescan never clears them.
    pin_source = pinned_photo_ids if pinned_photo_ids is not None else _existing_pinned_photo_ids(target_dir)
    moments["pinned_photo_ids"] = list(dict.fromkeys(
        photo_id for photo_id in pin_source
        if isinstance(photo_id, str) and photo_id in present_ids
    ))
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "project_id": slug,
        "source_root": str(source_root),
        "photos": records,
        "summary": {
            "photo_count": len(records),
            "preview_ready_count": sum(record.get("preview_status") == "ready" for record in records),
            "heic_count": heif_count,
            "unsupported_heic_count": unsupported_heif,
            "failed_preview_count": failed_previews,
            "gallery_place_labels_loaded": len(place_labels),
            "moment_count": len(moments["episodes"]),
            "skipped_duplicate_count": len(skipped_duplicates),
        },
        "skipped_duplicates": skipped_duplicates,
        "warnings": [warning for warning in (
            gallery_warning, heif_note if unsupported_heif else None, *video_warnings, duplicate_warning,
        ) if warning],
    }
    _atomic_write_json(target_dir / "moments.json", moments)
    _atomic_write_json(target_dir / "manifest.json", manifest)
    return manifest
