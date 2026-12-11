"""Local, read-only scan and EXIF-free preview cache for story projects."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps

from . import core

MANIFEST_SCHEMA = "photo-story-manifest-v1"
MOMENTS_SCHEMA = "photo-moments-v1"
DEFAULT_MOMENT_GAP_MINUTES = 60
DEFAULT_BURST_GAP_SECONDS = 90
SUPPORTED_STORY_EXTENSIONS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".heic", ".heif"})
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
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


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


_COORDINATE_PAIR_RE = re.compile(
    r"(?<![\w.])[+-]?\d{1,3}(?:\.\d+)?\s*[,;]\s*[+-]?\d{1,3}(?:\.\d+)?(?![\w.])"
)
_DMS_COORDINATE_RE = re.compile(r"(?i)\d{1,3}\s*[°º]\s*\d{1,2}[^\n,;]*[NS].*\d{1,3}\s*[°º]\s*\d{1,2}[^\n,;]*[EW]")
_DECIMAL_COORDINATE_PAIR_RE = re.compile(
    r"(?<![\w.])[+-]?\d{1,3}[.,]\d{2,}\s*(?:[,;|/]\s*|\s+)"
    r"[+-]?\d{1,3}[.,]\d{2,}(?![\w.])"
)
_HEMISPHERE_COORDINATE_RE = re.compile(
    r"(?i)(?:"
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


def scan_project(
    source_dir: str | os.PathLike[str],
    project_id: str,
    *,
    project_dir: str | os.PathLike[str] | None = None,
    gallery_state_path: str | os.PathLike[str] | None = None,
    moment_gap_minutes: int = DEFAULT_MOMENT_GAP_MINUTES,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    slug = safe_project_id(project_id)
    source_root = Path(source_dir).expanduser().resolve(strict=True)
    if not source_root.is_dir():
        raise ValueError("Źródło musi być katalogiem.")
    target_dir = Path(project_dir).expanduser().resolve(strict=False) if project_dir else project_dir_for(slug)
    if _is_within(target_dir, source_root) or _is_within(source_root, target_dir):
        raise ValueError("Katalog projektu i źródło muszą być od siebie niezależne; nie zapisuj manifestu ani podglądów wśród zdjęć.")
    _ensure_private_project_dir(target_dir)

    scan_errors: list[dict[str, str]] = []
    discovered = core._discover_images(source_root, scan_errors)
    if scan_errors:
        first = scan_errors[0]
        raise OSError(
            f"Niekompletny skan ({len(scan_errors)} błędów listowania/sprawdzania wpisów); "
            f"manifest nie został zmieniony. Pierwszy problem: {first['relative_path']}: {first['error']}"
        )
    paths = [path for path in discovered if path.suffix.casefold() in SUPPORTED_STORY_EXTENSIONS]
    if not paths:
        raise ValueError("Nie znaleziono zdjęć JPG/JPEG, PNG ani HEIC/HEIF w katalogu źródłowym.")
    if progress_callback is not None:
        progress_callback(0, len(paths), f"Znaleziono {len(paths)} zdjęć; przygotowuję skan i podglądy.")

    heif_ready, heif_note = core._enable_heif()
    if gallery_state_path is not None:
        fallback_path = Path(gallery_state_path).expanduser()
    else:
        fallback_path = project_dir_for(slug).parents[1] / "local_gallery" / slug / "gallery_state.json"
    place_labels, gallery_warning = _read_gallery_place_labels(fallback_path)

    records: list[dict[str, Any]] = []
    seen_ids: dict[str, tuple[str, str]] = {}
    duplicate_paths: list[tuple[str, str, str]] = []
    for path_index, path in enumerate(paths, start=1):
        relative_path = path.relative_to(source_root).as_posix()
        try:
            before = path.stat()
            full_sha256 = _hash_file(path)
            metadata = core._inspect_photo(path, source_root, heif_ready, heif_note)
            after = path.stat()
        except OSError as exc:
            raise OSError(f"Nie udało się bezpiecznie zeskanować {relative_path}; manifest nie został zmieniony: {exc}") from exc
        if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
            raise OSError(f"Plik zmienił się podczas skanowania ({relative_path}); powtórz skan. Manifest nie został zmieniony.")

        photo_id = full_sha256[:12]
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
                progress_callback(path_index, len(paths), f"Skanowanie {path_index}/{len(paths)} zdjęć…")
            continue
        seen_ids[photo_id] = (full_sha256, relative_path)

        preview_relative = f"previews/{photo_id}.jpg"
        preview_path = target_dir / preview_relative
        preview_status, preview_error = _write_preview(path, preview_path, heif_ready=heif_ready)
        dimensions = metadata.get("dimensions") or {}
        record = {
            "photo_id": photo_id,
            "relative_path": relative_path,
            "folder_tags": list(Path(relative_path).parts[:-1]),
            "taken_at": _taken_at(metadata),
            "dimensions": {
                "width": dimensions.get("width_px"),
                "height": dimensions.get("height_px"),
            },
            "orientation": metadata.get("exif_orientation"),
            "display_orientation": metadata.get("orientation"),
            "gps": _gps_payload(metadata),
            "place_label": _safe_place_label(place_labels.get(relative_path)),
            "read_status": metadata.get("read_status", "read_error"),
            "read_error": metadata.get("read_error"),
            "preview_path": preview_relative,
            "preview_status": preview_status,
            "preview_error": preview_error,
        }
        records.append(record)
        if progress_callback is not None:
            progress_callback(path_index, len(paths), f"Skanowanie i podglądy: {path_index}/{len(paths)} zdjęć.")

    if duplicate_paths:
        details = "; ".join(f"{photo_id}: {first} == {second}" for photo_id, first, second in duplicate_paths[:5])
        raise ValueError(
            f"Wykryto {len(duplicate_paths)} identycznych kopii. Ten potok zakłada brak duplikatów, "
            f"bo photo_id opiera się na treści pliku: {details}. Manifest nie został zmieniony."
        )

    heif_count = sum(Path(record["relative_path"]).suffix.casefold() in HEIF_EXTENSIONS for record in records)
    unsupported_heif = sum(
        Path(record["relative_path"]).suffix.casefold() in HEIF_EXTENSIONS and record["preview_status"] == "unsupported"
        for record in records
    )
    failed_previews = sum(record["preview_status"] == "failed" for record in records)
    moments = build_moments(records, gap_minutes=moment_gap_minutes)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "project_id": slug,
        "source_root": str(source_root),
        "photos": records,
        "summary": {
            "photo_count": len(records),
            "preview_ready_count": sum(record["preview_status"] == "ready" for record in records),
            "heic_count": heif_count,
            "unsupported_heic_count": unsupported_heif,
            "failed_preview_count": failed_previews,
            "gallery_place_labels_loaded": len(place_labels),
            "moment_count": len(moments["episodes"]),
        },
        "warnings": [warning for warning in (gallery_warning, heif_note if unsupported_heif else None) if warning],
    }
    _atomic_write_json(target_dir / "moments.json", moments)
    _atomic_write_json(target_dir / "manifest.json", manifest)
    return manifest
