"""Read-only local photo inventory. No network calls and no image writes."""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from PIL import Image


SUPPORTED_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".jpe",
        ".jfif",
        ".png",
        ".tif",
        ".tiff",
        ".webp",
        ".avif",
        ".bmp",
        ".gif",
        ".heic",
        ".heif",
    }
)
HEIF_EXTENSIONS = frozenset({".heic", ".heif"})

# EXIF tag / IFD identifiers from the EXIF specification.
TAG_ORIENTATION = 274
IFD_EXIF = 34665
IFD_GPS = 34853

DATE_CANDIDATES = (
    (36867, "DateTimeOriginal", 36881, "OffsetTimeOriginal"),
    (36868, "DateTimeDigitized", 36882, "OffsetTimeDigitized"),
    (306, "DateTime", 36880, "OffsetTime"),
)

MISSING_LABELS = {
    "dimensions": "brak wymiarów",
    "orientation": "brak orientacji",
    "exif_datetime": "brak daty EXIF",
    "gps": "brak lub niepełny GPS",
}


def _text_value(value: Any) -> str | None:
    """Return a clean EXIF string, or None when the value is absent/invalid."""
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    if not isinstance(value, str):
        return None
    cleaned = value.rstrip("\x00").strip()
    return cleaned or None


def _tag_value(primary: Mapping[Any, Any], secondary: Mapping[Any, Any], tag: int) -> Any:
    value = primary.get(tag)
    if value is None or value == "" or value == b"":
        value = secondary.get(tag)
    return value


def parse_exif_datetime(
    ifd0_tags: Mapping[Any, Any] | None,
    exif_ifd_tags: Mapping[Any, Any] | None = None,
) -> dict[str, str | None]:
    """Pick an EXIF date without inferring a timezone or substituting file dates.

    The returned ``value`` is the original EXIF string. ``source`` identifies
    the exact EXIF date tag. Timezone is reported only when an explicit EXIF
    OffsetTime* tag is present.
    """
    top = ifd0_tags or {}
    nested = exif_ifd_tags or {}

    for date_tag, date_name, offset_tag, offset_name in DATE_CANDIDATES:
        raw_date = _text_value(_tag_value(nested, top, date_tag))
        if raw_date is None:
            continue
        raw_offset = _text_value(_tag_value(nested, top, offset_tag))
        return {
            "value": raw_date,
            "source": date_name,
            "timezone": raw_offset,
            "timezone_source": offset_name if raw_offset is not None else "brak",
        }

    return {
        "value": None,
        "source": "brak",
        "timezone": None,
        "timezone_source": "brak",
    }


def _rational_to_float(value: Any) -> float | None:
    """Convert Pillow IFDRational, a (numerator, denominator) pair, or number."""
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            denominator = float(value.denominator)
            if denominator == 0:
                return None
            return float(value.numerator) / denominator
        if isinstance(value, (tuple, list)) and len(value) == 2:
            denominator = float(value[1])
            if denominator == 0:
                return None
            return float(value[0]) / denominator
        return float(value)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None


def _gps_item(gps_ifd: Mapping[Any, Any], tag: int, name: str) -> Any:
    value = gps_ifd.get(tag)
    return gps_ifd.get(name) if value is None else value


def _parse_gps_coordinate(
    dms: Any,
    reference: Any,
    *,
    positive_refs: frozenset[str],
    negative_refs: frozenset[str],
    maximum_degrees: float,
) -> float | None:
    if not isinstance(dms, (tuple, list)) or len(dms) < 3:
        return None

    degrees, minutes, seconds = (_rational_to_float(part) for part in dms[:3])
    if degrees is None or minutes is None or seconds is None:
        return None
    if degrees < 0 or minutes < 0 or seconds < 0 or minutes >= 60 or seconds >= 60:
        return None
    if degrees > maximum_degrees or (degrees == maximum_degrees and (minutes != 0 or seconds != 0)):
        return None

    ref = _text_value(reference)
    if ref is None:
        return None
    ref = ref.upper()
    magnitude = degrees + minutes / 60.0 + seconds / 3600.0
    if ref in positive_refs:
        return magnitude
    if ref in negative_refs:
        return -magnitude
    return None


def parse_gps(gps_ifd: Mapping[Any, Any] | None) -> dict[str, float | str | None]:
    """Parse EXIF GPS latitude/longitude to signed decimal degrees."""
    gps = gps_ifd or {}
    if not gps:
        return {
            "latitude_decimal_degrees": None,
            "longitude_decimal_degrees": None,
            "status": "brak",
        }

    latitude = _parse_gps_coordinate(
        _gps_item(gps, 2, "GPSLatitude"),
        _gps_item(gps, 1, "GPSLatitudeRef"),
        positive_refs=frozenset({"N"}),
        negative_refs=frozenset({"S"}),
        maximum_degrees=90.0,
    )
    longitude = _parse_gps_coordinate(
        _gps_item(gps, 4, "GPSLongitude"),
        _gps_item(gps, 3, "GPSLongitudeRef"),
        positive_refs=frozenset({"E"}),
        negative_refs=frozenset({"W"}),
        maximum_degrees=180.0,
    )

    status = "obecne" if latitude is not None and longitude is not None else "częściowe"
    return {
        "latitude_decimal_degrees": latitude,
        "longitude_decimal_degrees": longitude,
        "status": status,
    }


def _as_mapping(value: Any) -> Mapping[Any, Any]:
    return value if isinstance(value, Mapping) else {}


def _read_ifd(exif: Any, ifd_tag: int, errors: list[str], label: str) -> Mapping[Any, Any]:
    try:
        return _as_mapping(exif.get_ifd(ifd_tag))
    except (AttributeError, KeyError, TypeError):
        # Missing IFDs are normal (most images have no GPS IFD, for example).
        return {}
    except Exception as exc:  # Continue the scan if one metadata block is damaged.
        errors.append(f"EXIF {label}: {type(exc).__name__}: {exc}")
        return {}


def _orientation_code(value: Any) -> int | None:
    try:
        code = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return code if 1 <= code <= 8 else None


def _display_dimensions(width: int, height: int, orientation_code: int | None) -> tuple[int, int, str]:
    # EXIF orientations 5-8 rotate the displayed image by 90 degrees.
    display_width, display_height = (height, width) if orientation_code in {5, 6, 7, 8} else (width, height)
    if display_width > display_height:
        orientation = "landscape"
    elif display_height > display_width:
        orientation = "portrait"
    else:
        orientation = "square"
    return display_width, display_height, orientation


def _empty_photo_record(path: Path, source_root: Path) -> dict[str, Any]:
    return {
        "relative_path": path.relative_to(source_root).as_posix(),
        "file_name": path.name,
        "extension": path.suffix.casefold(),
        "file_size_bytes": None,
        "detected_format": None,
        "dimensions": {
            "width_px": None,
            "height_px": None,
            "stored_width_px": None,
            "stored_height_px": None,
            "status": "brak",
        },
        "orientation": "brak",
        "exif_orientation": None,
        "exif_datetime": {
            "value": None,
            "source": "brak",
            "timezone": None,
            "timezone_source": "brak",
        },
        "gps": {
            "latitude_decimal_degrees": None,
            "longitude_decimal_degrees": None,
            "status": "brak",
        },
        "missing_metadata": [],
        "read_status": "unread",
        "read_error": None,
        "attention_reasons": [],
    }


def _finalise_photo_record(record: dict[str, Any]) -> dict[str, Any]:
    missing: list[str] = []
    dimensions = record["dimensions"]
    if dimensions["width_px"] is None or dimensions["height_px"] is None:
        missing.append("dimensions")
    if record["orientation"] == "brak":
        missing.append("orientation")
    if record["exif_datetime"]["value"] is None:
        missing.append("exif_datetime")
    if record["gps"]["status"] != "obecne":
        missing.append("gps")

    reasons = [MISSING_LABELS[key] for key in missing]
    if record["read_error"]:
        reasons.insert(0, "błąd/ograniczenie odczytu")

    record["missing_metadata"] = missing
    record["attention_reasons"] = reasons
    return record


def _error_text(stage: str, exc: BaseException) -> str:
    detail = str(exc).strip()
    if detail:
        return f"{stage}: {type(exc).__name__}: {detail}"
    return f"{stage}: {type(exc).__name__}"


def _inspect_photo(path: Path, source_root: Path, heif_ready: bool, heif_note: str | None) -> dict[str, Any]:
    record = _empty_photo_record(path, source_root)
    errors: list[str] = []

    try:
        record["file_size_bytes"] = path.stat().st_size
    except OSError as exc:
        record["read_status"] = "read_error"
        record["read_error"] = _error_text("stat", exc)
        return _finalise_photo_record(record)

    if record["extension"] in HEIF_EXTENSIONS and not heif_ready:
        record["read_status"] = "optional_dependency_missing"
        record["read_error"] = heif_note or (
            "HEIC/HEIF wymaga opcjonalnego pakietu pillow-heif; "
            "zainstaluj go poleceniem: python -m pip install pillow-heif"
        )
        return _finalise_photo_record(record)

    try:
        with Image.open(path) as image:
            record["detected_format"] = image.format
            stored_width, stored_height = image.size
            record["dimensions"]["stored_width_px"] = int(stored_width)
            record["dimensions"]["stored_height_px"] = int(stored_height)

            try:
                exif = image.getexif()
                top_tags = dict(exif.items())
            except Exception as exc:
                exif = {}
                top_tags = {}
                errors.append(_error_text("EXIF", exc))

            exif_ifd = _read_ifd(exif, IFD_EXIF, errors, "Exif IFD") if exif else {}
            gps_ifd = _read_ifd(exif, IFD_GPS, errors, "GPS IFD") if exif else {}
            if not gps_ifd:
                # Useful for test doubles and some older Pillow/plugin combinations.
                gps_ifd = _as_mapping(top_tags.get(IFD_GPS))

            orientation_code = _orientation_code(top_tags.get(TAG_ORIENTATION))
            display_width, display_height, semantic_orientation = _display_dimensions(
                int(stored_width), int(stored_height), orientation_code
            )
            record["dimensions"].update(
                {
                    "width_px": display_width,
                    "height_px": display_height,
                    "status": "obecne",
                }
            )
            record["orientation"] = semantic_orientation
            record["exif_orientation"] = orientation_code
            record["exif_datetime"] = parse_exif_datetime(top_tags, exif_ifd)
            record["gps"] = parse_gps(gps_ifd)

        record["read_status"] = "partial_error" if errors else "ok"
        record["read_error"] = "; ".join(errors) if errors else None
    except Exception as exc:
        record["read_status"] = "read_error"
        record["read_error"] = _error_text("otwarcie/odczyt obrazu", exc)

    return _finalise_photo_record(record)


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(is_junction()) if is_junction is not None else False


def _sort_key(name: str) -> tuple[str, str]:
    return name.casefold(), name


def _discover_images(
    source_root: Path,
    scan_errors: list[dict[str, str]],
    *,
    extensions: frozenset[str] | set[str] | None = None,
) -> list[Path]:
    images: list[Path] = []
    supported = extensions if extensions is not None else SUPPORTED_EXTENSIONS

    def record_error(target: Path | None, stage: str, exc: OSError) -> None:
        try:
            relative = target.relative_to(source_root).as_posix() if target is not None else "."
        except (TypeError, ValueError):
            relative = "."
        scan_errors.append({"relative_path": relative, "error": _error_text(stage, exc)})

    def on_walk_error(exc: OSError) -> None:
        filename = getattr(exc, "filename", None)
        record_error(Path(filename) if filename else None, "listowanie katalogu", exc)

    def skip_link_or_junction(path: Path) -> bool:
        try:
            return _is_link_or_junction(path)
        except OSError as exc:
            # Fail closed: do not follow or open an entry whose type cannot be checked safely,
            # and report the failure so the scan is never presented as complete.
            record_error(path, "sprawdzenie typu wpisu", exc)
            return True

    for current, directories, filenames in os.walk(source_root, topdown=True, followlinks=False, onerror=on_walk_error):
        current_path = Path(current)
        directories[:] = sorted(
            (name for name in directories if not skip_link_or_junction(current_path / name)),
            key=_sort_key,
        )
        for filename in sorted(filenames, key=_sort_key):
            path = current_path / filename
            if skip_link_or_junction(path):
                continue
            if path.suffix.casefold() in supported:
                images.append(path)

    images.sort(key=lambda path: (path.relative_to(source_root).as_posix().casefold(), path.relative_to(source_root).as_posix()))
    scan_errors.sort(key=lambda item: (item["relative_path"].casefold(), item["relative_path"], item["error"]))
    return images


def _enable_heif() -> tuple[bool, str | None]:
    try:
        from pillow_heif import register_heif_opener
    except ModuleNotFoundError as exc:
        if exc.name == "pillow_heif":
            return False, None
        return False, f"Nie udało się załadować pillow-heif: {type(exc).__name__}: {exc}"
    except Exception as exc:
        # A missing native DLL or a broken optional installation must not stop
        # inventory of JPEG/PNG/etc.
        return False, f"Nie udało się załadować pillow-heif: {type(exc).__name__}: {exc}"
    try:
        register_heif_opener()
        return True, None
    except Exception as exc:
        return False, f"Nie udało się uruchomić pillow-heif: {type(exc).__name__}: {exc}"


def _summary(photos: list[dict[str, Any]], scan_errors: list[dict[str, str]]) -> dict[str, Any]:
    by_extension = Counter(photo["extension"] for photo in photos)
    detected_formats = Counter(photo["detected_format"] for photo in photos if photo["detected_format"])
    missing_fields = ("dimensions", "orientation", "exif_datetime", "gps")
    missing_counts = {
        field: sum(field in photo["missing_metadata"] for photo in photos)
        for field in missing_fields
    }
    sizes = [photo["file_size_bytes"] for photo in photos if photo["file_size_bytes"] is not None]

    return {
        "files_found": len(photos),
        "files_read_ok": sum(photo["read_status"] == "ok" for photo in photos),
        "files_with_errors": sum(photo["read_status"] != "ok" for photo in photos),
        "attention_files": sum(bool(photo["attention_reasons"]) for photo in photos),
        "total_size_bytes": sum(sizes),
        "formats": {
            "by_extension": {key: by_extension[key] for key in sorted(by_extension)},
            "detected": {key: detected_formats[key] for key in sorted(detected_formats)},
        },
        "missing_metadata": missing_counts,
        "directory_read_errors": len(scan_errors),
    }


def _format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    amount = float(value)
    for unit in units:
        if amount < 1024 or unit == units[-1]:
            return f"{amount:,.1f} {unit}".replace(",", " ")
        amount /= 1024
    return f"{value} B"


def _render_html(report: dict[str, Any], json_filename: str) -> str:
    summary = report["summary"]
    formats = summary["formats"]
    missing = summary["missing_metadata"]
    photos = report["photos"]
    scan_errors = report["scan_errors"]

    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    metric_rows = [
        ("Pliki ze znanych rozszerzeń", summary["files_found"]),
        ("Odczytane bez błędu", summary["files_read_ok"]),
        ("Pliki z błędem / ograniczeniem odczytu", summary["files_with_errors"]),
        ("Pliki wymagające uwagi", summary["attention_files"]),
        ("Łączny rozmiar", _format_bytes(summary["total_size_bytes"])),
        ("Błędy listowania katalogów", summary["directory_read_errors"]),
    ]
    metric_html = "\n".join(f"<tr><th>{esc(label)}</th><td>{esc(value)}</td></tr>" for label, value in metric_rows)

    extension_rows = formats["by_extension"]
    if extension_rows:
        extension_html = "\n".join(
            f"<tr><td><code>{esc(extension)}</code></td><td>{count}</td></tr>"
            for extension, count in extension_rows.items()
        )
    else:
        extension_html = '<tr><td colspan="2">Brak obsługiwanych zdjęć.</td></tr>'

    detected_rows = formats["detected"]
    if detected_rows:
        detected_html = "\n".join(
            f"<tr><td>{esc(image_format)}</td><td>{count}</td></tr>"
            for image_format, count in detected_rows.items()
        )
    else:
        detected_html = '<tr><td colspan="2">Brak rozpoznanych formatów.</td></tr>'

    missing_html = "\n".join(
        f"<tr><td>{esc(MISSING_LABELS[key])}</td><td>{missing[key]}</td></tr>"
        for key in ("dimensions", "orientation", "exif_datetime", "gps")
    )

    attention_photos = [photo for photo in photos if photo["attention_reasons"]]
    if attention_photos:
        attention_rows = []
        for photo in attention_photos:
            reason_text = "; ".join(photo["attention_reasons"])
            error_text = photo["read_error"] or "brak"
            attention_rows.append(
                "<tr>"
                f"<td><code>{esc(photo['relative_path'])}</code></td>"
                f"<td>{esc(reason_text)}</td>"
                f"<td>{esc(photo['read_status'])}</td>"
                f"<td>{esc(error_text)}</td>"
                "</tr>"
            )
        attention_html = "\n".join(attention_rows)
    else:
        attention_html = '<tr><td colspan="4">Brak plików wymagających uwagi.</td></tr>'

    if scan_errors:
        scan_error_html = "\n".join(
            f"<tr><td><code>{esc(item['relative_path'])}</code></td><td>{esc(item['error'])}</td></tr>"
            for item in scan_errors
        )
    else:
        scan_error_html = '<tr><td colspan="2">Brak.</td></tr>'

    heif = report["optional_formats"]["heif"]
    heif_note = heif["note"] or ("dostępne" if heif["supported"] else "niedostępne; pliki HEIC/HEIF otrzymają status ograniczenia")

    return f"""<!doctype html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inwentaryzacja zdjęć — {esc(report['trip_id'])}</title>
<style>
:root {{ color-scheme: light; --ink:#182230; --muted:#526174; --line:#d9e1ea; --accent:#126b59; --bg:#f4f7fa; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }}
main {{ max-width:1080px; margin:0 auto; padding:32px 20px 56px; }}
h1 {{ margin:0 0 8px; font-size:1.8rem; }}
h2 {{ margin:30px 0 12px; font-size:1.25rem; }}
p.meta {{ color:var(--muted); overflow-wrap:anywhere; }}
a {{ color:var(--accent); }}
.card {{ background:#fff; border:1px solid var(--line); border-radius:14px; padding:18px; margin-top:18px; box-shadow:0 3px 12px #1822300a; }}
.table-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; background:#fff; }}
th,td {{ border-bottom:1px solid var(--line); padding:10px 12px; text-align:left; vertical-align:top; }}
th {{ background:#f8fafc; }}
code {{ overflow-wrap:anywhere; }}
.note {{ color:var(--muted); font-size:.92rem; }}
</style>
</head>
<body>
<main>
<h1>Inwentaryzacja zdjęć</h1>
<p class="meta"><strong>Podróż:</strong> {esc(report['trip_id'])}<br>
<strong>Folder źródłowy:</strong> <code>{esc(report['source_directory'])}</code><br>
<strong>Raport JSON:</strong> <a href="{esc(json_filename)}">{esc(json_filename)}</a></p>
<p class="note">Tryb tylko do odczytu. Wymiary i orientacja uwzględniają EXIF Orientation w pamięci; plik źródłowy nie jest obracany ani zapisywany.</p>
<section class="card"><h2>Podsumowanie</h2><div class="table-wrap"><table><tbody>{metric_html}</tbody></table></div></section>
<section class="card"><h2>Formaty</h2><div class="table-wrap"><table><thead><tr><th>Rozszerzenie</th><th>Liczba</th></tr></thead><tbody>{extension_html}</tbody></table></div>
<h3>Format rozpoznany z zawartości</h3><div class="table-wrap"><table><thead><tr><th>Format</th><th>Liczba</th></tr></thead><tbody>{detected_html}</tbody></table></div></section>
<section class="card"><h2>Braki metadanych</h2><div class="table-wrap"><table><thead><tr><th>Pole</th><th>Liczba plików</th></tr></thead><tbody>{missing_html}</tbody></table></div></section>
<section class="card"><h2>Pliki wymagające uwagi</h2><div class="table-wrap"><table><thead><tr><th>Ścieżka względna</th><th>Powód</th><th>Status</th><th>Błąd / ograniczenie</th></tr></thead><tbody>{attention_html}</tbody></table></div></section>
<section class="card"><h2>Błędy listowania katalogów</h2><div class="table-wrap"><table><thead><tr><th>Ścieżka względna</th><th>Szczegóły</th></tr></thead><tbody>{scan_error_html}</tbody></table></div></section>
<section class="card"><h2>Opcjonalne formaty</h2><p>HEIC/HEIF: {esc(heif_note)}.</p><p class="note">Brak danych EXIF/GPS jest raportowany jako brak; program nie uzupełnia ich z dat systemowych, nazw folderów ani sieci.</p></section>
</main>
</body>
</html>
"""


def _safe_trip_slug(trip_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", trip_id.strip(), flags=re.ASCII).strip("._-")
    return slug[:80] or "trip"


def _is_within(candidate: Path, parent: Path) -> bool:
    candidate_norm = os.path.normcase(str(candidate))
    parent_norm = os.path.normcase(str(parent))
    try:
        return os.path.commonpath((candidate_norm, parent_norm)) == parent_norm
    except ValueError:  # Different Windows drives, for example.
        return False


def _atomic_write_text(path: Path, content: str) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


def run_inventory(
    source_dir: str | os.PathLike[str],
    trip_id: str,
    output_dir: str | os.PathLike[str],
) -> tuple[dict[str, Any], Path, Path]:
    """Scan a local folder read-only and atomically write JSON + HTML reports."""
    if not trip_id or not trip_id.strip():
        raise ValueError("Id/nazwa podróży nie może być puste.")

    try:
        source_root = Path(source_dir).expanduser().resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Nie można odnaleźć folderu źródłowego: {exc}") from exc
    if not source_root.is_dir():
        raise ValueError(f"Folder źródłowy nie jest katalogiem: {source_root}")

    output_root = Path(output_dir).expanduser().resolve(strict=False)
    if _is_within(output_root, source_root):
        raise ValueError("Folder wyjściowy musi znajdować się poza folderem źródłowym.")
    if output_root.exists() and not output_root.is_dir():
        raise ValueError(f"Folder wyjściowy wskazuje na plik: {output_root}")

    heif_ready, heif_init_note = _enable_heif()
    scan_errors: list[dict[str, str]] = []
    paths = _discover_images(source_root, scan_errors)
    photos = [_inspect_photo(path, source_root, heif_ready, heif_init_note) for path in paths]
    summary = _summary(photos, scan_errors)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "trip_id": trip_id,
        "source_directory": str(source_root),
        "photos": photos,
        "summary": summary,
        "scan_errors": scan_errors,
        "optional_formats": {
            "heif": {
                "extensions": sorted(HEIF_EXTENSIONS),
                "supported": heif_ready,
                "note": heif_init_note,
            }
        },
    }

    output_root.mkdir(parents=True, exist_ok=True)
    slug = _safe_trip_slug(trip_id)
    json_path = output_root / f"{slug}_inventory.json"
    html_path = output_root / f"{slug}_summary.html"
    json_content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    html_content = _render_html(report, json_path.name)
    _atomic_write_text(json_path, json_content)
    _atomic_write_text(html_path, html_content)
    return report, json_path, html_path
