"""Offline candidate contact sheet and persistent manual-review CSV.

This module deliberately emits a small sanitized projection of Stage 1 metadata:
GPS and source-root paths are never serialized.
"""
from __future__ import annotations

import csv
import hashlib
import html
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import core

DECISIONS = frozenset({"undecided", "keep", "reject"})
FIELDS = (
    "photo_id", "content_sha256", "relative_path", "file_name", "date",
    "decision", "note", "status",
)


def _within(path: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath((os.path.normcase(str(path)), os.path.normcase(str(parent)))) == os.path.normcase(str(parent))
    except ValueError:
        return False


def _canonical_relative(relative_path: str) -> str:
    # Paths in reports always use '/', and Unicode-equivalent spellings use NFC.
    return "/".join(unicodedata.normalize("NFC", part) for part in relative_path.replace("\\", "/").split("/"))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _photo_id(relative_path: str, content_sha256: str) -> str:
    # Include the exact POSIX spelling as a stable tie-breaker for distinct
    # paths that normalize to the same NFC string (independent of scan set).
    material = (_canonical_relative(relative_path) + "\0" + relative_path + "\0" + content_sha256).encode("utf-8")
    return "ph-" + hashlib.sha256(material).hexdigest()


def _read_existing_csv(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)) or not set(FIELDS).issubset(reader.fieldnames):
                raise ValueError("brak wymaganych kolumn")
            existing: dict[str, dict[str, str]] = {}
            for line_number, row in enumerate(reader, start=2):
                if None in row or any(row.get(field) is None for field in FIELDS):
                    raise ValueError(f"nieprawidłowa liczba pól w wierszu {line_number}")
                photo_id = row["photo_id"]
                if not photo_id or photo_id in existing:
                    raise ValueError(f"pusty lub powtórzony photo_id w wierszu {line_number}")
                if row["decision"] not in DECISIONS:
                    raise ValueError(f"nieprawidłowa decyzja w wierszu {line_number}: {row['decision']!r}")
                existing[photo_id] = {field: row[field] for field in FIELDS}
        return existing
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        raise ValueError(f"Nie można bezpiecznie odczytać istniejącego CSV {path.name}: {exc}. Plik nie został nadpisany.") from exc


def _atomic_text(path: Path, writer: Any) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer(handle)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _save_thumbnail(source: Path, target: Path, heif_ready: bool) -> bool:
    try:
        if source.suffix.casefold() in core.HEIF_EXTENSIONS and not heif_ready:
            return False
        with Image.open(source) as original:
            image = ImageOps.exif_transpose(original)
            image.thumbnail((360, 260), Image.Resampling.LANCZOS)
            fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            os.close(fd)
            temp = Path(temp_name)
            try:
                # RGB conversion avoids carrying source metadata or GPS into the preview.
                if image.mode not in ("RGB", "L"):
                    image = image.convert("RGB")
                image.save(temp, format="JPEG", quality=82, optimize=True)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _render_html(rows: list[dict[str, str]], thumbnail_map: dict[str, str]) -> str:
    cards: list[str] = []
    for row in rows:
        thumb = thumbnail_map.get(row["photo_id"])
        preview = f'<img loading="lazy" src="{_esc(thumb)}" alt="Miniatura: {_esc(row["file_name"])}">' if thumb else '<div class="no-preview">Podgląd niedostępny</div>'
        flags = ["Brak daty EXIF" if not row["date"] else "Data EXIF dostępna"]
        if row["status"] == "stale":
            flags.append("NIEAKTUALNE — plik nie występuje pod tą samą ścieżką i zawartością")
        elif row["status"] == "preview_unavailable":
            flags.append("Miniatura niedostępna / obraz nieodczytany")
        cards.append(
            '<article class="photo">' + preview + '<div class="details">'
            + f'<h2>{_esc(row["file_name"])}</h2>'
            + f'<p class="path">{_esc(row["relative_path"])}</p>'
            + f'<p><strong>Data EXIF:</strong> {_esc(row["date"] or "brak")}</p>'
            + f'<p class="flags">{_esc(" · ".join(flags))}</p>'
            + f'<p><strong>Decyzja:</strong> {_esc(row["decision"])}</p>'
            + f'<p class="note">{_esc(row["note"])}</p>'
            + f'<code>{_esc(row["photo_id"])}</code></div></article>'
        )
    content = "\n".join(cards) or '<p>Brak zdjęć do przeglądu.</p>'
    return f'''<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kandydaci do ręcznej selekcji</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f4f6f8;color:#182230;font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:1200px;margin:auto;padding:24px}}h1{{font-size:1.7rem}}.intro{{color:#46566a}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}}
.photo{{background:white;border:1px solid #d5dde5;border-radius:12px;overflow:hidden}}img{{display:block;width:100%;height:240px;object-fit:contain;background:#e9edf1}}.no-preview{{height:240px;display:grid;place-items:center;background:#e9edf1;color:#46566a}}
.details{{padding:14px;overflow-wrap:anywhere}}h2{{font-size:1.05rem;margin:0 0 4px}}p{{margin:7px 0}}.path,code{{color:#46566a;font-size:.88rem}}.flags{{color:#7a4d00;font-weight:600}}.note{{white-space:pre-wrap}}
</style></head><body><main><h1>Kandydaci do ręcznej selekcji</h1>
<p class="intro">Lokalny raport offline. To wyłącznie pomoc w przeglądzie: flagi nie oceniają jakości, a decyzje podejmuje użytkownik w CSV. Reject nie usuwa ani nie ukrywa oryginału.</p>
<div class="grid">{content}</div></main></body></html>'''


def run_candidates(source_dir: str | os.PathLike[str], output_dir: str | os.PathLike[str], report_name: str = "photo_candidates") -> tuple[Path, Path]:
    """Create offline HTML and persistent CSV review queue outside source."""
    if not report_name or any(c in report_name for c in "/\\") or report_name in {".", ".."}:
        raise ValueError("Nazwa raportu musi być niepusta i nie może zawierać separatorów ścieżki.")
    try:
        source_root = Path(source_dir).expanduser().resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Nie można odnaleźć folderu źródłowego: {exc}") from exc
    if not source_root.is_dir():
        raise ValueError("Źródło musi być katalogiem.")
    output_root = Path(output_dir).expanduser().resolve(strict=False)
    if _within(output_root, source_root):
        raise ValueError("Folder wyjściowy musi znajdować się poza folderem źródłowym.")
    if output_root.exists() and not output_root.is_dir():
        raise ValueError("Folder wyjściowy wskazuje na plik.")

    csv_path = output_root / f"{report_name}.csv"
    html_path = output_root / f"{report_name}.html"
    old_rows = _read_existing_csv(csv_path)

    errors: list[dict[str, str]] = []
    paths = core._discover_images(source_root, errors)
    heif_ready, heif_note = core._enable_heif()
    found: list[dict[str, Any]] = []
    for path in paths:
        relative = path.relative_to(source_root).as_posix()
        content_hash = _hash_file(path)
        found.append({"path": path, "relative_path": relative, "content_sha256": content_hash,
                      "record": core._inspect_photo(path, source_root, heif_ready, heif_note)})

    # Original relative spelling is always included as a stable tie-breaker
    # for paths that normalize to the same NFC string.
    for item in found:
        item["photo_id"] = _photo_id(item["relative_path"], item["content_sha256"])

    # Refuse an improbable ID collision rather than merging review decisions.
    ids = [item["photo_id"] for item in found]
    if len(ids) != len(set(ids)):
        raise ValueError("Wykryto kolizję photo_id; nie zapisano raportu.")

    output_root.mkdir(parents=True, exist_ok=True)
    thumbnails = output_root / f"{report_name}_thumbnails"
    if thumbnails.exists() and _within(thumbnails.resolve(), source_root):
        raise ValueError("Katalog miniatur wskazuje do folderu źródłowego.")
    thumbnails.mkdir(exist_ok=True)
    if _within(thumbnails.resolve(), source_root):
        raise ValueError("Katalog miniatur musi znajdować się poza folderem źródłowym.")
    rows_by_id = dict(old_rows)
    thumbnail_map: dict[str, str] = {}
    for item in found:
        photo_id = item["photo_id"]
        record = item["record"]
        prior = old_rows.get(photo_id, {})
        thumb_name = f"{photo_id}.jpg"
        thumb_ok = _save_thumbnail(item["path"], thumbnails / thumb_name, heif_ready)
        row = {
            "photo_id": photo_id,
            "content_sha256": item["content_sha256"],
            "relative_path": item["relative_path"],
            "file_name": item["path"].name,
            "date": record["exif_datetime"]["value"] or "",
            "decision": prior.get("decision", "undecided"),
            "note": prior.get("note", ""),
            "status": "current" if thumb_ok else "preview_unavailable",
        }
        rows_by_id[photo_id] = row
        if thumb_ok:
            thumbnail_map[photo_id] = f"{thumbnails.name}/{thumb_name}"

    current_ids = set(ids)
    for photo_id, row in rows_by_id.items():
        if photo_id not in current_ids:
            row["status"] = "stale"
    rows = sorted(rows_by_id.values(), key=lambda row: (row["relative_path"].casefold(), row["relative_path"], row["photo_id"]))

    def write_csv(handle: Any) -> None:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    # CSV was fully validated before any existing review data can be replaced.
    _atomic_text(csv_path, write_csv)
    _atomic_text(html_path, lambda handle: handle.write(_render_html(rows, thumbnail_map)))
    return csv_path, html_path
