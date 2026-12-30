"""Offline candidate contact sheet and persistent manual-review CSV.

This module deliberately emits a small sanitized projection of Stage 1 metadata:
GPS and source-root paths are never serialized.
"""
from __future__ import annotations

import csv
import hashlib
import html
import math
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps, ImageStat

from . import core

DECISIONS = frozenset({"undecided", "keep", "reject"})
CSV_SCHEMA_VERSION = "candidates-v2"
REQUIRED_FIELDS = (
    "photo_id", "content_sha256", "relative_path", "file_name", "date",
    "decision", "note", "status",
)
FIELDS = (*REQUIRED_FIELDS, "duplicate_group", "schema_version")
LEGACY_FIELD_SET = frozenset(REQUIRED_FIELDS)
V2_FIELD_SET = frozenset(FIELDS)
CSV_TEXT_FIELDS = frozenset({"relative_path", "file_name", "date", "note"})
FORMULA_TRIGGERS = ("=", "+", "-", "@")
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _within(path: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath((os.path.normcase(str(path)), os.path.normcase(str(parent)))) == os.path.normcase(str(parent))
    except ValueError:
        return False


def _find_git_root(path: Path) -> Path | None:
    """Return the enclosing Git repository root if path is inside one."""
    for candidate in (path, *path.parents):
        marker = candidate / ".git"
        try:
            if marker.exists() or marker.is_symlink():
                return candidate
        except OSError:
            continue
    return None


def _ensure_outside_git_repo(
    raw_path: str | os.PathLike[str],
    resolved_path: Path,
    *,
    label: str = "Folder wyjściowy",
) -> None:
    logical_path = Path(os.path.abspath(os.fspath(Path(raw_path).expanduser())))
    for candidate in (resolved_path, logical_path):
        repo_root = _find_git_root(candidate)
        if repo_root is not None:
            raise ValueError(
                f"{label} musi znajdować się poza repozytorium Git ({repo_root}), "
                "aby zapobiec przypadkowemu dodaniu raportów i miniatur do repozytorium."
            )


def _is_formula_like(value: str) -> bool:
    if not value:
        return False
    if value[0] in FORMULA_PREFIXES:
        return True
    stripped = value.lstrip()
    return bool(stripped) and stripped[0] in FORMULA_TRIGGERS


def _csv_escape_cell(value: str) -> str:
    """Neutralize spreadsheet formula triggers with a reversible leading apostrophe."""
    if _is_formula_like(value.lstrip("'")):
        return "'" + value
    return value


def _csv_unescape_cell(value: str) -> str:
    """Reverse _csv_escape_cell so paths and notes round-trip without extra quotes."""
    if value.startswith("'") and _is_formula_like(value[1:].lstrip("'")):
        return value[1:]
    return value


def _serialize_csv_row(row: dict[str, str]) -> dict[str, str]:
    serialized = {
        field: _csv_escape_cell(row[field]) if field in CSV_TEXT_FIELDS else row[field]
        for field in FIELDS
    }
    serialized["schema_version"] = CSV_SCHEMA_VERSION
    return serialized


def _copies_label(count: int) -> str:
    mod100 = count % 100
    mod10 = count % 10
    if count == 1:
        return "1 kopia"
    if 2 <= mod10 <= 4 and not 12 <= mod100 <= 14:
        return f"{count} kopie"
    return f"{count} kopii"


def _assign_duplicate_groups(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """Assign stable group IDs to active (non-stale) rows sharing content_sha256."""
    by_hash: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        row["duplicate_group"] = ""
        if row["status"] == "stale":
            continue
        digest = row["content_sha256"]
        if not digest:
            continue
        by_hash.setdefault(digest, []).append(row)

    dup_hashes = sorted(
        (digest for digest, members in by_hash.items() if len(members) > 1),
        key=lambda digest: (
            by_hash[digest][0]["relative_path"].casefold(),
            by_hash[digest][0]["relative_path"],
            digest,
        ),
    )
    prefix_len = 12
    while len({digest[:prefix_len] for digest in dup_hashes}) < len(dup_hashes) and prefix_len < 64:
        prefix_len += 4

    groups: dict[str, list[dict[str, str]]] = {}
    for digest in dup_hashes:
        group_id = f"dup-{digest[:prefix_len]}"
        members = by_hash[digest]
        for row in members:
            row["duplicate_group"] = group_id
        groups[group_id] = members
    return groups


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
            fieldnames = reader.fieldnames
            if fieldnames is None:
                raise ValueError("brak nagłówka CSV")
            field_set = set(fieldnames)
            if len(fieldnames) != len(field_set):
                raise ValueError("zduplikowane kolumny w nagłówku CSV")
            if field_set == V2_FIELD_SET:
                has_schema_version = True
            elif field_set == LEGACY_FIELD_SET:
                has_schema_version = False
            else:
                missing_legacy = sorted(LEGACY_FIELD_SET - field_set)
                if missing_legacy:
                    raise ValueError(f"brak wymaganych kolumn: {', '.join(missing_legacy)}")
                extra_columns = sorted(field_set - V2_FIELD_SET)
                if extra_columns:
                    rendered = ", ".join(repr(column) for column in extra_columns)
                    raise ValueError(f"nieobsługiwane dodatkowe kolumny: {rendered}")
                missing_v2 = sorted(V2_FIELD_SET - field_set)
                raise ValueError(
                    f"niekompletny schemat CSV (brakujące kolumny dla {CSV_SCHEMA_VERSION}: {', '.join(missing_v2)})"
                )
            existing: dict[str, dict[str, str]] = {}
            for line_number, row in enumerate(reader, start=2):
                if None in row or any(row.get(field) is None for field in reader.fieldnames):
                    raise ValueError(f"nieprawidłowa liczba pól w wierszu {line_number}")
                if has_schema_version and row["schema_version"] != CSV_SCHEMA_VERSION:
                    raise ValueError(
                        f"nieobsługiwana wersja formatu CSV w wierszu {line_number}: {row['schema_version']!r}"
                    )
                photo_id = row["photo_id"]
                if not photo_id or photo_id in existing or _is_formula_like(photo_id):
                    raise ValueError(f"pusty, niebezpieczny lub powtórzony photo_id w wierszu {line_number}")
                if _is_formula_like(row["content_sha256"]):
                    raise ValueError(f"nieprawidłowy content_sha256 w wierszu {line_number}")
                if row["decision"] not in DECISIONS:
                    raise ValueError(f"nieprawidłowa decyzja w wierszu {line_number}: {row['decision']!r}")
                parsed = {
                    field: (
                        _csv_unescape_cell(row[field])
                        if has_schema_version and field in CSV_TEXT_FIELDS
                        else row[field]
                    )
                    for field in REQUIRED_FIELDS
                }
                parsed["duplicate_group"] = ""
                parsed["schema_version"] = CSV_SCHEMA_VERSION
                existing[photo_id] = parsed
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


def _render_html(
    rows: list[dict[str, str]],
    thumbnail_map: dict[str, str],
    duplicate_groups: dict[str, list[dict[str, str]]] | None = None,
) -> str:
    groups = duplicate_groups or {}
    dup_file_count = sum(len(members) for members in groups.values())
    stale_count = sum(1 for row in rows if row["status"] == "stale")
    active_count = len(rows) - stale_count
    dup_summary = (
        f"Grupy dokładnych duplikatów: {len(groups)} (pliki: {dup_file_count})"
        if groups
        else "Dokładne duplikaty: brak"
    )

    duplicates_section = ""
    if groups:
        group_blocks: list[str] = []
        for group_id, members in groups.items():
            digest = members[0]["content_sha256"]
            items_html = "".join(
                f'<li><a href="#{_esc(member["photo_id"])}">{_esc(member["relative_path"])}</a> '
                f'<span class="dup-meta">(decyzja: {_esc(member["decision"])}, <code>{_esc(member["photo_id"])}</code>)</span></li>'
                for member in members
            )
            group_blocks.append(
                f'<div class="dup-group" id="group-{_esc(group_id)}">'
                f'<p class="dup-heading"><strong>{_esc(group_id)}</strong> — {_esc(_copies_label(len(members)))} '
                f'<code>SHA-256: {_esc(digest)}</code></p>'
                f'<ul>{items_html}</ul></div>'
            )
        duplicates_section = (
            '<section class="duplicates" aria-label="Dokładne duplikaty">'
            '<h2>Dokładne duplikaty (identyczny SHA-256)</h2>'
            '<p class="dup-intro">Każda ścieżka zachowuje osobny wiersz i osobny <code>photo_id</code>. '
            'Oznaczenie duplikatu jest wyłącznie informacją techniczną i nie ustawia automatycznie '
            '<code>keep</code> ani <code>reject</code>.</p>'
            + "\n".join(group_blocks)
            + "</section>"
        )

    cards: list[str] = []
    for row in rows:
        thumb = thumbnail_map.get(row["photo_id"])
        preview = f'<img loading="lazy" src="{_esc(thumb)}" alt="Miniatura: {_esc(row["file_name"])}">' if thumb else '<div class="no-preview">Podgląd niedostępny</div>'
        flags = ["Brak daty EXIF" if not row["date"] else "Data EXIF dostępna"]
        if row["status"] == "stale":
            flags.append("NIEAKTUALNE — plik nie występuje pod tą samą ścieżką i zawartością")
        elif row["status"] == "preview_unavailable":
            flags.append("Miniatura niedostępna / obraz nieodczytany")
        dup_group = row.get("duplicate_group", "")
        dup_badge = ""
        article_class = "photo"
        dup_attr = ""
        if dup_group:
            article_class = "photo is-duplicate"
            dup_attr = f' data-duplicate-group="{_esc(dup_group)}"'
            dup_count = len(groups.get(dup_group, ()))
            count_note = f", {_copies_label(dup_count)}" if dup_count else ""
            dup_badge = (
                f'<p class="dup-badge"><a href="#group-{_esc(dup_group)}">'
                f'Dokładny duplikat · {_esc(dup_group)}{_esc(count_note)} (identyczny SHA-256)</a></p>'
            )
        cards.append(
            f'<article class="{article_class}" id="{_esc(row["photo_id"])}"{dup_attr}>' + preview + '<div class="details">'
            + dup_badge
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
main{{max-width:1200px;margin:auto;padding:24px}}h1{{font-size:1.7rem}}.intro,.summary{{color:#46566a}}.summary{{font-weight:600;margin-top:0}}
.duplicates{{background:#eef5fb;border:1px solid #b8d4ec;border-radius:12px;padding:16px;margin:18px 0 22px}}
.duplicates h2{{font-size:1.15rem;margin:0 0 6px;color:#123d60}}.dup-intro{{margin:0 0 12px;color:#334e68;font-size:.94rem}}
.dup-group{{background:#fff;border:1px solid #c7dcef;border-radius:8px;padding:10px 12px;margin-top:10px;overflow-wrap:anywhere}}
.dup-heading{{margin:0 0 6px}}.dup-group ul{{margin:0;padding-left:20px}}.dup-meta{{color:#46566a;font-size:.88rem}}
a{{color:#124e7d}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px}}
.photo{{background:white;border:1px solid #d5dde5;border-radius:12px;overflow:hidden}}.photo.is-duplicate{{border-left:4px solid #1b5e91}}
img{{display:block;width:100%;height:240px;object-fit:contain;background:#e9edf1}}.no-preview{{height:240px;display:grid;place-items:center;background:#e9edf1;color:#46566a}}
.details{{padding:14px;overflow-wrap:anywhere}}h2{{font-size:1.05rem;margin:0 0 4px}}p{{margin:7px 0}}.path,code{{color:#46566a;font-size:.88rem}}.flags{{color:#7a4d00;font-weight:600}}.note{{white-space:pre-wrap}}
.dup-badge{{margin:0 0 8px}}.dup-badge a{{display:inline-block;background:#e1effa;color:#0f3f66;border:1px solid #a9cbe8;border-radius:999px;padding:2px 10px;font-size:.84rem;font-weight:600;text-decoration:none}}
</style></head><body><main><h1>Kandydaci do ręcznej selekcji</h1>
<p class="intro">Lokalny raport offline. To wyłącznie pomoc w przeglądzie: flagi nie oceniają jakości, a decyzje podejmuje użytkownik w CSV. Reject nie usuwa ani nie ukrywa oryginału.</p>
<p class="summary">{_esc(f"Pozycje: {len(rows)} · Aktywne: {active_count} · Nieaktualne: {stale_count} · {dup_summary}")}</p>
{duplicates_section}
<div class="grid">{content}</div></main></body></html>'''


def _technical_photo_score(path: Path) -> float:
    """Fast local sharpness/exposure proxy for balanced Vision preselections."""
    try:
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("L")
            try:
                image.thumbnail((192, 144), Image.Resampling.LANCZOS)
                stats = ImageStat.Stat(image)
                mean = stats.mean[0]
                spread = stats.stddev[0]
                edges = image.filter(ImageFilter.FIND_EDGES)
                try:
                    edge = ImageStat.Stat(edges).mean[0]
                finally:
                    edges.close()
                # Reward detail and contrast; gently penalize near-black/near-white exposure.
                exposure_penalty = abs(mean - 128.0) / 128.0
                return edge * 1.8 + spread * 0.15 - exposure_penalty * 12.0
            finally:
                image.close()
    except (OSError, ValueError, Image.DecompressionBombError):
        return float("-inf")


def _pinned_set(photos: list[dict[str, Any]], pinned_ids: Any) -> frozenset[str]:
    """Pinned ids that actually exist in `photos`; unknown ids are ignored."""
    if not pinned_ids:
        return frozenset()
    known = {photo["photo_id"] for photo in photos}
    return frozenset(photo_id for photo_id in pinned_ids if photo_id in known)


def _legacy_select_vision_candidates(
    photos: list[dict[str, Any]],
    moments: dict[str, Any] | None,
    *,
    max_photos: int,
    preview_root: Path,
    pinned_ids: Any = None,
) -> list[dict[str, Any]]:
    """Legacy lexical/technical selector, intentionally unchanged for fallback.

    Pinned photos are removed from the pool before any queue is built, so they
    never consume episode/burst turns and never appear twice.
    """
    if isinstance(max_photos, bool) or not isinstance(max_photos, int) or max_photos < 0:
        raise ValueError("max_vision_photos musi być liczbą całkowitą nie mniejszą niż 0.")
    pinned = _pinned_set(photos, pinned_ids)
    if pinned:
        if max_photos == 0:
            return list(photos)
        unpinned = [photo for photo in photos if photo["photo_id"] not in pinned]
        rest = _legacy_select_vision_candidates(
            unpinned, moments, max_photos=max_photos, preview_root=preview_root,
        )
        keep = pinned | {photo["photo_id"] for photo in rest}
        return [photo for photo in photos if photo["photo_id"] in keep]
    if max_photos == 0 or max_photos >= len(photos):
        return list(photos)
    by_id = {photo["photo_id"]: photo for photo in photos}
    episodes = (moments or {}).get("episodes", [])
    queues: list[list[dict[str, Any]]] = []
    seen: set[str] = set()
    for episode in episodes if isinstance(episodes, list) else []:
        if not isinstance(episode, dict):
            continue
        burst_groups = episode.get("bursts", [])
        burst_queues: list[list[dict[str, Any]]] = []
        for burst in burst_groups if isinstance(burst_groups, list) else []:
            ids = burst.get("photo_ids", []) if isinstance(burst, dict) else []
            members = [by_id[photo_id] for photo_id in ids if photo_id in by_id and photo_id not in seen]
            for photo in members:
                seen.add(photo["photo_id"])
            members.sort(key=lambda photo: (
                -_technical_photo_score(preview_root / f"{photo['photo_id']}.jpg"),
                str(photo.get("relative_path", "")).casefold(),
                str(photo.get("relative_path", "")),
            ))
            if members:
                burst_queues.append(members)
        # Interleave bursts so repeated near-identical frames do not dominate.
        episode_queue: list[dict[str, Any]] = []
        depth = 0
        while any(depth < len(queue) for queue in burst_queues):
            for queue in burst_queues:
                if depth < len(queue):
                    episode_queue.append(queue[depth])
            depth += 1
        if episode_queue:
            queues.append(episode_queue)
    leftovers = [photo for photo in photos if photo["photo_id"] not in seen]
    leftovers.sort(key=lambda photo: (
        -_technical_photo_score(preview_root / f"{photo['photo_id']}.jpg"),
        str(photo.get("relative_path", "")).casefold(),
        str(photo.get("relative_path", "")),
    ))
    if leftovers:
        queues.append(leftovers)

    if len(queues) > max_photos:
        # If even one-per-moment exceeds the budget, sample moments across the
        # full timeline rather than biasing selection toward the beginning.
        positions = [min(len(queues) - 1, int((index + 0.5) * len(queues) / max_photos)) for index in range(max_photos)]
        return [queues[position][0] for position in positions]

    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < max_photos and any(depth < len(queue) for queue in queues):
        for queue in queues:
            if len(selected) >= max_photos:
                break
            if depth < len(queue):
                selected.append(queue[depth])
        depth += 1
    return selected


def _cosine(left: Any, right: Any) -> float:
    try:
        a = left.tolist() if hasattr(left, "tolist") else list(left)
        b = right.tolist() if hasattr(right, "tolist") else list(right)
        if len(a) != len(b) or not a:
            return -1.0
        dot = sum(float(x) * float(y) for x, y in zip(a, b))
        norm_a = sum(float(x) ** 2 for x in a) ** 0.5
        norm_b = sum(float(y) ** 2 for y in b) ** 0.5
        return dot / (norm_a * norm_b) if norm_a and norm_b else -1.0
    except (TypeError, ValueError, OverflowError):
        return -1.0


def select_vision_candidates(
    photos: list[dict[str, Any]],
    moments: dict[str, Any] | None,
    *,
    max_photos: int,
    preview_root: Path,
    embeddings: dict[str, Any] | None = None,
    duplicate_threshold: float = 0.94,
    pinned_ids: Any = None,
) -> list[dict[str, Any]]:
    """Select strong and visually diverse frames; absent vectors preserve legacy output.

    Pinned photos are always returned and sit outside the `max_photos` budget.
    They seed the similarity array (so near-duplicates are suppressed) but do
    not count toward episode or burst quotas. Without pins the output is unchanged.
    """
    if isinstance(max_photos, bool) or not isinstance(max_photos, int) or max_photos < 0:
        raise ValueError("max_vision_photos musi być liczbą całkowitą nie mniejszą niż 0.")
    if isinstance(duplicate_threshold, bool) or not isinstance(duplicate_threshold, (int, float)) or not 0.0 <= duplicate_threshold <= 1.0:
        raise ValueError("duplicate_threshold musi być liczbą z zakresu 0–1.")
    pinned = _pinned_set(photos, pinned_ids)
    if not embeddings:
        return _legacy_select_vision_candidates(
            photos, moments, max_photos=max_photos, preview_root=preview_root, pinned_ids=pinned,
        )
    if not pinned:
        if max_photos == 0 or max_photos >= len(photos):
            return list(photos)
        return _mmr_select(
            photos, photos, moments, max_photos=max_photos, preview_root=preview_root,
            embeddings=embeddings, duplicate_threshold=duplicate_threshold,
        )
    if max_photos == 0 or max_photos >= len(photos) - len(pinned):
        return list(photos)
    unpinned = [photo for photo in photos if photo["photo_id"] not in pinned]
    rest = _mmr_select(
        photos, unpinned, moments, max_photos=max_photos, preview_root=preview_root,
        embeddings=embeddings, duplicate_threshold=duplicate_threshold, seed_ids=pinned,
    )
    keep = pinned | {photo["photo_id"] for photo in rest}
    return [photo for photo in photos if photo["photo_id"] in keep]


def _mmr_select(
    photos: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    moments: dict[str, Any] | None,
    *,
    max_photos: int,
    preview_root: Path,
    embeddings: dict[str, Any],
    duplicate_threshold: float,
    seed_ids: Any = (),
) -> list[dict[str, Any]]:
    """MMR over `candidates`. `photos` is the full pool used for vectors and episode mapping.

    `seed_ids` (already in `photos`) only update the similarity array; they are not
    returned and do not touch episode or burst counters.
    """
    by_id = {photo["photo_id"]: photo for photo in photos}
    episode_for: dict[str, str] = {}
    burst_for: dict[str, str] = {}
    episodes = (moments or {}).get("episodes", [])
    for episode_index, episode in enumerate(episodes if isinstance(episodes, list) else []):
        if not isinstance(episode, dict):
            continue
        episode_id = str(episode.get("moment_id") or f"episode-{episode_index}")
        for photo_id in episode.get("photo_ids", []):
            if photo_id in by_id:
                episode_for.setdefault(photo_id, episode_id)
        for burst_index, burst in enumerate(episode.get("bursts", [])):
            if not isinstance(burst, dict):
                continue
            burst_id = str(burst.get("burst_id") or burst_index)
            for photo_id in burst.get("photo_ids", []):
                if photo_id in by_id:
                    burst_for.setdefault(photo_id, f"{episode_id}:{burst_id}")
    for photo in photos:
        photo_id = photo["photo_id"]
        episode_for.setdefault(photo_id, f"unassigned:{photo_id}")
        burst_for.setdefault(photo_id, f"single:{photo_id}")

    technical = {
        photo["photo_id"]: _technical_photo_score(preview_root / f"{photo['photo_id']}.jpg")
        for photo in photos
    }
    finite_scores = [score for score in technical.values() if score != float("-inf")]
    low, high = (min(finite_scores), max(finite_scores)) if finite_scores else (0.0, 0.0)
    tech_norm = {
        photo_id: (0.5 if score == float("-inf") or high == low else max(0.0, min(1.0, (score - low) / (high - low))))
        for photo_id, score in technical.items()
    }
    # Normalize every embedding once. Similarity to the selected set is then
    # maintained incrementally instead of re-scanning every selected vector at
    # every MMR iteration.
    normalized_vectors: dict[str, list[float] | None] = {}
    vector_dimensions: set[int] = set()
    for photo in photos:
        photo_id = photo["photo_id"]
        raw_vector = embeddings.get(photo_id)
        if raw_vector is None:
            normalized_vectors[photo_id] = None
            continue
        try:
            values = raw_vector.tolist() if hasattr(raw_vector, "tolist") else list(raw_vector)
            values = [float(value) for value in values]
            if not values or not all(math.isfinite(value) for value in values):
                normalized_vectors[photo_id] = None
                continue
            norm = math.sqrt(sum(value * value for value in values))
            if not math.isfinite(norm) or norm == 0:
                normalized_vectors[photo_id] = None
                continue
            normalized = [value / norm for value in values]
        except (TypeError, ValueError, OverflowError):
            normalized_vectors[photo_id] = None
            continue
        normalized_vectors[photo_id] = normalized
        vector_dimensions.add(len(normalized))

    vector_ids = [photo["photo_id"] for photo in photos if normalized_vectors.get(photo["photo_id"]) is not None]
    vector_row_for = {photo_id: row for row, photo_id in enumerate(vector_ids)}
    vector_matrix = None
    max_similarity_array = None
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and len(vector_dimensions) <= 1 and vector_ids:
        # The matrix contains unit vectors. Each MMR choice costs one BLAS
        # matrix-vector product, regardless of how many frames were selected.
        vector_matrix = np.asarray([normalized_vectors[photo_id] for photo_id in vector_ids], dtype=np.float64)
        max_similarity_array = np.full(len(vector_ids), -1.0, dtype=np.float64)

    pending = list(candidates)
    chosen: list[dict[str, Any]] = []
    max_similarity = {photo["photo_id"]: -1.0 for photo in photos}
    episode_counts: dict[str, int] = {}

    def absorb(photo_id: str) -> None:
        """Fold one frame's vector into the similarity array; no episode/burst bookkeeping."""
        new_vector = normalized_vectors.get(photo_id)
        if new_vector is None:
            return
        if vector_matrix is not None and max_similarity_array is not None:
            row = vector_row_for[photo_id]
            similarities = vector_matrix @ vector_matrix[row]
            np.maximum(max_similarity_array, similarities, out=max_similarity_array)
            for index, other_id in enumerate(vector_ids):
                max_similarity[other_id] = float(max_similarity_array[index])
            return
        for other in pending:
            other_id = other["photo_id"]
            other_vector = normalized_vectors.get(other_id)
            if other_vector is None:
                continue
            similarity = (
                sum(left * right for left, right in zip(other_vector, new_vector))
                if len(other_vector) == len(new_vector)
                else -1.0
            )
            max_similarity[other_id] = max(max_similarity[other_id], similarity)

    def add_selected(candidate: dict[str, Any]) -> None:
        photo_id = candidate["photo_id"]
        chosen.append(candidate)
        episode_id = episode_for[photo_id]
        episode_counts[episode_id] = episode_counts.get(episode_id, 0) + 1
        absorb(photo_id)

    seeds = set(seed_ids or ())
    for photo in photos:
        if photo["photo_id"] in seeds:
            absorb(photo["photo_id"])

    while pending and len(chosen) < max_photos:
        unique_candidates: list[tuple[float, int, dict[str, Any], float]] = []
        duplicates: list[dict[str, Any]] = []
        for order, candidate in enumerate(pending):
            photo_id = candidate["photo_id"]
            vector = embeddings.get(photo_id)
            similarity = max_similarity[photo_id] if vector is not None else -1.0
            if vector is not None and similarity >= duplicate_threshold:
                duplicates.append(candidate)
                continue
            novelty = max(0.0, min(1.0, 1.0 - similarity)) if similarity >= 0 else 0.5
            episode_count = episode_counts.get(episode_for[photo_id], 0)
            # MMR blends normalized sharpness/exposure with visual novelty,
            # while gently balancing representation across temporal episodes.
            score = 0.38 * tech_norm[photo_id] + 0.62 * novelty + 0.12 / (episode_count + 1)
            unique_candidates.append((score, -order, candidate, similarity))
        if unique_candidates:
            _score, _order, best, _similarity = max(unique_candidates, key=lambda item: (item[0], item[1]))
            pending.remove(best)
            add_selected(best)
            continue
        if not duplicates:
            break
        # Only relax duplicate suppression after every remaining candidate is
        # a visual duplicate, to fill the requested budget when needed.
        candidate = duplicates[0]
        pending.remove(candidate)
        add_selected(candidate)
    return chosen


def run_candidates(source_dir: str | os.PathLike[str], output_dir: str | os.PathLike[str], report_name: str = "photo_candidates") -> tuple[Path, Path]:
    """Create offline HTML and persistent CSV review queue outside source and Git repos."""
    if (
        not report_name
        or not report_name.strip()
        or any(c in report_name for c in "/\\\0:")
        or report_name in {".", ".."}
    ):
        raise ValueError("Nazwa raportu musi być niepusta i nie może zawierać separatorów ścieżki ani znaków ':' / NUL.")
    try:
        source_root = Path(source_dir).expanduser().resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Nie można odnaleźć folderu źródłowego: {exc}") from exc
    if not source_root.is_dir():
        raise ValueError("Źródło musi być katalogiem.")
    output_root = Path(output_dir).expanduser().resolve(strict=False)
    if _within(output_root, source_root):
        raise ValueError("Folder wyjściowy musi znajdować się poza folderem źródłowym.")
    _ensure_outside_git_repo(output_dir, output_root)
    if output_root.exists() and not output_root.is_dir():
        raise ValueError("Folder wyjściowy wskazuje na plik.")

    csv_path = output_root / f"{report_name}.csv"
    html_path = output_root / f"{report_name}.html"
    old_rows = _read_existing_csv(csv_path)

    errors: list[dict[str, str]] = []
    paths = core._discover_images(source_root, errors)
    if errors:
        details = "; ".join(
            f"{item.get('relative_path', '.')}: {item.get('error', '')}" if isinstance(item, dict) else str(item)
            for item in errors[:5]
        )
        extra = f" (i {len(errors) - 5} więcej)" if len(errors) > 5 else ""
        raise OSError(
            f"Przerwano z powodu niekompletnego skanowania źródła (liczba błędów: {len(errors)}): "
            f"{details}{extra}. Raporty CSV i HTML nie zostały utworzone ani zmienione."
        )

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

    thumbnails = output_root / f"{report_name}_thumbnails"
    if thumbnails.exists() or thumbnails.is_symlink():
        resolved_thumbnails = thumbnails.resolve(strict=False)
        if _within(resolved_thumbnails, source_root):
            raise ValueError("Katalog miniatur wskazuje do folderu źródłowego.")
        _ensure_outside_git_repo(thumbnails, resolved_thumbnails, label="Katalog miniatur")
    output_root.mkdir(parents=True, exist_ok=True)
    thumbnails.mkdir(exist_ok=True)
    resolved_thumbnails = thumbnails.resolve(strict=False)
    if _within(resolved_thumbnails, source_root):
        raise ValueError("Katalog miniatur musi znajdować się poza folderem źródłowym.")
    _ensure_outside_git_repo(thumbnails, resolved_thumbnails, label="Katalog miniatur")

    rows_by_id = {photo_id: dict(row) for photo_id, row in old_rows.items()}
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
            "duplicate_group": "",
            "schema_version": CSV_SCHEMA_VERSION,
        }
        rows_by_id[photo_id] = row
        if thumb_ok:
            thumbnail_map[photo_id] = f"{thumbnails.name}/{thumb_name}"

    current_ids = set(ids)
    for photo_id, row in rows_by_id.items():
        if photo_id not in current_ids:
            row["status"] = "stale"
    rows = sorted(rows_by_id.values(), key=lambda row: (row["relative_path"].casefold(), row["relative_path"], row["photo_id"]))
    duplicate_groups = _assign_duplicate_groups(rows)

    def write_csv(handle: Any) -> None:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(_serialize_csv_row(row) for row in rows)

    # CSV was fully validated before any existing review data can be replaced.
    _atomic_text(csv_path, write_csv)
    _atomic_text(html_path, lambda handle: handle.write(_render_html(rows, thumbnail_map, duplicate_groups)))
    return csv_path, html_path
