"""In-memory, EXIF-free storyboard visual-review candidate thumbnails."""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any, Callable, Collection, Sequence

from PIL import Image, ImageOps


@dataclass(frozen=True)
class VisualCandidate:
    """One aliasable photo/video scene from the validated text-only draft."""

    alias: str
    photo_id: str
    media_type: str
    scene: dict[str, Any]
    media: dict[str, Any]
    moment_id: str | None
    vision_notes: str
    image_bytes: bytes | None

    @property
    def has_image(self) -> bool:
        return self.image_bytes is not None


@dataclass(frozen=True)
class VisualReviewPackage:
    candidates: tuple[VisualCandidate, ...]
    alias_to_photo_id: dict[str, str]
    photo_id_to_alias: dict[str, str]
    thumbnail_count: int
    thumbnails_bytes: int
    candidates_without_preview: int

    @property
    def thumbnails_kb(self) -> float:
        return self.thumbnails_bytes / 1024.0

    @property
    def available_thumbnail_count(self) -> int:
        return self.thumbnail_count


def _encode_thumbnail_jpeg(image_bytes: bytes, max_edge_px: int) -> bytes:
    """Orient, resize, and re-encode a JPEG without carrying any source metadata."""
    if not isinstance(max_edge_px, int) or isinstance(max_edge_px, bool) or not 1 <= max_edge_px <= 512:
        raise ValueError("max_edge_px musi być liczbą całkowitą z zakresu 1–512.")
    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("Brak bajtów obrazu.")

    with Image.open(BytesIO(image_bytes)) as opened:
        opened.load()
        oriented = ImageOps.exif_transpose(opened)
        try:
            has_alpha = oriented.mode in {"RGBA", "LA"} or "transparency" in oriented.info
            if has_alpha:
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                try:
                    background.alpha_composite(rgba)
                    thumbnail = background.convert("RGB")
                finally:
                    rgba.close()
                    background.close()
            else:
                thumbnail = oriented.convert("RGB")
            try:
                thumbnail.thumbnail((max_edge_px, max_edge_px), Image.Resampling.LANCZOS)
                thumbnail.info.clear()
                output = BytesIO()
                thumbnail.save(output, format="JPEG", quality=85, optimize=True, exif=b"")
                return output.getvalue()
            finally:
                thumbnail.close()
        finally:
            if oriented is not opened:
                oriented.close()


def evenly_spaced_indexes(count: int, keep: int) -> list[int]:
    """Deterministic, order-preserving pick of `keep` evenly spread positions out of `count`.

    Shared by the Step 1 package, the Step 2 hard-protection and the `_trim` fallback so that
    all three choose the same kind of subset. Returns every position when keep >= count.
    """
    if keep <= 0 or count <= 0:
        return []
    if keep >= count:
        return list(range(count))
    if keep == 1:
        return [0]
    return sorted({round(index * (count - 1) / (keep - 1)) for index in range(keep)})


def build_visual_review_package(
    stage_one_scenes: Sequence[dict[str, Any]],
    media_by_id: dict[str, dict[str, Any]],
    vision_notes_by_id: dict[str, str],
    *,
    max_candidates: int,
    thumbnail_px: int,
    photo_bytes_loader: Callable[[dict[str, Any]], bytes | None],
    video_bytes_loader: Callable[[dict[str, Any]], bytes | None],
    moment_by_photo_id: dict[str, str] | None = None,
    pinned_photo_ids: Collection[str] | None = None,
) -> VisualReviewPackage:
    """Build stable C01..CN aliases and keep all generated JPEGs in memory.

    ``photo_bytes_loader`` and ``video_bytes_loader`` are expected to reuse the
    project's existing Vision preview/frame helpers. Any unreadable/missing item
    remains a text-only candidate rather than aborting storyboard generation.
    Title cards are intentionally excluded from candidate aliases and limits.

    ``pinned_photo_ids`` (user pins for a new storyboard) are kept first. When they alone exceed
    ``max_candidates`` an evenly spread subset is kept; otherwise the free slots take the first
    unpinned scenes. Without pins the package is the first ``max_candidates`` scenes, as before.
    """
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError("max_candidates musi być dodatnią liczbą całkowitą.")
    if isinstance(thumbnail_px, bool) or not isinstance(thumbnail_px, int) or not 1 <= thumbnail_px <= 512:
        raise ValueError("thumbnail_px musi być liczbą całkowitą z zakresu 1–512.")

    candidates: list[VisualCandidate] = []
    alias_to_photo_id: dict[str, str] = {}
    photo_id_to_alias: dict[str, str] = {}
    seen_photo_ids: set[str] = set()
    total_bytes = 0

    eligible: list[dict[str, Any]] = []
    for raw_scene in stage_one_scenes:
        if not isinstance(raw_scene, dict) or raw_scene.get("scene_type", "photo") not in {"photo", "video"}:
            continue
        photo_id = raw_scene.get("photo_id")
        if not isinstance(photo_id, str) or not photo_id or photo_id in seen_photo_ids:
            continue
        media = media_by_id.get(photo_id)
        if not isinstance(media, dict):
            continue
        media_type = "video" if media.get("media_type") == "video" else "photo"
        if media_type == "video" and raw_scene.get("scene_type") != "video":
            continue
        seen_photo_ids.add(photo_id)
        eligible.append(raw_scene)

    pinned = set(pinned_photo_ids or ())
    pinned_positions = [index for index, scene in enumerate(eligible) if scene["photo_id"] in pinned]
    if pinned and len(eligible) > max_candidates:
        if len(pinned_positions) > max_candidates:
            keep_positions = {pinned_positions[index] for index in evenly_spaced_indexes(len(pinned_positions), max_candidates)}
        else:
            pinned_set = set(pinned_positions)
            free_slots = max_candidates - len(pinned_positions)
            unpinned = [index for index in range(len(eligible)) if index not in pinned_set]
            keep_positions = pinned_set | set(unpinned[:free_slots])
        selected_scenes = [eligible[index] for index in sorted(keep_positions)]
    else:
        selected_scenes = eligible[:max_candidates]

    for raw_scene in selected_scenes:
        photo_id = raw_scene["photo_id"]
        media = media_by_id[photo_id]
        media_type = "video" if media.get("media_type") == "video" else "photo"

        image: bytes | None = None
        try:
            raw_bytes = video_bytes_loader(media) if media_type == "video" else photo_bytes_loader(media)
            if isinstance(raw_bytes, bytes) and raw_bytes:
                image = _encode_thumbnail_jpeg(raw_bytes, thumbnail_px)
        except Exception:
            # Missing sources, unsupported codecs, and corrupt frames are an
            # expected degraded path. Do not expose filenames or byte payloads.
            image = None

        alias = f"C{len(candidates) + 1:02d}"
        note = vision_notes_by_id.get(photo_id, "")
        if not isinstance(note, str):
            note = ""
        moment_id = (moment_by_photo_id or {}).get(photo_id)
        candidates.append(VisualCandidate(
            alias=alias,
            photo_id=photo_id,
            media_type=media_type,
            scene=dict(raw_scene),
            media=dict(media),
            moment_id=moment_id if isinstance(moment_id, str) else None,
            vision_notes=note[:600],
            image_bytes=image,
        ))
        alias_to_photo_id[alias] = photo_id
        photo_id_to_alias[photo_id] = alias
        if image is not None:
            total_bytes += len(image)

    thumbnail_count = sum(candidate.has_image for candidate in candidates)
    return VisualReviewPackage(
        candidates=tuple(candidates),
        alias_to_photo_id=alias_to_photo_id,
        photo_id_to_alias=photo_id_to_alias,
        thumbnail_count=thumbnail_count,
        thumbnails_bytes=total_bytes,
        candidates_without_preview=len(candidates) - thumbnail_count,
    )
