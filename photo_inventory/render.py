"""Deterministic local video renderer using Pillow and the FFmpeg executables.

The renderer reads the project manifest, original images, and a validated
storyboard without modifying any of them. All intermediate images are created
in a temporary directory and the completed MP4 is atomically placed at the
requested output path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Callable, TextIO

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps, ImageStat

MANIFEST_SCHEMA = "photo-story-manifest-v1"
STORYBOARD_SCHEMA = "storyboard-v1"
PHOTO_ID_RE = re.compile(r"^[0-9a-f]{12}$")
PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$", flags=re.ASCII)
AUDIO_EXTENSIONS = frozenset({".mp3", ".wav", ".m4a", ".aac", ".flac"})
VIDEO_PRESETS = frozenset({"ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"})
XFADE_TRANSITIONS = frozenset({
    "fade", "wipeleft", "wiperight", "wipeup", "wipedown", "slideleft", "slideright",
    "slideup", "slidedown", "smoothleft", "smoothright", "smoothup", "smoothdown",
    "circlecrop", "circleopen", "circleclose", "vertopen", "vertclose", "horzopen", "horzclose",
    "dissolve", "pixelize", "diagtl", "diagtr", "diagbl", "diagbr", "hlslice",
    "hrslice", "vuslice", "vdslice", "hblur", "fadeblack", "fadewhite", "fadegrays",
    "rectcrop", "distance", "radial", "wipetl", "wipetr", "wipebl", "wipebr",
    "squeezeh", "squeezev", "zoomin", "fadefast",
    "fadeslow", "hlwind", "hrwind", "vuwind", "vdwind", "coverleft", "coverright",
    "coverup", "coverdown", "revealleft", "revealright", "revealup", "revealdown",
})


class RenderError(RuntimeError):
    """An invalid project, config, or local rendering environment."""


@dataclass(frozen=True)
class RenderProfile:
    name: str
    width: int
    height: int
    fps: int
    preset: str
    crf: int
    audio_bitrate: str


@dataclass(frozen=True)
class RenderConfig:
    portrait_background: str = "blur"
    caption_style: str = "cinema"
    font_path: str | None = None
    subtitle: str | None = None
    year: str | None = None
    transition_s: float = 1.0
    transitions: tuple[str, ...] = ("fade", "smoothleft", "fade", "smoothright")
    ken_burns_zoom: float = 0.18
    ken_burns_pan: float = 0.72
    ken_burns_supersample: int = 2
    credits_scroll_px_per_s: float = 70.0
    intro_duration_s: float = 3.0
    first_scene_fade_in_s: float = 1.5
    last_scene_fade_out_s: float = 2.0
    pre_credits_black_s: float = 1.0
    credits_duration_s: float = 6.0
    credit_seconds_per_line: float = 0.7
    outro_duration_s: float = 3.0
    music_fade_in_s: float = 1.0
    music_fade_out_s: float = 2.8
    music_volume: float = 0.2
    music_crossfade_s: float = 0.5
    include_credits: bool = True
    threads: int = 0
    profiles: dict[str, RenderProfile] | None = None


@dataclass(frozen=True)
class RenderScene:
    scene_order: int
    photo_id: str
    caption: str
    duration_s: float
    image_path: Path
    relative_path: str
    image_width: int
    image_height: int

    @property
    def orientation(self) -> str:
        return "portrait" if self.image_height > self.image_width else "landscape"


@dataclass(frozen=True)
class CreditsSection:
    heading: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class CreditsData:
    subtitle: str | None
    year: str | None
    sections: tuple[CreditsSection, ...]


@dataclass(frozen=True)
class CreditRow:
    kind: str
    text: str


@dataclass(frozen=True)
class CreditsLayout:
    rows: tuple[CreditRow, ...]
    wrapped_rows: tuple[tuple[str, tuple[str, ...]], ...]
    image_height: int
    line_count: int


@dataclass(frozen=True)
class AudioTrack:
    path: Path
    duration_s: float
    sample_rate: int | None = None


@dataclass(frozen=True)
class MusicPlan:
    tracks: tuple[AudioTrack, ...]
    duration_s: float
    from_directory: bool
    crossfade_s: float

    def loops_for(self, video_duration_s: float) -> bool:
        return self.duration_s + 1e-6 < video_duration_s


@dataclass(frozen=True)
class TimelineSegment:
    label: str
    kind: str
    start_frame: int
    duration_frames: int
    input_frames: int
    scene: RenderScene | None = None
    motion_index: int | None = None


@dataclass(frozen=True)
class TimelineTransition:
    after_label: str
    before_label: str
    offset_frame: int
    duration_frames: int


@dataclass(frozen=True)
class RenderPlan:
    profile: RenderProfile
    segments: tuple[TimelineSegment, ...]
    transitions: tuple[TimelineTransition, ...]
    transition_frames: int
    total_frames: int
    credits_line_count: int
    total_scene_count: int | None = None

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.profile.fps

    @property
    def scene_count(self) -> int:
        return sum(segment.kind == "scene" for segment in self.segments)


@dataclass(frozen=True)
class SegmentAsset:
    primary: Path
    secondary: Path | None = None
    is_video: bool = False


@dataclass(frozen=True)
class RenderBatch:
    start_index: int
    stop_index: int
    plan: RenderPlan


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_project_id(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip(), flags=re.ASCII).strip("._-")
    if not slug or slug != value.strip() or len(slug) > 80:
        raise RenderError("project-id musi mieć 1–80 znaków ASCII: litery, cyfry, kropka, podkreślenie lub myślnik.")
    return slug


def _load_yaml(path: Path, *, description: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RenderError('Brakuje PyYAML do odczytu konfiguracji. Zainstaluj `python -m pip install -e ".[render]"`.') from exc
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise RenderError(f"Nie można odczytać {description} ({type(exc).__name__}).") from exc
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise RenderError(f"{description} musi zawierać obiekt YAML.")
    return value


def _mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RenderError(f"Pole `{field_name}` musi być obiektem YAML.")
    return value


def _config_int(section: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise RenderError(f"Pole `{key}` musi być liczbą całkowitą z zakresu {low}–{high}.")
    return value


def _config_float(section: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not low <= float(value) <= high:
        raise RenderError(f"Pole `{key}` musi być liczbą z zakresu {low}–{high}.")
    return float(value)


def _config_bool(section: dict[str, Any], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise RenderError(f"Pole `{key}` musi mieć wartość logiczną true albo false.")
    return value


def _config_text(section: dict[str, Any], key: str, default: str | None = None) -> str | None:
    value = section.get(key, default)
    if value is None:
        return None
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise RenderError(f"Pole `{key}` musi być tekstem.")
    text = str(value).strip()
    return text or None


def _config_transitions(section: dict[str, Any]) -> tuple[str, ...]:
    value = section.get("transitions", ("fade", "smoothleft", "fade", "smoothright"))
    if not isinstance(value, (list, tuple)) or not value:
        raise RenderError("Pole `transitions` musi być niepustą listą nazw przejść xfade.")
    transitions: list[str] = []
    for transition in value:
        if not isinstance(transition, str) or transition not in XFADE_TRANSITIONS:
            raise RenderError(f"Nieobsługiwane przejście xfade: {transition!r}.")
        transitions.append(transition)
    return tuple(transitions)


def _load_profile(name: str, values: Any, defaults: tuple[int, int, int, str, int, str]) -> RenderProfile:
    width_default, height_default, fps_default, preset_default, crf_default, audio_default = defaults
    section = _mapping(values, f"render.profiles.{name}")
    width = _config_int(section, "width", width_default, 320, 7680)
    height = _config_int(section, "height", height_default, 180, 4320)
    fps = _config_int(section, "fps", fps_default, 1, 60)
    if width % 2 or height % 2 or abs(width / height - 16 / 9) > 0.001:
        raise RenderError(f"Profil `{name}` musi mieć rozdzielczość 16:9 o parzystych wymiarach.")
    preset = _config_text(section, "preset", preset_default)
    if preset not in VIDEO_PRESETS:
        raise RenderError(f"Nieobsługiwany preset H.264 w profilu `{name}`.")
    crf = _config_int(section, "crf", crf_default, 0, 51)
    audio_bitrate = _config_text(section, "audio_bitrate", audio_default)
    bitrate_match = re.fullmatch(r"(\d{2,3})k", audio_bitrate or "")
    if not bitrate_match or not 64 <= int(bitrate_match.group(1)) <= 512:
        raise RenderError(f"audio_bitrate w profilu `{name}` musi mieć wartość od 64k do 512k.")
    return RenderProfile(name, width, height, fps, preset, crf, audio_bitrate)


def load_render_config(path: str | os.PathLike[str] | None = None) -> tuple[RenderConfig, dict[str, RenderProfile], Path]:
    config_path = Path(path).expanduser() if path is not None else _repo_root() / "config.yaml"
    raw = _load_yaml(config_path, description=config_path.name) if config_path.is_file() else {}
    section = _mapping(raw.get("render", {}), "render")
    profiles_raw = _mapping(section.get("profiles", {}), "render.profiles")
    profiles = {
        "draft": _load_profile(
            "draft",
            profiles_raw.get("draft", {}),
            (1920, 1080, 30, "superfast", 25, "192k"),
        ),
        "final": _load_profile(
            "final",
            profiles_raw.get("final", {}),
            (2560, 1440, 30, "medium", 18, "384k"),
        ),
    }
    portrait_background = _config_text(section, "portrait_background", "blur")
    if portrait_background not in {"blur", "black"}:
        raise RenderError("portrait_background musi mieć wartość `blur` albo `black`.")
    caption_style = _config_text(section, "caption_style", "cinema")
    if caption_style not in {"shadow", "box", "cinema", "adaptive"}:
        raise RenderError("caption_style musi mieć wartość `shadow`, `box`, `cinema` albo `adaptive`.")
    font_path = _config_text(section, "font_path")
    subtitle = _config_text(section, "subtitle")
    year = _config_text(section, "year")
    transition_s = _config_float(section, "transition_s", 1.0, 0.1, 3.0)
    transitions = _config_transitions(section)
    ken_burns_zoom = _config_float(section, "ken_burns_zoom", 0.18, 0.0, 0.5)
    ken_burns_pan = _config_float(section, "ken_burns_pan", 0.72, 0.0, 1.0)
    ken_burns_supersample = _config_int(section, "ken_burns_supersample", 2, 1, 3)
    credits_scroll_px_per_s = _config_float(section, "credits_scroll_px_per_s", 70.0, 30.0, 500.0)
    intro_duration_s = _config_float(section, "intro_duration_s", 3.0, 0.5, 30.0)
    first_scene_fade_in_s = _config_float(section, "first_scene_fade_in_s", 1.5, 0.0, 30.0)
    last_scene_fade_out_s = _config_float(section, "last_scene_fade_out_s", 2.0, 0.0, 30.0)
    pre_credits_black_s = _config_float(section, "pre_credits_black_s", 1.0, 0.1, 30.0)
    credits_duration_s = _config_float(section, "credits_duration_s", 6.0, 1.0, 120.0)
    credit_seconds_per_line = _config_float(section, "credit_seconds_per_line", 0.7, 0.1, 10.0)
    outro_duration_s = _config_float(section, "outro_duration_s", 3.0, 0.5, 30.0)
    music_fade_in_s = _config_float(section, "music_fade_in_s", 1.0, 0.0, 30.0)
    music_fade_out_s = _config_float(section, "music_fade_out_s", 2.8, 0.0, 30.0)
    music_volume = _config_float(section, "music_volume", 0.2, 0.0, 1.0)
    music_crossfade_s = _config_float(section, "music_crossfade_s", 0.5, 0.0, 5.0)
    threads = _config_int(section, "threads", 0, 0, 256)
    include_credits = _config_bool(section, "include_credits", True)
    config = RenderConfig(
        portrait_background=portrait_background,
        caption_style=caption_style,
        font_path=font_path,
        subtitle=subtitle,
        year=year,
        transition_s=transition_s,
        transitions=transitions,
        ken_burns_zoom=ken_burns_zoom,
        ken_burns_pan=ken_burns_pan,
        ken_burns_supersample=ken_burns_supersample,
        credits_scroll_px_per_s=credits_scroll_px_per_s,
        intro_duration_s=intro_duration_s,
        first_scene_fade_in_s=first_scene_fade_in_s,
        last_scene_fade_out_s=last_scene_fade_out_s,
        pre_credits_black_s=pre_credits_black_s,
        credits_duration_s=credits_duration_s,
        credit_seconds_per_line=credit_seconds_per_line,
        outro_duration_s=outro_duration_s,
        music_fade_in_s=music_fade_in_s,
        music_fade_out_s=music_fade_out_s,
        music_volume=music_volume,
        music_crossfade_s=music_crossfade_s,
        include_credits=include_credits,
        threads=threads,
        profiles=profiles,
    )
    return config, profiles, config_path.resolve(strict=False).parent


def _load_json(path: Path, *, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise RenderError(f"Brak pliku {description}: {path.name}.") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RenderError(f"Nie można odczytać {description} ({type(exc).__name__}).") from exc
    if not isinstance(value, dict):
        raise RenderError(f"{description} musi zawierać obiekt JSON.")
    return value


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    junction_check = getattr(path, "is_junction", None)
    return bool(junction_check()) if callable(junction_check) else False


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _resolve_original_path(source_root: Path, relative_path: Any) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip() or "\\" in relative_path:
        raise RenderError("Manifest zawiera nieprawidłową ścieżkę względną zdjęcia.")
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts) or relative.anchor:
        raise RenderError("Manifest zawiera niebezpieczną ścieżkę do zdjęcia; oryginał nie został otwarty.")
    candidate = source_root.joinpath(*relative.parts)
    current = source_root
    for part in relative.parts:
        current = current / part
        try:
            if _is_link_or_junction(current):
                raise RenderError("Zdjęcie lub jego katalog jest symlinkiem/junction; odmówiono odczytu.")
        except OSError as exc:
            raise RenderError("Nie można bezpiecznie sprawdzić ścieżki zdjęcia.") from exc
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise RenderError(f"Nie można odczytać zdjęcia {relative_path!r}; sprawdź, czy oryginał jest dostępny.") from exc
    if not _is_within(resolved, source_root) or not resolved.is_file():
        raise RenderError("Ścieżka zdjęcia wskazuje poza katalog źródłowy albo nie jest plikiem.")
    return resolved


def _open_oriented_image(path: Path) -> Image.Image:
    """Open an image and apply EXIF orientation before returning an RGB copy."""
    try:
        with Image.open(path) as original:
            oriented = ImageOps.exif_transpose(original)
            try:
                oriented.load()
                return oriented.convert("RGB")
            finally:
                if oriented is not original:
                    oriented.close()
    except Exception as exc:
        if isinstance(exc, RenderError):
            raise
        raise RenderError(f"Nie można odczytać zdjęcia {path.name} w Pillow ({type(exc).__name__}).") from exc


def inspect_image(path: Path) -> tuple[int, int]:
    image = _open_oriented_image(path)
    try:
        return image.size
    finally:
        image.close()


def _load_project(
    project_id: str,
    project_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Path, str]:
    manifest = _load_json(project_dir / "manifest.json", description="manifest.json")
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise RenderError("Nieobsługiwana wersja manifest.json; uruchom ponownie scan.")
    if manifest.get("project_id") != project_id or not isinstance(manifest.get("photos"), list):
        raise RenderError("manifest.json nie pasuje do --project-id albo nie zawiera listy zdjęć.")
    source_root_value = manifest.get("source_root")
    if not isinstance(source_root_value, str) or not source_root_value.strip():
        raise RenderError("manifest.json nie zawiera prawidłowego source_root.")
    try:
        source_root = Path(source_root_value).expanduser().resolve(strict=True)
    except OSError as exc:
        raise RenderError("Nie można odnaleźć katalogu oryginalnych zdjęć z manifest.json; uruchom scan na tym komputerze.") from exc
    if not source_root.is_dir():
        raise RenderError("source_root z manifest.json nie jest katalogiem.")

    photos: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for photo in manifest["photos"]:
        if not isinstance(photo, dict):
            raise RenderError("manifest.json zawiera nieprawidłowy wpis zdjęcia.")
        photo_id = photo.get("photo_id")
        if not isinstance(photo_id, str) or not PHOTO_ID_RE.fullmatch(photo_id) or photo_id in seen_ids:
            raise RenderError("manifest.json zawiera nieprawidłowe lub powtórzone photo_id.")
        seen_ids.add(photo_id)
        photos.append(photo)

    storyboard = _load_json(project_dir / "storyboard.json", description="storyboard.json")
    if storyboard.get("schema_version") != STORYBOARD_SCHEMA:
        raise RenderError("Nieobsługiwana wersja storyboard.json; wygeneruj storyboard zgodny ze schematem storyboard-v1.")
    title = storyboard.get("title")
    scenes = storyboard.get("scenes")
    if not isinstance(title, str) or not title.strip() or not isinstance(scenes, list) or not scenes:
        raise RenderError("storyboard.json musi zawierać title oraz co najmniej jedną scenę.")
    photo_ids = {photo["photo_id"] for photo in photos}
    checked_scenes: list[dict[str, Any]] = []
    seen_orders: set[int] = set()
    seen_scene_photos: set[str] = set()
    for scene in scenes:
        if not isinstance(scene, dict):
            raise RenderError("storyboard.json zawiera nieprawidłową scenę.")
        order = scene.get("scene_order")
        photo_id = scene.get("photo_id")
        caption = scene.get("caption")
        duration = scene.get("duration_s")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1 or order in seen_orders:
            raise RenderError("scene_order musi być dodatnie i unikalne.")
        if not isinstance(photo_id, str) or photo_id not in photo_ids or photo_id in seen_scene_photos:
            raise RenderError(f"Storyboard wskazuje nieznane lub powtórzone photo_id: {photo_id!r}.")
        if not isinstance(caption, str) or len(caption.strip()) > 500:
            raise RenderError(f"caption dla sceny {order} musi być tekstem o długości do 500 znaków.")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or not 0 < float(duration) <= 120:
            raise RenderError(f"duration_s dla sceny {order} musi być większe od 0 i nie większe niż 120.")
        seen_orders.add(order)
        seen_scene_photos.add(photo_id)
        checked_scenes.append({**scene, "caption": caption.strip(), "duration_s": float(duration)})
    if seen_orders != set(range(1, len(checked_scenes) + 1)):
        raise RenderError("scene_order w storyboard.json musi być ciągłe od 1.")
    checked_scenes.sort(key=lambda scene: scene["scene_order"])
    return photos, checked_scenes, source_root, title.strip()


def _resolve_font_path(configured: str | None, config_dir: Path) -> Path:
    candidates: list[Path] = []
    if configured:
        path = Path(configured).expanduser()
        candidates.append(path if path.is_absolute() else config_dir / path)
    windows_root = Path(os.environ.get("WINDIR", "C:/Windows"))
    candidates.extend(
        [
            windows_root / "Fonts" / "segoeui.ttf",
            windows_root / "Fonts" / "arial.ttf",
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        ]
    )
    if configured and not candidates[0].is_file():
        raise RenderError(f"Nie znaleziono fontu wskazanego przez render.font_path: {configured!r}.")
    for path in candidates:
        if path.is_file():
            try:
                ImageFont.truetype(str(path), 24)
            except OSError:
                continue
            return path.resolve()
    raise RenderError("Nie znaleziono fontu TrueType z polskimi znakami. Ustaw render.font_path w config.yaml.")


def _font(path: Path, size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    if bold:
        sibling = path.with_name(f"{path.stem}-Bold{path.suffix}")
        if sibling.is_file():
            try:
                return ImageFont.truetype(str(sibling), size)
            except OSError:
                pass
    try:
        return ImageFont.truetype(str(path), size)
    except OSError as exc:
        raise RenderError(f"Nie można załadować fontu TrueType {path.name}.") from exc


def wrap_text(text: str, font: ImageFont.ImageFont, max_width: int, max_lines: int = 3) -> list[str]:
    """Wrap Unicode text by measured pixel width and cap it with an ellipsis."""
    if max_width < 1 or max_lines < 1:
        raise ValueError("max_width i max_lines muszą być dodatnie.")
    measure = getattr(font, "getlength", None)
    if measure is None:
        measure = lambda value: font.getbbox(value)[2] - font.getbbox(value)[0]
    result: list[str] = []
    for paragraph in text.replace("\r", "").split("\n"):
        words = paragraph.split()
        if not words:
            result.append("")
            continue
        current = ""
        for word in words:
            if measure(word) > max_width:
                if current:
                    result.append(current)
                    current = ""
                piece = ""
                for character in word:
                    if piece and measure(piece + character) > max_width:
                        result.append(piece)
                        piece = character
                    else:
                        piece += character
                current = piece
                continue
            candidate = f"{current} {word}".strip()
            if current and measure(candidate) > max_width:
                result.append(current)
                current = word
            else:
                current = candidate
        if current:
            result.append(current)
    if not result:
        return [""]
    if len(result) <= max_lines:
        return result
    result = result[:max_lines]
    last = result[-1].rstrip()
    ellipsis = "…"
    while last and measure(last + ellipsis) > max_width:
        last = last[:-1].rstrip()
    result[-1] = last + ellipsis
    return result


def prepare_scene_frame(image_path: Path, width: int, height: int, portrait_background: str = "blur") -> Image.Image:
    """Orient via EXIF, then prepare a 16:9 Pillow frame without editing source."""
    if portrait_background not in {"blur", "black"}:
        raise RenderError("portrait_background musi mieć wartość `blur` albo `black`.")
    oriented = _open_oriented_image(image_path)
    try:
        if oriented.height <= oriented.width:
            return ImageOps.fit(oriented, (width, height), method=Image.Resampling.LANCZOS)
        if portrait_background == "black":
            canvas = Image.new("RGB", (width, height), (0, 0, 0))
        else:
            background = ImageOps.fit(oriented, (width, height), method=Image.Resampling.LANCZOS)
            background = background.filter(ImageFilter.GaussianBlur(radius=max(8, round(min(width, height) * 0.025))))
            background = ImageEnhance.Brightness(background).enhance(0.55)
            canvas = background
        foreground = ImageOps.contain(oriented, (width, height), method=Image.Resampling.LANCZOS)
        canvas.paste(foreground, ((width - foreground.width) // 2, (height - foreground.height) // 2))
        return canvas
    finally:
        oriented.close()


def _measure_text(font: ImageFont.ImageFont, text: str) -> tuple[int, int, int, int]:
    box = font.getbbox(text or " ")
    return box[0], box[1], box[2], box[3]


def _draw_centered_lines(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.ImageFont,
    center_x: int,
    top: int,
    fill: tuple[int, int, int] | tuple[int, int, int, int],
    spacing: int,
) -> int:
    y = top
    for line in lines:
        left, upper, right, lower = _measure_text(font, line)
        x = center_x - (right - left) // 2 - left
        draw.text((x, y - upper), line, font=font, fill=fill)
        y += lower - upper + spacing
    return y


def _wrap_for_font(text: str, font: ImageFont.ImageFont, max_width: int, max_lines: int = 3) -> list[str]:
    return wrap_text(text, font, max_width, max_lines=max_lines)


def _adaptive_caption_is_light(background_image: Image.Image, bounds: tuple[int, int, int, int]) -> bool:
    """Use dark lettering only on a uniformly bright patch under the caption."""
    sample = background_image.convert("RGB").crop(bounds).convert("L")
    if sample.width == 0 or sample.height == 0:
        sample.close()
        return False
    stats = ImageStat.Stat(sample)
    mean_luminance = stats.mean[0]
    luminance_variance = stats.stddev[0] ** 2
    histogram = sample.histogram()
    total = max(1, sum(histogram))
    dark_pixel_fraction = sum(histogram[:80]) / total
    sample.close()
    return mean_luminance >= 205 and luminance_variance <= 42**2 and dark_pixel_fraction <= 0.06


def render_caption_png(
    caption: str,
    path: Path,
    *,
    width: int,
    height: int,
    font_path: Path,
    style: str = "cinema",
    background_image: Image.Image | None = None,
) -> None:
    if style not in {"box", "shadow", "cinema", "adaptive"}:
        raise RenderError("caption_style musi mieć wartość `shadow`, `box`, `cinema` albo `adaptive`.")
    if style == "adaptive" and background_image is None:
        raise RenderError("caption_style `adaptive` wymaga przygotowanego kadru źródłowego.")

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    font_size = max(20, round(44 * width / 1920))
    font = _font(font_path, font_size)
    lines = _wrap_for_font(caption, font, round(width * 0.84), max_lines=3)
    line_boxes = [_measure_text(font, line) for line in lines]
    text_width = max((right - left for left, _top, right, _bottom in line_boxes), default=1)
    line_height = max((bottom - top for _left, top, _right, bottom in line_boxes), default=font_size)
    spacing = max(4, round(font_size * 0.22))
    text_height = line_height * len(lines) + spacing * (len(lines) - 1)
    has_box_padding = style in {"box", "shadow"}
    padding_x = round(font_size * 0.7) if has_box_padding else 0
    padding_y = round(font_size * 0.48) if has_box_padding else 0
    block_width = min(width - round(width * 0.06), text_width + padding_x * 2)
    block_height = text_height + padding_y * 2
    left = (width - block_width) // 2
    bottom_margin = round(height * 0.045)
    top = height - bottom_margin - block_height
    stroke_width = max(1, round(2.5 * height / 1080)) if style in {"cinema", "adaptive"} else 0

    bright_background = False
    if style == "adaptive":
        assert background_image is not None
        if background_image.size != (width, height):
            analysis_image = ImageOps.fit(background_image.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
            close_analysis_image = True
        else:
            analysis_image = background_image
            close_analysis_image = False
        inset = max(2, round(font_size * 0.3))
        text_left = max(0, (width - text_width) // 2 - inset)
        text_right = min(width, (width + text_width) // 2 + inset)
        analysis_bounds = (text_left, max(0, top - inset), text_right, min(height, top + text_height + inset))
        bright_background = _adaptive_caption_is_light(analysis_image, analysis_bounds)
        if close_analysis_image:
            analysis_image.close()

    draw = ImageDraw.Draw(image)
    if style == "box":
        draw.rounded_rectangle(
            (left, top, left + block_width, top + block_height),
            radius=max(6, round(font_size * 0.35)),
            fill=(0, 0, 0, 150),
        )

    if style in {"shadow", "cinema", "adaptive"}:
        shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
        shadow_draw = ImageDraw.Draw(shadow)
        shadow_y = top + padding_y
        scale = height / 1080
        shadow_offset = max(1, round(2 * scale))
        if style == "adaptive" and bright_background:
            shadow_fill = (255, 255, 255, 215)
            shadow_stroke = (255, 255, 255, 225)
        else:
            shadow_fill = (0, 0, 0, 220)
            shadow_stroke = (0, 0, 0, 235)
        for line, (l, t, r, b) in zip(lines, line_boxes):
            x = (width - (r - l)) // 2 - l
            if style == "shadow":
                shadow_draw.text((x + shadow_offset, shadow_y - t + shadow_offset), line, font=font, fill=shadow_fill)
            else:
                shadow_draw.text(
                    (x, shadow_y - t + shadow_offset),
                    line,
                    font=font,
                    fill=shadow_fill,
                    stroke_width=stroke_width + 1,
                    stroke_fill=shadow_stroke,
                )
            shadow_y += b - t + spacing
        blur_radius = max(2, round(4 * scale)) if style in {"cinema", "adaptive"} else max(2, round(font_size * 0.06))
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        image.alpha_composite(shadow)
        shadow.close()
        draw = ImageDraw.Draw(image)

    if style == "adaptive" and bright_background:
        fill = (24, 29, 34, 255)
        stroke_fill = (255, 255, 255, 245)
    else:
        fill = (255, 255, 255, 255)
        stroke_fill = (8, 10, 12, 245)

    y = top + padding_y
    for line, (l, t, r, b) in zip(lines, line_boxes):
        x = (width - (r - l)) // 2 - l
        draw.text(
            (x, y - t),
            line,
            font=font,
            fill=fill,
            stroke_width=stroke_width,
            stroke_fill=stroke_fill if stroke_width else None,
        )
        y += b - t + spacing
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False)
    image.close()

def _title_metadata(config: RenderConfig, credits: CreditsData | None) -> tuple[str | None, str | None]:
    subtitle = credits.subtitle if credits and credits.subtitle else config.subtitle
    year = credits.year if credits and credits.year else config.year
    return subtitle, year


def _title_card(title: str, subtitle: str | None, year: str | None, size: tuple[int, int], font_path: Path) -> Image.Image:
    width, height = size
    card = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(card)
    scale = width / 1920
    title_font = _font(font_path, max(28, round(58 * scale)), bold=True)
    small_font = _font(font_path, max(18, round(29 * scale)))
    title_lines = wrap_text(title, title_font, round(width * 0.82), max_lines=3)
    title_box_heights = [max(1, _measure_text(title_font, line)[3] - _measure_text(title_font, line)[1]) for line in title_lines]
    subtitle_lines = wrap_text(subtitle, small_font, round(width * 0.76), max_lines=2) if subtitle else []
    year_lines = [year] if year else []
    gaps = round(24 * scale)
    text_height = sum(title_box_heights) + gaps * max(0, len(title_lines) - 1)
    text_height += (round(24 * scale) if subtitle_lines else 0) + len(subtitle_lines) * round(42 * scale)
    text_height += (round(18 * scale) if year_lines else 0) + len(year_lines) * round(36 * scale)
    y = (height - text_height) // 2
    y = _draw_centered_lines(draw, title_lines, title_font, width // 2, y, (255, 255, 255), gaps)
    if subtitle_lines:
        y += round(24 * scale)
        y = _draw_centered_lines(draw, subtitle_lines, small_font, width // 2, y, (220, 220, 220), round(8 * scale))
    if year_lines:
        y += round(18 * scale)
        _draw_centered_lines(draw, year_lines, small_font, width // 2, y, (195, 195, 195), 0)
    return card


def _end_card(title: str, subtitle: str | None, year: str | None, size: tuple[int, int], font_path: Path) -> Image.Image:
    width, height = size
    card = Image.new("RGB", size, (0, 0, 0))
    draw = ImageDraw.Draw(card)
    scale = width / 1920
    end_font = _font(font_path, max(44, round(78 * scale)), bold=True)
    detail_font = _font(font_path, max(18, round(28 * scale)))
    details = [value for value in (title, subtitle, year) if value]
    total_height = round(90 * scale) + sum(round(38 * scale) for _ in details)
    y = (height - total_height) // 2
    y = _draw_centered_lines(draw, ["THE END"], end_font, width // 2, y, (255, 255, 255), 0)
    y += round(34 * scale)
    for text in details:
        lines = wrap_text(text, detail_font, round(width * 0.76), max_lines=2)
        y = _draw_centered_lines(draw, lines, detail_font, width // 2, y, (200, 200, 200), round(5 * scale))
        y += round(8 * scale)
    return card


def _parse_credits_markdown(text: str, config: RenderConfig) -> CreditsData:
    subtitle = config.subtitle
    year = config.year
    sections: list[CreditsSection] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading_match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if heading_match:
            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()
            if level == 1 and subtitle is None:
                subtitle = heading
            else:
                if current_heading is not None:
                    sections.append(CreditsSection(current_heading, tuple(current_lines)))
                current_heading = heading
                current_lines = []
            continue
        metadata = re.match(r"^(?:[-*]\s*)?(Podtytuł|Subtitle|Rok|Year)\s*:\s*(.+)$", line, flags=re.IGNORECASE)
        if metadata:
            key = metadata.group(1).casefold()
            if key in {"podtytuł", "subtitle"} and subtitle is None:
                subtitle = metadata.group(2).strip()
            elif key in {"rok", "year"} and year is None:
                year = metadata.group(2).strip()
            continue
        line = re.sub(r"^[-*+]\s+", "", line).strip()
        if current_heading is None:
            current_heading = "PODZIĘKOWANIA"
        current_lines.append(line)
    if current_heading is not None:
        sections.append(CreditsSection(current_heading, tuple(current_lines)))
    return CreditsData(subtitle, year, tuple(sections))


def _parse_credits_yaml(path: Path, config: RenderConfig) -> CreditsData:
    raw = _load_yaml(path, description=path.name)
    subtitle = _config_text(raw, "subtitle", config.subtitle)
    year = _config_text(raw, "year", config.year)
    sections_raw = raw.get("sections", [])
    sections: list[CreditsSection] = []
    if isinstance(sections_raw, dict):
        entries = [{"heading": heading, "lines": lines} for heading, lines in sections_raw.items()]
    elif isinstance(sections_raw, list):
        entries = sections_raw
    else:
        raise RenderError("Pole `sections` w pliku credits YAML musi być listą albo obiektem.")
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise RenderError(f"Sekcja credits #{index} musi być obiektem.")
        heading = entry.get("heading", "")
        lines = entry.get("lines", [])
        if not isinstance(heading, str) or not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
            raise RenderError(f"Nieprawidłowy heading lub lines w sekcji credits #{index}.")
        sections.append(CreditsSection(heading.strip(), tuple(line.strip() for line in lines if line.strip())))
    return CreditsData(subtitle, year, tuple(sections))


def load_credits(path: str | os.PathLike[str] | None, config: RenderConfig) -> CreditsData:
    if path is None:
        sections = (CreditsSection("PODRÓŻ", ("Dziękujemy za wspólną podróż",)),)
        return CreditsData(config.subtitle, config.year, sections)
    credit_path = Path(path).expanduser().resolve(strict=True)
    suffix = credit_path.suffix.casefold()
    if suffix in {".yaml", ".yml"}:
        return _parse_credits_yaml(credit_path, config)
    if suffix in {".md", ".markdown"}:
        try:
            text = credit_path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            raise RenderError(f"Nie można odczytać napisów końcowych {credit_path.name} ({type(exc).__name__}).") from exc
        return _parse_credits_markdown(text, config)
    raise RenderError("Plik --credits musi mieć rozszerzenie .yaml, .yml, .md albo .markdown.")


def _credits_rows(title: str, credits: CreditsData) -> tuple[CreditRow, ...]:
    rows = [CreditRow("title", title)]
    if credits.subtitle:
        rows.append(CreditRow("subtitle", credits.subtitle))
    if credits.year:
        rows.append(CreditRow("year", credits.year))
    for section in credits.sections:
        if section.heading:
            rows.append(CreditRow("heading", section.heading))
        rows.extend(CreditRow("body", line) for line in section.lines)
    return tuple(rows)


_CREDIT_FONT_SIZES = {"title": 48, "subtitle": 30, "year": 27, "heading": 44, "body": 30}


def _credit_font_size(kind: str, scale: float) -> int:
    return max(18, round(_CREDIT_FONT_SIZES[kind] * scale))


def _credit_row_gap(kind: str, size: int) -> int:
    # More air after headings separates each credit section at a glance.
    factor = {"title": 0.9, "heading": 1.0, "body": 0.65}.get(kind, 0.45)
    return round(size * factor)


def _credit_lead_gap(kind: str, previous_kind: str | None, size: int) -> int:
    if kind == "heading" and previous_kind in {"title", "subtitle", "year"}:
        return round(size * 0.8)
    return 0


def layout_credits(
    title: str,
    credits: CreditsData,
    *,
    width: int,
    font_path: Path,
) -> CreditsLayout:
    scale = width / 1920
    max_width = round(width * 0.78)
    wrapped_rows: list[tuple[str, tuple[str, ...]]] = []
    line_count = 0
    image_height = 0
    rows = _credits_rows(title, credits)
    for row_index, row in enumerate(rows):
        size = _credit_font_size(row.kind, scale)
        font = _font(font_path, size, bold=row.kind in {"title", "heading"})
        lines = tuple(wrap_text(row.text, font, max_width, max_lines=4))
        wrapped_rows.append((row.kind, lines))
        line_count += len(lines)
        line_height = max(1, _measure_text(font, "AgŁę")[3] - _measure_text(font, "AgŁę")[1])
        extra_gap = _credit_row_gap(row.kind, size)
        if row_index:
            extra_gap += _credit_lead_gap(row.kind, rows[row_index - 1].kind, size)
        image_height += len(lines) * (line_height + round(size * 0.22)) + extra_gap
    return CreditsLayout(rows, tuple(wrapped_rows), max(image_height, 1), line_count)


def render_credits_image(layout: CreditsLayout, path: Path, *, width: int, font_path: Path) -> None:
    height = layout.image_height
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    scale = width / 1920
    y = 0
    previous_kind: str | None = None
    for kind, lines in layout.wrapped_rows:
        size = _credit_font_size(kind, scale)
        font = _font(font_path, size, bold=kind in {"title", "heading"})
        fill = (255, 255, 255, 255) if kind in {"title", "heading"} else (220, 220, 220, 255)
        if kind == "year":
            fill = (180, 180, 180, 255)
        y += _credit_lead_gap(kind, previous_kind, size)
        y = _draw_centered_lines(draw, list(lines), font, width // 2, y, fill, round(size * 0.22))
        y += _credit_row_gap(kind, size)
        previous_kind = kind
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False)
    image.close()


def _round_frames(seconds: float, fps: int) -> int:
    if not math.isfinite(seconds) or seconds <= 0:
        raise RenderError("Każdy segment osi czasu musi trwać dłużej niż 0 sekund.")
    return max(1, int(round(seconds * fps)))


def build_timeline_plan(
    scenes: list[RenderScene],
    profile: RenderProfile,
    config: RenderConfig,
    *,
    credits_duration_s: float,
    credits_line_count: int = 0,
) -> RenderPlan:
    if not scenes:
        raise RenderError("Po zastosowaniu --limit nie pozostały sceny do renderowania.")
    transition_frames = _round_frames(config.transition_s, profile.fps)
    specs: list[tuple[str, str, int, RenderScene | None]] = [
        ("INTRO", "intro", _round_frames(config.intro_duration_s, profile.fps), None),
        ("CZARNA KŁADKA OTWARCIA", "opening_black", transition_frames, None),
    ]
    specs.extend(
        (f"SCENA {scene.scene_order} · {scene.photo_id}", "scene", _round_frames(scene.duration_s, profile.fps), scene)
        for scene in scenes
    )
    pre_credits_frames = max(_round_frames(config.pre_credits_black_s, profile.fps), transition_frames)
    specs.append(("WYGASZENIE DO CZERNI + PAUZA", "pre_credits_black", pre_credits_frames, None))
    if config.include_credits:
        specs.append(("NAPISY KOŃCOWE", "credits", _round_frames(credits_duration_s, profile.fps), None))
    specs.append(("THE END", "end", _round_frames(config.outro_duration_s, profile.fps), None))
    if any(
        duration_frames <= transition_frames and kind not in {"opening_black", "pre_credits_black"}
        for _label, kind, duration_frames, _scene in specs
    ):
        raise RenderError("Każdy segment musi być dłuższy niż czas przenikania xfade.")

    segments: list[TimelineSegment] = []
    transitions: list[TimelineTransition] = []
    start_frame = 0
    motion_index = 0
    for index, (label, kind, duration_frames, scene) in enumerate(specs):
        input_frames = duration_frames + transition_frames if index < len(specs) - 1 else duration_frames
        segments.append(
            TimelineSegment(
                label, kind, start_frame, duration_frames, input_frames, scene,
                motion_index if kind == "scene" else None,
            )
        )
        if kind == "scene":
            motion_index += 1
        start_frame += duration_frames
        if index < len(specs) - 1:
            transitions.append(
                TimelineTransition(label, specs[index + 1][0], start_frame, transition_frames)
            )
    total_frames = sum(segment.duration_frames for segment in segments)
    if sum(segment.input_frames for segment in segments) - transition_frames * len(transitions) != total_frames:
        raise RenderError("Błąd wewnętrzny kompensacji czasu przejść xfade.")
    return RenderPlan(
        profile=profile,
        segments=tuple(segments),
        transitions=tuple(transitions),
        transition_frames=transition_frames,
        total_frames=total_frames,
        credits_line_count=credits_line_count if config.include_credits else 0,
        total_scene_count=len(scenes),
    )


def _slice_render_plan(plan: RenderPlan, start: int, stop: int) -> RenderPlan:
    if not 0 <= start < stop <= len(plan.segments):
        raise RenderError("Nieprawidłowy zakres paczki renderowania.")
    source_segments = plan.segments[start:stop]
    segments: list[TimelineSegment] = []
    transitions: list[TimelineTransition] = []
    start_frame = 0
    for local_index, source in enumerate(source_segments):
        segments.append(
            TimelineSegment(
                source.label,
                source.kind,
                start_frame,
                source.duration_frames,
                source.input_frames,
                source.scene,
                source.motion_index,
            )
        )
        start_frame += source.duration_frames
        if local_index < len(source_segments) - 1:
            next_segment = source_segments[local_index + 1]
            transitions.append(
                TimelineTransition(
                    source.label,
                    next_segment.label,
                    start_frame,
                    plan.transition_frames,
                )
            )
    total_frames = sum(segment.input_frames for segment in segments) - plan.transition_frames * len(transitions)
    credits_line_count = plan.credits_line_count if any(segment.kind == "credits" for segment in segments) else 0
    return RenderPlan(
        profile=plan.profile,
        segments=tuple(segments),
        transitions=tuple(transitions),
        transition_frames=plan.transition_frames,
        total_frames=total_frames,
        credits_line_count=credits_line_count,
        total_scene_count=plan.total_scene_count or plan.scene_count,
    )


def _split_render_plan(plan: RenderPlan, batch_size: int) -> list[RenderBatch]:
    if batch_size < 1:
        raise RenderError("Rozmiar paczki renderowania musi być dodatni.")
    return [
        RenderBatch(start, min(start + batch_size, len(plan.segments)), _slice_render_plan(plan, start, min(start + batch_size, len(plan.segments))))
        for start in range(0, len(plan.segments), batch_size)
    ]


def _combine_batch_plans(
    source_plan: RenderPlan,
    batches: list[RenderBatch],
) -> tuple[RenderPlan, list[int]]:
    segments: list[TimelineSegment] = []
    transitions: list[TimelineTransition] = []
    transition_indices: list[int] = []
    start_frame = 0
    for batch_index, batch in enumerate(batches):
        source_segments = source_plan.segments[batch.start_index:batch.stop_index]
        duration_frames = sum(segment.duration_frames for segment in source_segments)
        label = f"PAKIET {batch_index + 1}"
        segments.append(
            TimelineSegment(
                label,
                "chunk",
                start_frame,
                duration_frames,
                batch.plan.total_frames,
            )
        )
        start_frame += duration_frames
        if batch_index < len(batches) - 1:
            next_label = f"PAKIET {batch_index + 2}"
            transitions.append(
                TimelineTransition(label, next_label, start_frame, source_plan.transition_frames)
            )
            transition_indices.append(batch.stop_index - 1)
    combined = RenderPlan(
        profile=source_plan.profile,
        segments=tuple(segments),
        transitions=tuple(transitions),
        transition_frames=source_plan.transition_frames,
        total_frames=source_plan.total_frames,
        credits_line_count=source_plan.credits_line_count,
        total_scene_count=source_plan.total_scene_count or source_plan.scene_count,
    )
    if sum(segment.input_frames for segment in segments) - combined.transition_frames * len(transitions) != combined.total_frames:
        raise RenderError("Błąd wewnętrzny kompensacji czasu przy łączeniu paczek.")
    return combined, transition_indices


def _forced_fade_indices(plan: RenderPlan) -> set[int]:
    return {
        index
        for index in range(len(plan.segments) - 1)
        if plan.segments[index + 1].kind in {"opening_black", "pre_credits_black"}
        or plan.segments[index].kind == "opening_black"
    }


def _within_source(project_dir: Path, source_root: Path) -> bool:
    try:
        project_dir.relative_to(source_root)
        return True
    except ValueError:
        return False


def _load_audio_tracks(music_arg: str | os.PathLike[str], ffprobe: str, crossfade_s: float) -> MusicPlan:
    requested = Path(music_arg).expanduser()
    if not requested.exists():
        raise RenderError("Nie znaleziono ścieżki --music.")
    if requested.is_dir():
        tracks_paths = sorted(
            (
                path for path in requested.iterdir()
                if path.is_file() and not _is_link_or_junction(path) and path.suffix.casefold() in AUDIO_EXTENSIONS
            ),
            key=lambda path: (path.name.casefold(), path.name),
        )
        from_directory = True
        if not tracks_paths:
            raise RenderError("Katalog --music nie zawiera plików MP3, WAV, M4A, AAC ani FLAC.")
    else:
        if _is_link_or_junction(requested):
            raise RenderError("Plik --music jest symlinkiem/junction; wskaż lokalny plik audio.")
        if requested.suffix.casefold() not in AUDIO_EXTENSIONS:
            raise RenderError("--music musi wskazywać plik MP3, WAV, M4A, AAC albo FLAC, lub katalog z takimi plikami.")
        tracks_paths = [requested.resolve(strict=True)]
        from_directory = False
    tracks: list[AudioTrack] = []
    for path in tracks_paths:
        if _is_link_or_junction(path):
            continue
        command = [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=duration,sample_rate:format=duration",
            "-of", "json", str(path.resolve(strict=True)),
        ]
        try:
            result = subprocess.run(command, check=False, capture_output=True, text=True)
        except OSError as exc:
            raise RenderError("Nie udało się uruchomić ffprobe dla pliku muzycznego.") from exc
        if result.returncode != 0:
            raise RenderError(f"ffprobe nie może odczytać pliku audio {path.name}.")
        try:
            payload = json.loads(result.stdout)
            streams = payload.get("streams", [])
            stream = streams[0] if streams else {}
            duration = None
            for value in (stream.get("duration"), payload.get("format", {}).get("duration")):
                if value is None:
                    continue
                try:
                    parsed_duration = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(parsed_duration) and parsed_duration > 0:
                    duration = parsed_duration
                    break
            rate = int(stream["sample_rate"]) if stream.get("sample_rate") else None
        except (TypeError, ValueError, KeyError, json.JSONDecodeError, AttributeError) as exc:
            raise RenderError(f"ffprobe nie zwrócił prawidłowej długości pliku audio {path.name}.") from exc
        if duration is None:
            raise RenderError(f"Plik audio {path.name} ma nieprawidłową długość.")
        tracks.append(AudioTrack(path.resolve(strict=True), duration, rate))
    if not tracks:
        raise RenderError("Nie znaleziono czytelnych lokalnych plików muzycznych.")
    used_crossfade = 0.0
    if from_directory and len(tracks) > 1:
        used_crossfade = min(crossfade_s, min(track.duration_s for track in tracks) / 2)
    duration = sum(track.duration_s for track in tracks) - used_crossfade * max(0, len(tracks) - 1)
    if duration <= 0:
        raise RenderError("Łączna długość plików muzycznych jest zbyt krótka.")
    return MusicPlan(tuple(tracks), duration, from_directory, used_crossfade)


def _require_binaries() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        raise RenderError("Nie znaleziono `ffmpeg` w PATH. Zainstaluj FFmpeg i uruchom ponownie polecenie.")
    if not ffprobe:
        raise RenderError("Nie znaleziono `ffprobe` w PATH. Zainstaluj FFmpeg (ffprobe) i uruchom ponownie polecenie.")
    return ffmpeg, ffprobe


def _inspect_scenes(
    scenes: list[dict[str, Any]],
    photos: list[dict[str, Any]],
    source_root: Path,
    *,
    limit: int | None,
) -> list[RenderScene]:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise RenderError("--limit musi być dodatnią liczbą całkowitą.")
    selected = scenes[:limit] if limit is not None else scenes
    by_id = {photo["photo_id"]: photo for photo in photos}
    checked: list[RenderScene] = []
    for scene in selected:
        photo = by_id[scene["photo_id"]]
        relative_path = photo.get("relative_path")
        image_path = _resolve_original_path(source_root, relative_path)
        width, height = inspect_image(image_path)
        if width < 1 or height < 1:
            raise RenderError(f"Nieprawidłowe wymiary zdjęcia {relative_path!r}.")
        checked.append(
            RenderScene(
                scene_order=scene["scene_order"],
                photo_id=scene["photo_id"],
                caption=scene["caption"],
                duration_s=scene["duration_s"],
                image_path=image_path,
                relative_path=str(relative_path),
                image_width=width,
                image_height=height,
            )
        )
    return checked


def _credit_scroll_speed(config: RenderConfig, height: int) -> float:
    return config.credits_scroll_px_per_s * height / 1080


def _credit_duration(layout: CreditsLayout, config: RenderConfig, *, width: int, height: int) -> float:
    # Traverse from y=H (the complete roll starts below frame) through y=-credits_height.
    # Output-height scaling keeps the configured pixel speed consistent by resolution.
    scroll_speed = _credit_scroll_speed(config, height)
    scroll_duration = (height + layout.image_height) / scroll_speed
    line_duration = layout.line_count * config.credit_seconds_per_line
    return max(config.credits_duration_s, line_duration, scroll_duration)


def _format_time(seconds: float) -> str:
    whole = int(seconds)
    millis = int(round((seconds - whole) * 1000))
    if millis == 1000:
        whole += 1
        millis = 0
    minutes, sec = divmod(whole, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}.{millis:03d}"


def _print_plan(
    plan: RenderPlan,
    *,
    project_id: str,
    output_path: Path,
    scenes: list[RenderScene],
    music: MusicPlan | None,
    title: str,
    dry_run: bool,
    stream: TextIO,
) -> None:
    profile = plan.profile
    print("PLAN RENDERU (dry-run)" if dry_run else "PLAN RENDERU", file=stream)
    print(f"Projekt: {project_id} | profil: {profile.name} | {profile.width}×{profile.height} @ {profile.fps} fps", file=stream)
    print(f"Tytuł: {title}", file=stream)
    print(f"Sceny: {plan.scene_count} | zdjęcia pionowe: {sum(scene.orientation == 'portrait' for scene in scenes)} | poziome: {sum(scene.orientation == 'landscape' for scene in scenes)}", file=stream)
    print(f"Napisy końcowe: {plan.credits_line_count} linii.", file=stream)
    print(f"Wyjście: {output_path}", file=stream)
    if music is None:
        print("Muzyka: brak (plik wideo bez ścieżki audio).", file=stream)
    else:
        action = "zapętlenie" if music.loops_for(plan.duration_s) else "przycięcie do długości filmu"
        print(f"Muzyka: {len(music.tracks)} plik(ów), łącznie {music.duration_s:.2f} s; {action}, bez synchronizacji do rytmu.", file=stream)
    print("Oś czasu:", file=stream)
    for segment in plan.segments:
        start = segment.start_frame / profile.fps
        end = (segment.start_frame + segment.duration_frames) / profile.fps
        label = segment.label
        if segment.scene is not None:
            label += f" | {segment.scene.relative_path}"
        print(f"  {_format_time(start)}–{_format_time(end)}  {label}", file=stream)
    if plan.transitions:
        print(
            f"Przenikania: {len(plan.transitions)} × {plan.transition_frames / profile.fps:.3f} s "
            "(typ wg konfiguracji; wygaszenie do czerni używa fade).",
            file=stream,
        )
        for transition in plan.transitions:
            print(
                f"  xfade {transition.after_label} → {transition.before_label} @ "
                f"{_format_time(transition.offset_frame / profile.fps)}",
                file=stream,
            )
    print(f"Całkowity czas: {_format_time(plan.duration_s)} ({plan.total_frames} klatek).", file=stream)


def _build_filter_graph(
    plan: RenderPlan,
    assets: list[SegmentAsset],
    *,
    input_indexes: list[tuple[int, ...]],
    audio_indexes: tuple[int, ...],
    music: MusicPlan | None,
    config: RenderConfig,
    credits_layout: CreditsLayout,
    transition_indices: list[int] | None = None,
    forced_fade_indices: set[int] | None = None,
) -> str:
    profile = plan.profile
    width, height, fps = profile.width, profile.height, profile.fps
    color_metadata = "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    graph: list[str] = []
    clip_labels: list[str] = []
    for index, (segment, asset, indexes) in enumerate(zip(plan.segments, assets, input_indexes)):
        primary = indexes[0]
        clip = f"v{index}"
        clip_labels.append(clip)
        clip_seconds = segment.input_frames / fps
        frame_count = segment.input_frames
        if segment.kind == "chunk":
            graph.append(
                f"[{primary}:v]setpts=PTS-STARTPTS,fps=fps={fps},settb=1/{fps},setsar=1,"
                f"format=yuv420p,trim=end_frame={frame_count},{color_metadata}[{clip}]"
            )
        elif segment.kind in {"intro", "end"}:
            filters = [f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps=fps={fps},trim=end_frame={frame_count}"]
            fade_duration = min(0.8, clip_seconds / 4)
            if segment.kind == "intro":
                filters.append(f"fade=t=in:st=0:d={fade_duration:.6f}")
                intro_end_s = segment.duration_frames / fps
                intro_fade_out = min(0.8, intro_end_s / 3)
                filters.append(
                    f"fade=t=out:st={max(0.0, intro_end_s - intro_fade_out):.6f}:"
                    f"d={intro_fade_out:.6f}:color=black"
                )
            else:
                filters.append(f"fade=t=in:st=0:d={fade_duration:.6f}")
                if index == len(plan.segments) - 1:
                    fade_duration = min(0.8, segment.duration_frames / fps / 4)
                    filters.append(f"fade=t=out:st={max(0.0, segment.duration_frames / fps - fade_duration):.6f}:d={fade_duration:.6f}")
            filters.extend([
                "setsar=1",
                "format=yuv420p",
                color_metadata,
                # Keep the exact planned duration when FPS conversion rounds the terminal frame.
                f"tpad=stop_mode=clone:stop_duration={1 / fps:.9f}",
                f"fps=fps={fps}",
                f"trim=end_frame={frame_count}",
                f"settb=1/{fps}",
            ])
            graph.append(",".join(filters) + f"[{clip}]")
        elif segment.kind == "scene":
            scene = segment.scene
            assert scene is not None
            motion = segment.motion_index if segment.motion_index is not None else index - 1
            frames = max(1, frame_count - 1)
            zoom = config.ken_burns_zoom
            if motion % 2 == 0:
                zoom_expr = f"1+{zoom:.6f}*on/{frames}"
            else:
                zoom_expr = f"1+{zoom:.6f}*({frames}-on)/{frames}"

            # Supersample the moving crop by the configured factor (capped at
            # 7680 px width), then downsample with Lanczos for stable subpixels.
            supersample = max(1, min(config.ken_burns_supersample, 7680 // width))
            output_width = width * supersample
            output_height = height * supersample
            source_width = output_width
            source_height = output_height
            progress = f"on/{frames}"
            pan = config.ken_burns_pan
            direction = motion % 4
            if direction in {0, 1}:
                start = 0.5 - pan / 2 if direction == 0 else 0.5 + pan / 2
                delta = pan if direction == 0 else -pan
                x_expr = f"(iw-ow/zoom)*({start:.6f}+{delta:.6f}*{progress})"
                y_expr = "(ih-oh/zoom)*0.5"
            else:
                start = 0.5 - pan / 2 if direction == 2 else 0.5 + pan / 2
                delta = pan if direction == 2 else -pan
                x_expr = "(iw-ow/zoom)*0.5"
                y_expr = f"(ih-oh/zoom)*({start:.6f}+{delta:.6f}*{progress})"
            zoompan = (
                f"setpts=PTS-STARTPTS,scale={source_width}:{source_height}:flags=lanczos:in_range=full:out_range=tv,"
                f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
                f"d=1:s={output_width}x{output_height}:fps={fps},"
                f"scale={width}:{height}:flags=lanczos,fps=fps={fps},settb=1/{fps},setsar=1,format=yuv420p"
            )
            scene_filters = [zoompan]
            scene_duration_s = segment.duration_frames / fps
            is_first_scene = motion == 0
            is_last_scene = motion == (plan.total_scene_count or plan.scene_count) - 1
            fade_out_end_s = scene_duration_s
            if is_first_scene and is_last_scene:
                first_fade = min(config.first_scene_fade_in_s, scene_duration_s)
                last_fade = min(config.last_scene_fade_out_s, max(0.0, fade_out_end_s - first_fade))
            else:
                first_fade = min(config.first_scene_fade_in_s, scene_duration_s) if is_first_scene else 0.0
                last_fade = min(config.last_scene_fade_out_s, fade_out_end_s) if is_last_scene else 0.0
            if first_fade > 0:
                scene_filters.append(f"fade=t=in:st=0:d={first_fade:.6f}:color=black")
            if last_fade > 0:
                fade_out_start = max(0.0, fade_out_end_s - last_fade)
                scene_filters.append(
                    f"fade=t=out:st={fade_out_start:.6f}:d={last_fade:.6f}:color=black"
                )
            graph.append(
                f"[{primary}:v]{','.join(scene_filters)},trim=end_frame={frame_count},"
                f"setsar=1,format=yuv420p,{color_metadata}[base{index}]"
            )
            if len(indexes) > 1:
                caption_index = indexes[1]
                transition_s = plan.transition_frames / fps
                scene_duration_s = segment.duration_frames / fps
                caption_margin_s = min(0.15, max(0.05, (scene_duration_s - transition_s) / 4))
                caption_start_s = transition_s + caption_margin_s
                caption_end_s = scene_duration_s - caption_margin_s
                caption_window_s = caption_end_s - caption_start_s
                if caption_window_s <= 0:
                    graph.append(f"[{caption_index}:v]format=rgba,colorchannelmixer=aa=0[caption{index}]")
                else:
                    fade_duration = min(0.35, caption_window_s / 2)
                    fade_out_start = caption_end_s - fade_duration
                    graph.append(
                        f"[{caption_index}:v]format=rgba,fade=t=in:st={caption_start_s:.6f}:d={fade_duration:.6f}:alpha=1,"
                        f"fade=t=out:st={fade_out_start:.6f}:d={fade_duration:.6f}:alpha=1[caption{index}]"
                    )
                graph.append(
                    f"[base{index}][caption{index}]overlay=x=0:y=0:shortest=1:format=auto,"
                    f"trim=end_frame={frame_count},setsar=1,format=yuv420p,{color_metadata},"
                    f"fps=fps={fps},settb=1/{fps},tpad=stop_mode=clone:stop_duration={1 / fps:.9f},"
                    f"fps=fps={fps},trim=end_frame={frame_count},settb=1/{fps}[{clip}]"
                )
            else:
                # A silent visual-breath scene has no caption PNG or overlay input.
                graph.append(
                    f"[base{index}]fps=fps={fps},settb=1/{fps},setsar=1,format=yuv420p,"
                    f"trim=end_frame={frame_count}[{clip}]"
                )
        elif segment.kind in {"opening_black", "pre_credits_black"}:
            graph.append(
                f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps={fps},trim=end_frame={frame_count},"
                f"setsar=1,format=yuv420p,{color_metadata},"
                f"tpad=stop_mode=clone:stop_duration={1 / fps:.9f},fps=fps={fps},"
                f"trim=end_frame={frame_count},settb=1/{fps}[{clip}]"
            )
        elif segment.kind == "credits":
            credits_index = indexes[1]
            graph.append(f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps={fps},trim=end_frame={frame_count}[creditbg{index}]")
            # Begin exactly below the frame, and finish with the full transparent
            # credits canvas above it at the scheduled end of this segment.
            scroll_duration_s = segment.duration_frames / fps
            y = f"{height}-({height}+overlay_h)*t/{scroll_duration_s:.9f}"
            graph.append(
                f"[{credits_index}:v]format=rgba[credittext{index}];"
                f"[creditbg{index}][credittext{index}]overlay=x=(W-w)/2:y='{y}':eval=frame:shortest=1,"
                f"trim=end_frame={frame_count},setsar=1,format=yuv420p,{color_metadata},"
                f"fps=fps={fps},settb=1/{fps},tpad=stop_mode=clone:stop_duration={1 / fps:.9f},"
                f"fps=fps={fps},trim=end_frame={frame_count},settb=1/{fps}[{clip}]"
            )
        else:
            raise RenderError(f"Nieznany typ segmentu renderowania: {segment.kind}.")

    if transition_indices is not None and len(transition_indices) != len(plan.transitions):
        raise RenderError("Liczba indeksów przejść nie pasuje do osi czasu.")
    current = clip_labels[0]
    for transition_index, (next_clip, transition) in enumerate(zip(clip_labels[1:], plan.transitions), start=1):
        output_label = f"xf{transition_index}"
        offset_s = transition.offset_frame / fps
        duration_s = transition.duration_frames / fps
        next_segment = plan.segments[transition_index]
        transition_cycle_index = (
            transition_indices[transition_index - 1]
            if transition_indices is not None
            else transition_index - 1
        )
        current_segment = plan.segments[transition_index - 1]
        transition_name = (
            "fade"
            if next_segment.kind in {"opening_black", "pre_credits_black"}
            or current_segment.kind == "opening_black"
            or (forced_fade_indices is not None and transition_cycle_index in forced_fade_indices)
            else config.transitions[transition_cycle_index % len(config.transitions)]
        )
        graph.append(
            f"[{current}][{next_clip}]xfade=transition={transition_name}:duration={duration_s:.9f}:offset={offset_s:.9f},"
            f"setpts=PTS-STARTPTS,fps=fps={fps},settb=1/{fps},setsar=1,format=yuv420p,"
            f"{color_metadata}[{output_label}]"
        )
        current = output_label
    graph.append(
        f"[{current}]trim=end_frame={plan.total_frames},setpts=PTS-STARTPTS,setsar=1,"
        f"format=yuv420p,{color_metadata},fps=fps={fps},settb=1/{fps}[vout]"
    )

    if music is not None:
        if not audio_indexes:
            raise RenderError("Błąd wewnętrzny: brak wejść audio.")
        if len(audio_indexes) == 1:
            music_label = "music0"
            graph.append(
                f"[{audio_indexes[0]}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[{music_label}]"
            )
        else:
            normalized: list[str] = []
            for track_index, input_index in enumerate(audio_indexes):
                label = f"music{track_index}"
                graph.append(
                    f"[{input_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[{label}]"
                )
                normalized.append(label)
            if music.crossfade_s > 0:
                current_audio = normalized[0]
                for index, next_audio in enumerate(normalized[1:], start=1):
                    joined = f"musicjoin{index}"
                    graph.append(
                        f"[{current_audio}][{next_audio}]acrossfade=d={music.crossfade_s:.6f}:c1=tri:c2=tri[{joined}]"
                    )
                    current_audio = joined
                music_label = current_audio
            else:
                concat_inputs = "".join(f"[{label}]" for label in normalized)
                graph.append(f"{concat_inputs}concat=n={len(normalized)}:v=0:a=1[musicconcat]")
                music_label = "musicconcat"
        if music.loops_for(plan.duration_s):
            if len(audio_indexes) == 1:
                # The single-file input is looped by -stream_loop, so no aloop filter is needed.
                looped_label = music_label
            else:
                sample_count = max(1, int(round(music.duration_s * 48000)))
                graph.append(f"[{music_label}]aloop=loop=-1:size={sample_count}[musicloop]")
                looped_label = "musicloop"
        else:
            looped_label = music_label
        total_s = plan.duration_s
        fade_in = min(config.music_fade_in_s, total_s)
        fade_out = min(config.music_fade_out_s, total_s)
        fade_out_start = max(0.0, total_s - fade_out)
        graph.append(
            f"[{looped_label}]atrim=duration={total_s:.9f},asetpts=PTS-STARTPTS,"
            f"volume={config.music_volume:.6f},afade=t=in:st=0:d={fade_in:.6f},"
            f"afade=t=out:st={fade_out_start:.9f}:d={fade_out:.6f}[aout]"
        )
    return ";\n".join(graph)


def build_ffmpeg_command(
    ffmpeg: str,
    output_path: Path,
    filter_script: Path,
    plan: RenderPlan,
    assets: list[SegmentAsset],
    *,
    music: MusicPlan | None,
    config: RenderConfig,
    credits_layout: CreditsLayout,
    transition_indices: list[int] | None = None,
    forced_fade_indices: set[int] | None = None,
    intermediate: bool = False,
) -> tuple[list[str], str]:
    if len(assets) != len(plan.segments):
        raise RenderError("Liczba zasobów nie pasuje do segmentów osi czasu.")
    command = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error"]
    input_indexes: list[tuple[int, ...]] = []
    input_index = 0
    for asset in assets:
        indexes = [input_index]
        if asset.is_video:
            command.extend(["-i", str(asset.primary)])
        else:
            command.extend(["-loop", "1", "-framerate", str(plan.profile.fps), "-i", str(asset.primary)])
        input_index += 1
        if asset.secondary is not None:
            indexes.append(input_index)
            command.extend(["-loop", "1", "-framerate", str(plan.profile.fps), "-i", str(asset.secondary)])
            input_index += 1
        input_indexes.append(tuple(indexes))
    audio_indexes: list[int] = []
    if music is not None:
        for track_index, track in enumerate(music.tracks):
            if len(music.tracks) == 1 and music.loops_for(plan.duration_s):
                command.extend(["-stream_loop", "-1"])
            command.extend(["-i", str(track.path)])
            audio_indexes.append(input_index)
            input_index += 1
    graph = _build_filter_graph(
        plan,
        assets,
        input_indexes=input_indexes,
        audio_indexes=tuple(audio_indexes),
        music=music,
        config=config,
        credits_layout=credits_layout,
        transition_indices=transition_indices,
        forced_fade_indices=forced_fade_indices,
    )
    filter_script.parent.mkdir(parents=True, exist_ok=True)
    filter_script.write_text(graph, encoding="utf-8", newline="\n")
    # FFmpeg's file-backed option syntax avoids Windows command-line length
    # limits for larger storyboards; run_render falls back for older releases.
    command.extend(["-/filter_complex", str(filter_script), "-map", "[vout]"])
    if music is not None:
        command.extend(["-map", "[aout]"])
    else:
        command.append("-an")
    profile = plan.profile
    if intermediate:
        command.extend(
            [
                "-frames:v", str(plan.total_frames),
                "-c:v", "ffv1",
                "-level", "3",
                "-pix_fmt", "yuv420p",
                "-r", str(profile.fps),
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-fflags", "+bitexact",
                "-map_metadata", "-1",
            ]
        )
    else:
        gop = max(1, round(profile.fps / 2))
        command.extend(
            [
                "-frames:v", str(plan.total_frames),
                "-c:v", "libx264",
                "-profile:v", "high",
                "-preset", profile.preset,
                "-crf", str(profile.crf),
                "-pix_fmt", "yuv420p",
                "-r", str(profile.fps),
                "-g", str(gop),
                "-keyint_min", str(gop),
                "-sc_threshold", "0",
                "-flags:v", "+cgop",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-colorspace", "bt709",
                "-fflags", "+bitexact",
                "-map_metadata", "-1",
                "-metadata", "creation_time=1970-01-01T00:00:00Z",
                "-movflags", "+faststart",
            ]
        )
    if config.threads:
        command.extend(["-threads:v", str(config.threads)])
    if music is not None and not intermediate:
        command.extend(
            [
                "-c:a", "aac",
                "-profile:a", "aac_low",
                "-b:a", profile.audio_bitrate,
                "-ac", "2",
                "-ar", "48000",
            ]
        )
    command.extend(["-t", f"{plan.duration_s:.9f}", "-y", str(output_path)])
    return command, graph


def _prepare_assets(
    plan: RenderPlan,
    *,
    title: str,
    subtitle: str | None,
    year: str | None,
    credits_layout: CreditsLayout,
    config: RenderConfig,
    font_path: Path,
    temporary_dir: Path,
) -> list[SegmentAsset]:
    width, height = plan.profile.width, plan.profile.height
    assets: list[SegmentAsset] = []
    for index, segment in enumerate(plan.segments):
        if segment.kind == "intro":
            card = _title_card(title, subtitle, year, (width, height), font_path)
            path = temporary_dir / f"segment-{index:03d}-intro.png"
            card.save(path, format="PNG", optimize=False)
            card.close()
            assets.append(SegmentAsset(path))
        elif segment.kind == "scene":
            assert segment.scene is not None
            frame = prepare_scene_frame(segment.scene.image_path, width, height, config.portrait_background)
            frame_path = temporary_dir / f"segment-{index:03d}-photo.jpg"
            frame.save(frame_path, format="JPEG", quality=95, subsampling=0, optimize=False)
            caption_path = None
            if segment.scene.caption.strip():
                caption_path = temporary_dir / f"segment-{index:03d}-caption.png"
                render_caption_png(
                    segment.scene.caption,
                    caption_path,
                    width=width,
                    height=height,
                    font_path=font_path,
                    style=config.caption_style,
                    background_image=frame,
                )
            frame.close()
            assets.append(SegmentAsset(frame_path, caption_path))
        elif segment.kind in {"opening_black", "pre_credits_black"}:
            background_path = temporary_dir / f"segment-{index:03d}-{segment.kind}.png"
            background = Image.new("RGB", (width, height), (0, 0, 0))
            background.save(background_path, format="PNG", optimize=False)
            background.close()
            assets.append(SegmentAsset(background_path))
        elif segment.kind == "credits":
            background_path = temporary_dir / f"segment-{index:03d}-credits-bg.png"
            background = Image.new("RGB", (width, height), (0, 0, 0))
            background.save(background_path, format="PNG", optimize=False)
            background.close()
            credits_path = temporary_dir / f"segment-{index:03d}-credits.png"
            render_credits_image(credits_layout, credits_path, width=width, font_path=font_path)
            assets.append(SegmentAsset(background_path, credits_path))
        elif segment.kind == "end":
            card = _end_card(title, subtitle, year, (width, height), font_path)
            path = temporary_dir / f"segment-{index:03d}-end.png"
            card.save(path, format="PNG", optimize=False)
            card.close()
            assets.append(SegmentAsset(path))
        else:
            raise RenderError(f"Nieznany typ segmentu renderowania: {segment.kind}.")
    return assets



_DIRECT_RENDER_SEGMENT_LIMIT = 12
_RENDER_BATCH_SIZE = 4


def _execute_ffmpeg(command: list[str], *, stage: str) -> None:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if (
            result.returncode != 0
            and "filter_complex" in (result.stderr or "")
            and "Unrecognized option" in (result.stderr or "")
            and "-/filter_complex" in command
        ):
            compatible_command = list(command)
            compatible_command[compatible_command.index("-/filter_complex")] = "-filter_complex_script"
            result = subprocess.run(compatible_command, check=False, capture_output=True, text=True)
    except OSError as exc:
        raise RenderError(f"Nie udało się uruchomić ffmpeg ({stage}).") from exc
    if result.returncode != 0:
        detail = [line.rstrip() for line in (result.stderr or "").splitlines() if line.strip()]
        message = "\n".join(detail[-20:]) if detail else "brak szczegółów"
        raise RenderError(f"ffmpeg zakończył pracę błędem podczas etapu `{stage}`:\n{message}")


def _pace_transition_seconds(storyboard_path: Path, config_path: str | os.PathLike[str] | None) -> float | None:
    try:
        storyboard = _load_json(storyboard_path, description="storyboard.json")
    except RenderError:
        return None
    pace = storyboard.get("pace")
    transitions = {"spokojne": 1.2, "naturalne": 1.0, "dynamiczne": 0.7}
    if pace not in transitions:
        return None
    selected_config = Path(config_path).expanduser() if config_path is not None else _repo_root() / "config.yaml"
    if selected_config.is_file():
        try:
            raw = _load_yaml(selected_config, description=selected_config.name)
            render_values = raw.get("render", {}) if isinstance(raw, dict) else {}
            if isinstance(render_values, dict) and "transition_s" in render_values:
                return None
        except RenderError:
            return None
    return transitions[pace]


def run_render(
    project_id: str,
    *,
    project_dir: str | os.PathLike[str] | None = None,
    config_path: str | os.PathLike[str] | None = None,
    profile: str = "draft",
    music_path: str | os.PathLike[str] | None = None,
    credits_path: str | os.PathLike[str] | None = None,
    include_credits: bool | None = None,
    output_path: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    force: bool = False,
    stream: TextIO | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Render a project; progress_callback receives (completed_scenes, total_scenes, message)."""
    output_stream = stream or sys.stdout
    slug = _safe_project_id(project_id)
    ffmpeg, ffprobe = _require_binaries()
    config, profiles, config_dir = load_render_config(config_path)
    if include_credits is not None and not isinstance(include_credits, bool):
        raise RenderError("include_credits musi mieć wartość logiczną.")
    if include_credits is not None:
        config = replace(config, include_credits=include_credits)
    if profile not in profiles:
        raise RenderError("--profile musi mieć wartość `draft` albo `final`.")
    render_profile = profiles[profile]
    folder = (
        Path(project_dir).expanduser().resolve(strict=True)
        if project_dir is not None
        else _repo_root() / "data" / "story_projects" / slug
    )
    if not folder.is_dir():
        raise RenderError("--project-dir musi wskazywać istniejący katalog projektu.")
    photos, storyboard_scenes, source_root, title = _load_project(slug, folder)
    pace_transition = _pace_transition_seconds(folder / "storyboard.json", config_path)
    if pace_transition is not None:
        config = replace(config, transition_s=pace_transition)
    scenes = _inspect_scenes(storyboard_scenes, photos, source_root, limit=limit)
    credits = load_credits(credits_path, config)
    subtitle, year = _title_metadata(config, credits)
    font_path = _resolve_font_path(config.font_path, config_dir)
    credits_layout = layout_credits(title, credits, width=render_profile.width, font_path=font_path)
    credits_duration = _credit_duration(
        credits_layout, config, width=render_profile.width, height=render_profile.height
    )
    plan = build_timeline_plan(
        scenes,
        render_profile,
        config,
        credits_duration_s=credits_duration,
        credits_line_count=credits_layout.line_count,
    )
    music = _load_audio_tracks(music_path, ffprobe, config.music_crossfade_s) if music_path is not None else None
    output_candidate = (
        Path(output_path).expanduser()
        if output_path is not None
        else folder / f"output_{profile}.mp4"
    )
    if _is_link_or_junction(output_candidate):
        raise RenderError("--output jest symlinkiem/junction; wskaż zwykły plik wynikowy.")
    output_file = output_candidate.resolve(strict=False)
    if output_file.suffix.casefold() != ".mp4":
        raise RenderError("--output musi wskazywać plik z rozszerzeniem .mp4.")
    if _within_source(output_file, source_root):
        raise RenderError("Plik wynikowy nie może znajdować się w katalogu oryginalnych zdjęć.")
    if output_file.exists() and output_file.is_dir():
        raise RenderError("--output wskazuje katalog, a nie plik MP4.")
    if output_file.exists() and not force and not dry_run:
        raise RenderError("Plik MP4 już istnieje. Dodaj --force, aby go zastąpić.")
    _print_plan(
        plan,
        project_id=slug,
        output_path=output_file,
        scenes=scenes,
        music=music,
        title=title,
        dry_run=dry_run,
        stream=output_stream,
    )
    if dry_run:
        print("DRY-RUN: dostępność ffmpeg/ffprobe i wejścia sprawdzone; plik MP4 nie został utworzony.", file=output_stream)
        return {
            "dry_run": True,
            "profile": profile,
            "scene_count": plan.scene_count,
            "duration_s": plan.duration_s,
            "total_frames": plan.total_frames,
            "output": str(output_file),
        }

    output_file.parent.mkdir(parents=True, exist_ok=True)

    def report_progress(message: str, completed_scenes: int) -> None:
        print(message, file=output_stream, flush=True)
        if progress_callback is not None:
            progress_callback(completed_scenes, len(scenes), message)

    try:
        with tempfile.TemporaryDirectory(prefix="photo-inventory-render-") as temporary:
            temporary_dir = Path(temporary)
            report_progress(f"Przygotowywanie zasobów dla {len(scenes)} scen...", 0)
            assets = _prepare_assets(
                plan,
                title=title,
                subtitle=subtitle,
                year=year,
                credits_layout=credits_layout,
                config=config,
                font_path=font_path,
                temporary_dir=temporary_dir,
            )
            temp_output: Path
            if len(plan.segments) > _DIRECT_RENDER_SEGMENT_LIMIT:
                batches = _split_render_plan(plan, _RENDER_BATCH_SIZE)
                chunk_paths: list[Path] = []
                completed_scenes = 0
                for batch_number, batch in enumerate(batches, start=1):
                    batch_segments = plan.segments[batch.start_index:batch.stop_index]
                    batch_scene_count = sum(segment.kind == "scene" for segment in batch_segments)
                    if batch_scene_count:
                        first_scene = completed_scenes + 1
                        last_scene = completed_scenes + batch_scene_count
                        stage = f"Renderowanie scen {first_scene}–{last_scene}/{len(scenes)} (pakiet {batch_number}/{len(batches)})..."
                    else:
                        stage = f"Renderowanie plansz końcowych (pakiet {batch_number}/{len(batches)})..."
                    report_progress(stage, completed_scenes)
                    chunk_path = temporary_dir / f"render-batch-{batch_number:03d}.mkv"
                    batch_filter = temporary_dir / f"filter-batch-{batch_number:03d}.txt"
                    batch_assets = assets[batch.start_index:batch.stop_index]
                    batch_command, _batch_graph = build_ffmpeg_command(
                        ffmpeg,
                        chunk_path,
                        batch_filter,
                        batch.plan,
                        batch_assets,
                        music=None,
                        config=config,
                        credits_layout=credits_layout,
                        transition_indices=list(range(batch.start_index, batch.stop_index - 1)),
                        intermediate=True,
                    )
                    _execute_ffmpeg(batch_command, stage=stage)
                    if not chunk_path.is_file() or chunk_path.stat().st_size == 0:
                        raise RenderError(f"ffmpeg nie utworzył prawidłowego pliku pośredniego dla {stage}.")
                    chunk_paths.append(chunk_path)
                    completed_scenes += batch_scene_count
                    report_progress(f"Pakiet {batch_number}/{len(batches)} gotowy — {completed_scenes}/{len(scenes)} scen.", completed_scenes)

                combine_stage = "Łączenie segmentów i kodowanie końcowe..."
                report_progress(combine_stage, completed_scenes)
                combined_plan, transition_indices = _combine_batch_plans(plan, batches)
                combined_assets = [SegmentAsset(path, is_video=True) for path in chunk_paths]
                filter_script = temporary_dir / "filter-final.txt"
                descriptor, temp_name = tempfile.mkstemp(
                    prefix=f".{output_file.stem}.render-", suffix=".mp4", dir=output_file.parent
                )
                os.close(descriptor)
                temp_output = Path(temp_name)
                temp_output.unlink()
                command, _graph = build_ffmpeg_command(
                    ffmpeg,
                    temp_output,
                    filter_script,
                    combined_plan,
                    combined_assets,
                    music=music,
                    config=config,
                    credits_layout=credits_layout,
                    transition_indices=transition_indices,
                    forced_fade_indices=_forced_fade_indices(plan),
                )
                _execute_ffmpeg(command, stage=combine_stage)
            else:
                report_progress(f"Renderowanie {len(scenes)} scen i kodowanie końcowe...", 0)
                filter_script = temporary_dir / "filter_complex.txt"
                descriptor, temp_name = tempfile.mkstemp(
                    prefix=f".{output_file.stem}.render-", suffix=".mp4", dir=output_file.parent
                )
                os.close(descriptor)
                temp_output = Path(temp_name)
                temp_output.unlink()
                command, _graph = build_ffmpeg_command(
                    ffmpeg,
                    temp_output,
                    filter_script,
                    plan,
                    assets,
                    music=music,
                    config=config,
                    credits_layout=credits_layout,
                )
                _execute_ffmpeg(command, stage="render i kodowanie końcowe")

            if not temp_output.is_file() or temp_output.stat().st_size == 0:
                raise RenderError("ffmpeg nie utworzył prawidłowego pliku tymczasowego MP4.")
            if output_file.exists() and not force:
                raise RenderError("Plik MP4 pojawił się w trakcie renderowania; nie został nadpisany. Użyj --force po sprawdzeniu.")
            try:
                os.replace(temp_output, output_file)
            except PermissionError as exc:
                raise RenderError(
                    f"Nie można zastąpić pliku MP4 {output_file.name}; zamknij go w odtwarzaczu lub innym programie i spróbuj ponownie."
                ) from exc
            report_progress(f"Render zakończony — {len(scenes)}/{len(scenes)} scen.", len(scenes))
    finally:
        # If FFmpeg failed, do not leave a partial output beside the project.
        try:
            temp_output.unlink(missing_ok=True)
        except (UnboundLocalError, OSError):
            pass
    print(f"Render gotowy: {output_file}", file=output_stream)
    return {
        "dry_run": False,
        "profile": profile,
        "scene_count": plan.scene_count,
        "duration_s": plan.duration_s,
        "total_frames": plan.total_frames,
        "output": str(output_file),
    }


def build_render_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-inventory render",
        description="Tworzy deterministyczny, lokalny reportaż MP4 z manifest.json i storyboard.json.",
    )
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--project-dir", help="Katalog projektu; domyślnie data/story_projects/<id>/.")
    parser.add_argument("--config", default="config.yaml", help="Ustawienia renderowania; domyślnie config.yaml.")
    parser.add_argument("--profile", choices=("draft", "final"), default="draft")
    parser.add_argument("--music", help="Plik MP3/WAV/M4A/AAC/FLAC albo katalog z utworami.")
    parser.add_argument("--credits", help="Lokalny plik credits YAML lub Markdown.")
    parser.add_argument("--no-credits", action="store_true", help="Pomiń segment napisów końcowych.")
    parser.add_argument("--output", help="Docelowy plik MP4; domyślnie output_<profile>.mp4 w katalogu projektu.")
    parser.add_argument("--limit", type=int, help="Renderuj pierwsze N scen (intro, napisy końcowe i THE END pozostają).")
    parser.add_argument("--dry-run", action="store_true", help="Sprawdza wejścia, narzędzia i oś czasu bez kodowania MP4.")
    parser.add_argument("--force", action="store_true", help="Pozwala zastąpić istniejący plik MP4.")
    return parser


def render_main(argv: list[str]) -> int:
    args = build_render_parser().parse_args(argv)
    try:
        run_render(
            args.project_id,
            project_dir=args.project_dir,
            config_path=args.config,
            profile=args.profile,
            music_path=args.music,
            credits_path=args.credits,
            include_credits=False if args.no_credits else None,
            output_path=args.output,
            limit=args.limit,
            dry_run=args.dry_run,
            force=args.force,
        )
    except (OSError, ValueError, RenderError) as exc:
        print(f"Błąd renderowania: {exc}", file=sys.stderr)
        return 2
    return 0
