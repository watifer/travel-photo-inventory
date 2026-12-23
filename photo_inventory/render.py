"""Deterministic local video renderer using Pillow and the FFmpeg executables.

The renderer reads the project manifest, original images, and a validated
storyboard without modifying any of them. All intermediate images are created
in a temporary directory and the completed MP4 is atomically placed at the
requested output path.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator, TextIO

from .video_comments import COMMENT_FADE_S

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
    landscape_fit: str = "fill"
    caption_style: str = "cinema"
    font_path: str | None = None
    subtitle: str | None = None
    year: str | None = None
    transition_s: float = 1.0
    transitions: tuple[str, ...] = ("fade", "smoothleft", "fade", "smoothright")
    ken_burns_zoom: float = 0.15
    ken_burns_pan: float | None = None
    ken_burns_zoom_scale: float = 1.0
    ken_burns_pan_scale: float = 1.0
    ken_burns_supersample: int = 2
    crop_vertical_bias: float = 0.38
    credits_scroll_px_per_s: float = 70.0
    intro_duration_s: float = 3.0
    first_scene_fade_in_s: float = 1.5
    last_scene_fade_out_s: float = 2.0
    pre_credits_black_s: float = 1.0
    credits_duration_s: float = 6.0
    credit_seconds_per_line: float = 0.7
    outro_duration_s: float = 3.0
    music_fade_in_s: float = 1.0
    music_fade_out_s: float = 4.0
    subtitle_chars_per_s: float = 14.0
    subtitle_tail_s: float = 2.0
    default_photo_duration_s: float = 5.0
    default_empty_scene_duration_s: float = 3.5
    music_volume: float = 0.2
    music_crossfade_s: float = 0.5
    video_default_clip_s: float = 5.0
    video_audio_duck_level: float = 0.45
    video_audio_duck_fade_down_s: float = 0.45
    video_audio_duck_fade_up_s: float = 0.60
    video_audio_fade_s: float = 0.30
    video_audio_volume: float = 1.0
    video_audio_target_rms_dbfs: float = -20.0
    video_audio_max_gain_db: float = 12.0
    video_audio_peak_ceiling_dbfs: float = -1.5
    video_audio_min_active_rms_dbfs: float = -50.0
    narration_mode: str = "subtitles"
    voice_id: str = "bodi"
    voice_speed: str = "normal"
    include_intro: bool = True
    include_credits: bool = True
    include_outro: bool = True
    threads: int = 0
    parallel_batches: int = 0
    video_encoder: str = "libx264"
    profiles: dict[str, RenderProfile] | None = None

    def __post_init__(self) -> None:
        if self.ken_burns_pan is None:
            object.__setattr__(self, "ken_burns_pan", 0.95 if self.landscape_fit == "fill" else 0.60)


@dataclass(frozen=True)
class RenderScene:
    scene_order: int
    photo_id: str | None
    caption: str
    duration_s: float
    image_path: Path | None
    relative_path: str
    image_width: int
    image_height: int
    scene_type: str = "photo"
    clip_start_s: float = 0.0
    clip_end_s: float = 0.0
    video_audio: str = "muted"
    has_audio: bool = False
    preserve_full_frame: bool = False
    # Stage 4B: all (at_s, text) comments of a video scene, sorted; out-of-clip ones are skipped.
    comments: tuple[tuple[float, str], ...] = ()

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
    source_duration_frames: int | None = None
    source_input_frames: int | None = None
    trim_start_frames: int = 0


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
    total_motion_count: int | None = None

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
    # Stage 4B: (png, start_s, end_s) subtitle comments for a video clip, in clip-relative seconds.
    overlays: tuple[tuple[Path, float, float], ...] = ()


@dataclass(frozen=True)
class RenderBatch:
    start_index: int
    stop_index: int
    plan: RenderPlan
    asset_indexes: tuple[int, ...] = ()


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


def _tts_voice_catalog(
    tts_config_path: str | os.PathLike[str] | None,
) -> tuple[dict[str, dict[str, str]], str]:
    """Voices available for `render.voice_id`, read from the active TTS config."""
    from .tts import VOICE_PRESETS, default_voice_id, load_tts_config
    try:
        voices = load_tts_config(tts_config_path).voices or {}
    except (OSError, ValueError):
        # A broken `tts` section is reported by the TTS loader itself when a
        # voiceover render actually needs it; plain renders keep working.
        voices = {}
    catalog = dict(voices) if voices else dict(VOICE_PRESETS)
    return catalog, default_voice_id(catalog)


def load_render_config(
    path: str | os.PathLike[str] | None = None,
    *,
    tts_config_path: str | os.PathLike[str] | None = None,
) -> tuple[RenderConfig, dict[str, RenderProfile], Path]:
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
    landscape_fit = _config_text(section, "landscape_fit", "fill")
    if landscape_fit not in {"blur", "fill"}:
        raise RenderError("landscape_fit musi mieć wartość `blur` albo `fill`.")
    caption_style = _config_text(section, "caption_style", "cinema")
    if caption_style not in {"shadow", "box", "cinema", "adaptive"}:
        raise RenderError("caption_style musi mieć wartość `shadow`, `box`, `cinema` albo `adaptive`.")
    font_path = _config_text(section, "font_path")
    subtitle = _config_text(section, "subtitle")
    year = _config_text(section, "year")
    transition_s = _config_float(section, "transition_s", 1.0, 0.1, 3.0)
    transitions = _config_transitions(section)
    ken_burns_zoom = _config_float(section, "ken_burns_zoom", 0.15, 0.0, 0.5)
    default_pan = 0.95 if landscape_fit == "fill" else 0.60
    ken_burns_pan = _config_float(section, "ken_burns_pan", default_pan, 0.0, 1.0)
    ken_burns_zoom_scale = _config_float(section, "ken_burns_zoom_scale", 1.0, 0.25, 2.0)
    ken_burns_pan_scale = _config_float(section, "ken_burns_pan_scale", 1.0, 0.25, 2.0)
    ken_burns_supersample = _config_int(section, "ken_burns_supersample", 2, 1, 3)
    crop_vertical_bias = _config_float(section, "crop_vertical_bias", 0.38, 0.0, 1.0)
    credits_scroll_px_per_s = _config_float(section, "credits_scroll_px_per_s", 70.0, 30.0, 500.0)
    intro_duration_s = _config_float(section, "intro_duration_s", 3.0, 0.5, 30.0)
    first_scene_fade_in_s = _config_float(section, "first_scene_fade_in_s", 1.5, 0.0, 30.0)
    last_scene_fade_out_s = _config_float(section, "last_scene_fade_out_s", 2.0, 0.0, 30.0)
    pre_credits_black_s = _config_float(section, "pre_credits_black_s", 1.0, 0.1, 30.0)
    credits_duration_s = _config_float(section, "credits_duration_s", 6.0, 1.0, 120.0)
    credit_seconds_per_line = _config_float(section, "credit_seconds_per_line", 0.7, 0.1, 10.0)
    outro_duration_s = _config_float(section, "outro_duration_s", 3.0, 0.5, 30.0)
    music_fade_in_s = _config_float(section, "music_fade_in_s", 1.0, 0.0, 30.0)
    music_fade_out_s = _config_float(section, "music_fade_out_s", 4.0, 0.0, 30.0)
    subtitle_chars_per_s = _config_float(section, "subtitle_chars_per_s", 14.0, 4.0, 40.0)
    subtitle_tail_s = _config_float(section, "subtitle_tail_s", 2.0, 0.0, 10.0)
    default_photo_duration_s = _config_float(section, "default_photo_duration_s", 5.0, 0.5, 60.0)
    default_empty_scene_duration_s = _config_float(section, "default_empty_scene_duration_s", 3.5, 0.5, 60.0)
    music_volume = _config_float(section, "music_volume", 0.2, 0.0, 1.0)
    music_crossfade_s = _config_float(section, "music_crossfade_s", 0.5, 0.0, 5.0)
    video_default_clip_s = _config_float(section, "video_default_clip_s", 5.0, 0.5, 60.0)
    video_audio_duck_level = _config_float(section, "video_audio_duck_level", 0.45, 0.0, 1.0)
    if video_audio_duck_level == 0.0:
        raise RenderError("render.video_audio_duck_level musi być większe od 0 i nie większe niż 1.")
    video_audio_duck_fade_down_s = _config_float(section, "video_audio_duck_fade_down_s", 0.45, 0.0, 10.0)
    if video_audio_duck_fade_down_s == 0.0:
        raise RenderError("render.video_audio_duck_fade_down_s musi być większe od 0 i nie większe niż 10.")
    video_audio_duck_fade_up_s = _config_float(section, "video_audio_duck_fade_up_s", 0.60, 0.0, 10.0)
    if video_audio_duck_fade_up_s == 0.0:
        raise RenderError("render.video_audio_duck_fade_up_s musi być większe od 0 i nie większe niż 10.")
    video_audio_fade_s = _config_float(section, "video_audio_fade_s", 0.30, 0.0, 5.0)
    video_audio_volume = _config_float(section, "video_audio_volume", 1.0, 0.0, 3.0)
    video_audio_target_rms_dbfs = _config_float(section, "video_audio_target_rms_dbfs", -20.0, -40.0, -6.0)
    video_audio_max_gain_db = _config_float(section, "video_audio_max_gain_db", 12.0, 0.0, 24.0)
    video_audio_peak_ceiling_dbfs = _config_float(section, "video_audio_peak_ceiling_dbfs", -1.5, -12.0, -0.1)
    video_audio_min_active_rms_dbfs = _config_float(section, "video_audio_min_active_rms_dbfs", -50.0, -80.0, -20.0)
    narration_mode = _config_text(section, "narration_mode", "subtitles") or "subtitles"
    available_voices, default_voice = _tts_voice_catalog(
        tts_config_path if tts_config_path is not None else config_path
    )
    voice_id = _config_text(section, "voice_id", default_voice) or default_voice
    voice_speed = _config_text(section, "voice_speed", "normal") or "normal"
    if narration_mode not in {"subtitles", "voiceover"}:
        raise RenderError("render.narration_mode musi mieć wartość `subtitles` albo `voiceover`.")
    if voice_id not in available_voices:
        raise RenderError(
            "render.voice_id musi być jednym z głosów z `tts.voices` "
            f"({', '.join(sorted(available_voices))})."
        )
    if voice_speed not in {"slow", "normal", "fast"}:
        raise RenderError("render.voice_speed musi mieć wartość `slow`, `normal` albo `fast`.")
    threads = _config_int(section, "threads", 0, 0, 256)
    parallel_batches = _config_int(section, "parallel_batches", 0, 0, 3)
    video_encoder = _config_text(section, "video_encoder", "libx264") or "libx264"
    if video_encoder not in {"libx264", "h264_qsv", "auto"}:
        raise RenderError("render.video_encoder musi mieć wartość `libx264`, `h264_qsv` albo `auto`.")
    include_intro = _config_bool(section, "include_intro", True)
    include_credits = _config_bool(section, "include_credits", True)
    include_outro = _config_bool(section, "include_outro", True)
    config = RenderConfig(
        portrait_background=portrait_background,
        landscape_fit=landscape_fit,
        caption_style=caption_style,
        font_path=font_path,
        subtitle=subtitle,
        year=year,
        transition_s=transition_s,
        transitions=transitions,
        ken_burns_zoom=ken_burns_zoom,
        ken_burns_pan=ken_burns_pan,
        ken_burns_zoom_scale=ken_burns_zoom_scale,
        ken_burns_pan_scale=ken_burns_pan_scale,
        ken_burns_supersample=ken_burns_supersample,
        crop_vertical_bias=crop_vertical_bias,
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
        subtitle_chars_per_s=subtitle_chars_per_s,
        subtitle_tail_s=subtitle_tail_s,
        default_photo_duration_s=default_photo_duration_s,
        default_empty_scene_duration_s=default_empty_scene_duration_s,
        music_volume=music_volume,
        music_crossfade_s=music_crossfade_s,
        video_default_clip_s=video_default_clip_s,
        video_audio_duck_level=video_audio_duck_level,
        video_audio_duck_fade_down_s=video_audio_duck_fade_down_s,
        video_audio_duck_fade_up_s=video_audio_duck_fade_up_s,
        video_audio_fade_s=video_audio_fade_s,
        video_audio_volume=video_audio_volume,
        video_audio_target_rms_dbfs=video_audio_target_rms_dbfs,
        video_audio_max_gain_db=video_audio_max_gain_db,
        video_audio_peak_ceiling_dbfs=video_audio_peak_ceiling_dbfs,
        video_audio_min_active_rms_dbfs=video_audio_min_active_rms_dbfs,
        narration_mode=narration_mode,
        voice_id=voice_id,
        voice_speed=voice_speed,
        include_intro=include_intro,
        include_credits=include_credits,
        include_outro=include_outro,
        threads=threads,
        parallel_batches=parallel_batches,
        video_encoder=video_encoder,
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
        media_type = photo.get("media_type", "photo")
        if media_type not in {"photo", "video"}:
            raise RenderError(f"Nieprawidłowy media_type dla elementu {photo_id}.")
        seen_ids.add(photo_id)
        photos.append({**photo, "media_type": media_type})

    storyboard = _load_json(project_dir / "storyboard.json", description="storyboard.json")
    if storyboard.get("schema_version") != STORYBOARD_SCHEMA:
        raise RenderError("Nieobsługiwana wersja storyboard.json; wygeneruj storyboard zgodny ze schematem storyboard-v1.")
    title = storyboard.get("title")
    scenes = storyboard.get("scenes")
    if not isinstance(title, str) or not title.strip() or not isinstance(scenes, list) or not scenes:
        raise RenderError("storyboard.json musi zawierać title oraz co najmniej jedną scenę.")
    by_id = {photo["photo_id"]: photo for photo in photos}
    checked_scenes: list[dict[str, Any]] = []
    seen_orders: set[int] = set()
    seen_photo_scenes: set[str] = set()
    for scene in scenes:
        if not isinstance(scene, dict):
            raise RenderError("storyboard.json zawiera nieprawidłową scenę.")
        order = scene.get("scene_order")
        scene_type = scene.get("scene_type", "photo")
        photo_id = scene.get("photo_id")
        caption = scene.get("caption", "")
        duration = scene.get("duration_s", 2.5 if scene_type == "title_card" else None)
        if isinstance(order, bool) or not isinstance(order, int) or order < 1 or order in seen_orders:
            raise RenderError("scene_order musi być dodatnie i unikalne.")
        if scene_type not in {"photo", "video", "title_card"}:
            raise RenderError(f"Nieobsługiwany scene_type w scenie {order}.")
        cleaned = dict(scene)
        if scene_type == "title_card":
            cleaned.pop("preserve_full_frame", None)
            if photo_id is not None:
                raise RenderError("Plansza title_card musi mieć photo_id: null.")
            maximum_duration = 120.0
        elif scene_type == "video":
            cleaned.pop("preserve_full_frame", None)
            media = by_id.get(photo_id)
            if media is None or media.get("media_type", "photo") != "video":
                raise RenderError(f"Scena wideo {order} nie wskazuje klipu wideo z manifestu.")
            media_duration = media.get("duration_s")
            if isinstance(media_duration, bool) or not isinstance(media_duration, (int, float)) or not math.isfinite(float(media_duration)) or media_duration <= 0:
                raise RenderError(f"Manifest zawiera nieprawidłowy duration_s dla wideo {photo_id}.")
            start = scene.get("clip_start_s", 0.0)
            end = scene.get("clip_end_s", min(float(media_duration), 5.0))
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in (start, end)):
                raise RenderError(f"Nieprawidłowe granice wycinka w scenie wideo {order}.")
            start, end = float(start), float(end)
            if start < 0 or end <= start or end > float(media_duration) or end - start + 1e-9 < min(1.0, float(media_duration)):
                raise RenderError(f"Wycinek w scenie wideo {order} wykracza poza plik albo jest za krótki.")
            duration = end - start
            supplied_duration = scene.get("duration_s", duration)
            if isinstance(supplied_duration, bool) or not isinstance(supplied_duration, (int, float)) or not math.isclose(float(supplied_duration), duration, rel_tol=0.0, abs_tol=1e-6):
                raise RenderError(f"duration_s sceny wideo {order} nie odpowiada granicom wycinka.")
            audio = scene.get("video_audio", "muted")
            if audio not in {"muted", "on"}:
                raise RenderError(f"video_audio sceny {order} musi mieć wartość muted albo on.")
            has_audio = bool(media.get("has_audio", False))
            if not has_audio:
                audio = "muted"
            caption = ""
            cleaned.update({"clip_start_s": start, "clip_end_s": end, "video_audio": audio, "has_audio": has_audio})
            maximum_duration = float(media_duration)
        else:
            media = by_id.get(photo_id)
            if media is None or media.get("media_type", "photo") == "video":
                raise RenderError(f"Scena zdjęciowa {order} nie wskazuje zdjęcia z manifestu.")
            if not isinstance(photo_id, str) or photo_id in seen_photo_scenes:
                raise RenderError(f"Storyboard zawiera powtórzone photo_id zdjęcia: {photo_id!r}.")
            seen_photo_scenes.add(photo_id)
            if scene.get("preserve_full_frame") is True:
                cleaned["preserve_full_frame"] = True
            else:
                cleaned.pop("preserve_full_frame", None)
            maximum_duration = 120.0
        if scene_type == "video":
            from .video_comments import normalize_comments
            try:
                cleaned["comments"] = normalize_comments(scene.get("comments"))
            except ValueError as exc:
                raise RenderError(f"Scena wideo {order}: {exc}") from exc
        else:
            cleaned.pop("comments", None)
        if not isinstance(caption, str) or len(caption.strip()) > 500:
            raise RenderError(f"caption dla sceny {order} musi być tekstem o długości do 500 znaków.")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or not 0 < float(duration) <= maximum_duration:
            raise RenderError(f"duration_s dla sceny {order} musi być większe od 0 i mieścić się w granicy.")
        seen_orders.add(order)
        checked_scenes.append({**cleaned, "scene_type": scene_type, "caption": caption.strip(), "duration_s": float(duration)})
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


def crop_eligibility_and_bands(width: int, height: int, crop_vertical_bias: float = 0.38) -> dict[str, Any]:
    """Return the 16:9 crop eligibility and the source-image crop bands (percent)."""
    if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
        return {"crop_eligible": False, "top_crop_percent": 0.0, "bottom_crop_percent": 0.0, "crop_vertical_bias": float(crop_vertical_bias) if isinstance(crop_vertical_bias, (int, float)) and not isinstance(crop_vertical_bias, bool) else 0.38}
    if isinstance(crop_vertical_bias, bool) or not isinstance(crop_vertical_bias, (int, float)) or not math.isfinite(float(crop_vertical_bias)) or not 0.0 <= float(crop_vertical_bias) <= 1.0:
        raise RenderError("crop_vertical_bias musi mieścić się w zakresie 0.0–1.0.")
    bias = float(crop_vertical_bias)
    eligible = width > height and width / height < (16 / 9) - 0.03
    if not eligible:
        top = bottom = 0.0
    else:
        f_keep = (width / height) / (16 / 9)
        f_crop = max(0.0, 1.0 - f_keep)
        top = f_crop * bias * 100.0
        bottom = f_crop * (1.0 - bias) * 100.0
    return {"crop_eligible": eligible, "top_crop_percent": top, "bottom_crop_percent": bottom, "crop_vertical_bias": bias}


def prepared_frame_cache_key(
    image_path: Path,
    width: int,
    height: int,
    *,
    landscape_fit: str = "fill",
    portrait_background: str = "blur",
    crop_vertical_bias: float = 0.38,
    preserve_full_frame: bool = False,
    ken_burns_zoom: float = 0.15,
    ken_burns_pan: float = 0.95,
    ken_burns_supersample: int = 2,
) -> str:
    """Fingerprint source and every option that can change prepared motion frames."""
    try:
        source_stat = image_path.stat()
    except OSError as exc:
        raise RenderError(f"Nie można odczytać zdjęcia {image_path.name}.") from exc
    key_data = {
        "schema": 3,
        "preserve_full_frame": bool(preserve_full_frame),
        "preserve_background_blur_ratio": 0.025,
        "preserve_background_blur_min_px": 8,
        "preserve_background_brightness": 0.55,
        "source": str(image_path.resolve()),
        "size": source_stat.st_size,
        "mtime_ns": source_stat.st_mtime_ns,
        "width": width,
        "height": height,
        "landscape_fit": landscape_fit,
        "portrait_background": portrait_background,
        "crop_vertical_bias": float(crop_vertical_bias),
        "ken_burns_zoom": float(ken_burns_zoom),
        "ken_burns_pan": float(ken_burns_pan),
        "ken_burns_supersample": int(ken_burns_supersample),
    }
    serialized = json.dumps(key_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def prepare_scene_frame(
    image_path: Path, width: int, height: int, portrait_background: str = "blur",
    crop_vertical_bias: float = 0.38, landscape_fit: str = "fill",
    preserve_full_frame: bool = False,
) -> Image.Image:
    """Orient via EXIF and compose a 16:9 frame with full-image fit or legacy fill."""
    if isinstance(crop_vertical_bias, bool) or not isinstance(crop_vertical_bias, (int, float)) or not math.isfinite(float(crop_vertical_bias)) or not 0.0 <= float(crop_vertical_bias) <= 1.0:
        raise RenderError("crop_vertical_bias musi mieścić się w zakresie 0.0–1.0.")
    if portrait_background not in {"blur", "black"}:
        raise RenderError("portrait_background musi mieć wartość `blur` albo `black`.")
    if landscape_fit not in {"blur", "fill"}:
        raise RenderError("landscape_fit musi mieć wartość `blur` albo `fill`.")
    oriented = _open_oriented_image(image_path)
    try:
        eligible = crop_eligibility_and_bands(oriented.width, oriented.height, crop_vertical_bias)["crop_eligible"]
        if landscape_fit == "fill" and preserve_full_frame and eligible:
            background = ImageOps.fit(oriented, (width, height), method=Image.Resampling.LANCZOS)
            background = background.filter(ImageFilter.GaussianBlur(radius=max(8, round(min(width, height) * 0.025))))
            background = ImageEnhance.Brightness(background).enhance(0.55)
            foreground = ImageOps.contain(oriented, (width, height), method=Image.Resampling.LANCZOS)
            try:
                background.paste(foreground, ((width - foreground.width) // 2, (height - foreground.height) // 2))
                return background
            finally:
                foreground.close()
        if landscape_fit == "fill" and oriented.height <= oriented.width:
            return ImageOps.fit(
                oriented, (width, height), method=Image.Resampling.LANCZOS,
                centering=(0.5, float(crop_vertical_bias)),
            )
        use_blurred_background = landscape_fit == "blur" or portrait_background == "blur"
        if not use_blurred_background:
            canvas = Image.new("RGB", (width, height), (0, 0, 0))
        else:
            background = ImageOps.fit(oriented, (width, height), method=Image.Resampling.LANCZOS)
            background = background.filter(ImageFilter.GaussianBlur(radius=max(8, round(min(width, height) * 0.025))))
            background = ImageEnhance.Brightness(background).enhance(0.55)
            canvas = background
        foreground = ImageOps.contain(oriented, (width, height), method=Image.Resampling.LANCZOS)
        canvas.paste(foreground, ((width - foreground.width) // 2, (height - foreground.height) // 2))
        foreground.close()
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


def _canonical_credit_heading(heading: str) -> str:
    folded = " ".join(heading.casefold().split())
    aliases = {
        "kto był": "Wystąpili",
        "wystąpili": "Wystąpili",
        "miejsca / wyprawa": "Film realizowany był w",
        "film realizowany był w": "Film realizowany był w",
        "lokalizacja": "Lokalizacja",
        "muzyka / inne": "Muzyka",
        "muzyka": "Muzyka",
    }
    return aliases.get(folded, heading.strip())


def _split_credit_items(text: str) -> list[str]:
    return [part.strip() for part in re.split(r",|\n", text) if part.strip()]


def _credits_rows(title: str, credits: CreditsData) -> tuple[CreditRow, ...]:
    rows = [CreditRow("title", title)]
    if credits.subtitle:
        rows.append(CreditRow("subtitle", credits.subtitle))
    if credits.year:
        rows.append(CreditRow("year", credits.year))
    for section in credits.sections:
        heading = _canonical_credit_heading(section.heading)
        normalized = heading.casefold()
        if heading:
            rows.append(CreditRow("heading", heading))
        if normalized in {"wystąpili", "film realizowany był w", "lokalizacja"}:
            for line in section.lines:
                rows.extend(CreditRow("body", item) for item in _split_credit_items(line))
        elif normalized == "muzyka":
            track_count = 0
            for line in section.lines:
                tracks = [part.strip() for part in line.splitlines() if part.strip()]
                for track in tracks:
                    if track_count:
                        rows.append(CreditRow("spacer", ""))
                    rows.extend(CreditRow("body", item) for item in _split_credit_items(track))
                    track_count += 1
        else:
            rows.extend(CreditRow("body", line) for line in section.lines)
    return tuple(rows)


_CREDIT_FONT_SIZES = {"title": 48, "subtitle": 30, "year": 27, "heading": 44, "body": 30, "spacer": 16}


def _credit_font_size(kind: str, scale: float) -> int:
    return max(18, round(_CREDIT_FONT_SIZES[kind] * scale))


def _credit_row_gap(kind: str, size: int) -> int:
    # Keep a heading visually attached to its first credit line; music-track
    # spacers retain a larger gap between separate songs.
    factor = {"title": 0.9, "heading": 0.25, "body": 0.65, "spacer": 2.5}.get(kind, 0.45)
    return round(size * factor)


def _credit_lead_gap(kind: str, previous_kind: str | None, size: int) -> int:
    if kind == "heading" and previous_kind in {"title", "subtitle", "year"}:
        return round(size * 0.8)
    if kind == "heading" and previous_kind is not None:
        # Include the previous row's ordinary bottom gap: the combined blank
        # space lands at roughly twice a regular body-row gap.
        return round(size * 0.4)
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
    requested_transition_frames = _round_frames(config.transition_s, profile.fps)
    safe_scene_frames = [
        _round_frames(scene.duration_s, profile.fps)
        for scene in scenes if scene.scene_type != "title_card"
    ]
    if safe_scene_frames:
        max_safe_transition = min(frame_count - 1 for frame_count in safe_scene_frames)
        if max_safe_transition < 1:
            raise RenderError("Klip lub scena jest zbyt krótka, aby połączyć ją przejściem.")
        transition_frames = min(requested_transition_frames, max_safe_transition)
    else:
        transition_frames = requested_transition_frames
    specs: list[tuple[str, str, int, RenderScene | None]] = []
    if config.include_intro:
        specs.extend([
            ("INTRO", "intro", _round_frames(config.intro_duration_s, profile.fps), None),
            ("CZARNA KŁADKA OTWARCIA", "opening_black", transition_frames, None),
        ])
    specs.extend(
        (f"{'PLANSZA' if scene.scene_type == 'title_card' else f'SCENA {scene.scene_order}'} · {scene.photo_id or 'pauza'}", "scene", max(_round_frames(scene.duration_s, profile.fps), transition_frames + 1) if scene.scene_type == "title_card" else _round_frames(scene.duration_s, profile.fps), scene)
        for scene in scenes
    )
    if config.include_credits or config.include_outro:
        pre_credits_frames = max(_round_frames(config.pre_credits_black_s, profile.fps), transition_frames)
        specs.append(("WYGASZENIE DO CZERNI + PAUZA", "pre_credits_black", pre_credits_frames, None))
    if config.include_credits:
        specs.append(("NAPISY KOŃCOWE", "credits", _round_frames(credits_duration_s, profile.fps), None))
    if config.include_outro:
        # The incoming xfade uses the first transition window of this clip. Add that
        # overlap before the full outro exposure so THE END stays fully readable for
        # the configured outro duration after the transition has completed.
        end_exposure_frames = _round_frames(config.outro_duration_s, profile.fps)
        specs.append(("THE END", "end", end_exposure_frames + transition_frames, None))
    if any(
        duration_frames <= transition_frames and kind not in {"opening_black", "pre_credits_black"}
        for _label, kind, duration_frames, _scene in specs
    ):
        raise RenderError("Każdy segment musi być dłuższy niż czas przenikania xfade.")

    segments: list[TimelineSegment] = []
    transitions: list[TimelineTransition] = []
    start_frame = 0
    motion_index = 0
    total_motion_count = sum(scene is not None and scene.scene_type == "photo" for _label, kind, _duration, scene in specs if kind == "scene")
    for index, (label, kind, duration_frames, scene) in enumerate(specs):
        input_frames = duration_frames + transition_frames if index < len(specs) - 1 else duration_frames
        is_photo_motion = kind == "scene" and scene is not None and scene.scene_type == "photo"
        segments.append(
            TimelineSegment(
                label, kind, start_frame, duration_frames, input_frames, scene,
                motion_index if is_photo_motion else None,
            )
        )
        if is_photo_motion:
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
        total_motion_count=total_motion_count,
    )


def _split_render_plan(plan: RenderPlan, batch_size: int) -> list[RenderBatch]:
    if batch_size < 1:
        raise RenderError("Rozmiar paczki renderowania musi być dodatni.")
    segment_count = len(plan.segments)
    if segment_count == 0:
        return []
    transition_frames = plan.transition_frames
    group_count = math.ceil(segment_count / batch_size)
    prefix_frames = [0]
    for segment in plan.segments:
        prefix_frames.append(prefix_frames[-1] + segment.duration_frames)

    # Minimize the sum of squared frame loads while retaining contiguous ranges.
    # This isolates exceptionally long videos instead of pairing them blindly
    # with a fixed number of neighboring short scenes.
    costs: list[list[int | None]] = [[None] * (segment_count + 1) for _ in range(group_count + 1)]
    previous_ends: list[list[int | None]] = [[None] * (segment_count + 1) for _ in range(group_count + 1)]
    costs[0][0] = 0
    for groups in range(1, group_count + 1):
        min_end, max_end = groups, segment_count - (group_count - groups)
        for end in range(min_end, max_end + 1):
            for start in range(groups - 1, end):
                prior_cost = costs[groups - 1][start]
                if prior_cost is None:
                    continue
                if start > 0:
                    first = plan.segments[start]
                    if first.kind in {"opening_black", "pre_credits_black"} and first.duration_frames <= transition_frames:
                        continue
                load = prefix_frames[end] - prefix_frames[start]
                candidate = prior_cost + load * load
                if costs[groups][end] is None or candidate < costs[groups][end]:
                    costs[groups][end] = candidate
                    previous_ends[groups][end] = start
    if costs[group_count][segment_count] is None:
        # Degenerate plans with more requested batches than valid transition
        # boundaries fall back to the safe greedy splitter.
        batches: list[RenderBatch] = []
        start = 0
        while start < segment_count:
            stop = min(start + batch_size, segment_count)
            while (stop < segment_count and plan.segments[stop].kind in {"opening_black", "pre_credits_black"}
                   and plan.segments[stop].duration_frames <= transition_frames):
                stop += 1
            batches.append(_build_render_batch(plan, start, stop))
            start = stop
        return batches

    boundaries: list[int] = [segment_count]
    end = segment_count
    for groups in range(group_count, 0, -1):
        start = previous_ends[groups][end]
        if start is None:
            raise RenderError("Nie udało się wyznaczyć ciągłych granic paczek.")
        boundaries.append(start)
        end = start
    boundaries.reverse()
    return [
        _build_render_batch(plan, start, stop)
        for start, stop in zip(boundaries, boundaries[1:])
    ]


def _build_render_batch(plan: RenderPlan, start: int, stop: int) -> RenderBatch:
    if not 0 <= start < stop <= len(plan.segments):
        raise RenderError("Nieprawidłowy zakres paczki renderowania.")
    tf = plan.transition_frames
    has_prefix = stop < len(plan.segments)
    original_segments = list(plan.segments[start:stop])
    batch_segments: list[TimelineSegment] = []
    transitions: list[TimelineTransition] = []
    source_indexes = list(range(start, stop))
    if has_prefix:
        source_indexes.append(stop)

    cursor = 0
    for local_index, source in enumerate(original_segments):
        incoming_trim = tf if start > 0 and local_index == 0 else 0
        visible_duration = source.duration_frames - incoming_trim
        available_frames = source.input_frames - incoming_trim
        if visible_duration <= 0 or available_frames <= 0:
            raise RenderError("Paczka renderowania zaczynałaby się od segmentu krótszego niż przejście.")
        batch_segments.append(
            TimelineSegment(
                source.label,
                source.kind,
                cursor,
                visible_duration,
                available_frames,
                source.scene,
                source.motion_index,
                source.duration_frames,
                source.input_frames,
                incoming_trim,
            )
        )
        cursor += visible_duration
        if local_index < len(original_segments) - 1:
            following = original_segments[local_index + 1]
            transitions.append(TimelineTransition(source.label, following.label, cursor, tf))
    if has_prefix:
        following = plan.segments[stop]
        batch_segments.append(
            TimelineSegment(
                f"{following.label} · prefiks przejścia",
                following.kind,
                cursor,
                tf,
                tf,
                following.scene,
                following.motion_index,
                following.duration_frames,
                following.input_frames,
                0,
            )
        )
        transitions.append(TimelineTransition(original_segments[-1].label, following.label, cursor, tf))
        cursor += tf

    total_frames = sum(segment.duration_frames for segment in batch_segments)
    if sum(segment.input_frames for segment in batch_segments) - tf * len(transitions) != total_frames:
        raise RenderError("Błąd wewnętrzny kompensacji klatek w paczce renderowania.")
    credits_line_count = plan.credits_line_count if any(segment.kind == "credits" for segment in batch_segments) else 0
    batch_plan = RenderPlan(
        profile=plan.profile,
        segments=tuple(batch_segments),
        transitions=tuple(transitions),
        transition_frames=tf,
        total_frames=total_frames,
        credits_line_count=credits_line_count,
        total_scene_count=plan.total_scene_count or plan.scene_count,
        total_motion_count=plan.total_motion_count,
    )
    return RenderBatch(start, stop, batch_plan, tuple(source_indexes))


def _combine_batch_plans(
    source_plan: RenderPlan,
    batches: list[RenderBatch],
) -> tuple[RenderPlan, list[int]]:
    segments: list[TimelineSegment] = []
    transitions: list[TimelineTransition] = []
    transition_indices: list[int] = []
    start_frame = 0
    for batch_index, batch in enumerate(batches):
        label = f"PAKIET {batch_index + 1}"
        duration_frames = batch.plan.total_frames
        segments.append(
            TimelineSegment(
                label,
                "chunk",
                start_frame,
                duration_frames,
                duration_frames,
            )
        )
        start_frame += duration_frames
        if batch_index < len(batches) - 1:
            transition_indices.append(batch.stop_index - 1)
    combined = RenderPlan(
        profile=source_plan.profile,
        segments=tuple(segments),
        transitions=tuple(transitions),
        transition_frames=source_plan.transition_frames,
        total_frames=source_plan.total_frames,
        credits_line_count=source_plan.credits_line_count,
        total_scene_count=source_plan.total_scene_count or source_plan.scene_count,
        total_motion_count=source_plan.total_motion_count,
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
        or (plan.segments[index].scene is not None and plan.segments[index].scene.scene_type == "title_card")
        or (plan.segments[index + 1].scene is not None and plan.segments[index + 1].scene.scene_type == "title_card")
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


SUBTITLE_MIN_READING_S = 2.5
PREVIEW_MAX_SECONDS = 30.0


def subtitle_min_reading_s(caption: str, config: "RenderConfig") -> float:
    """Minimum on-screen time for a captioned photo in subtitles mode."""
    stripped = caption.strip()
    if not stripped:
        return 0.0
    reading = round(len(stripped) / config.subtitle_chars_per_s + config.subtitle_tail_s, 1)
    return max(SUBTITLE_MIN_READING_S, reading)


def effective_scene_duration_s(scene_type: str, caption: str, duration_s: float, config: "RenderConfig") -> float:
    """Subtitles mode: a captioned photo stays long enough to be read.

    Empty frames, title cards, videos and voiceover mode keep the scene value.
    A longer value chosen by the user is always respected.
    """
    if config.narration_mode != "subtitles" or scene_type != "photo":
        return duration_s
    minimum = subtitle_min_reading_s(caption or "", config)
    return max(duration_s, minimum) if minimum else duration_s


def select_preview_scenes(
    scenes: list[dict[str, Any]],
    start_scene: int,
    config: "RenderConfig",
    *,
    max_seconds: float = PREVIEW_MAX_SECONDS,
) -> list[dict[str, Any]]:
    """Scenes from 1-based ``start_scene`` that fit into ``max_seconds``.

    The first scene is always included. Each following scene is added only if
    the total stays within ``max_seconds``; the selection then stops.
    """
    if isinstance(start_scene, bool) or not isinstance(start_scene, int) or not 1 <= start_scene <= len(scenes):
        raise RenderError(f"Numer sceny musi mieścić się w zakresie 1–{len(scenes)}.")
    selected: list[dict[str, Any]] = []
    total = 0.0
    for scene in scenes[start_scene - 1:]:
        duration = effective_scene_duration_s(
            scene.get("scene_type", "photo"), str(scene.get("caption") or ""),
            float(scene["duration_s"]), config,
        )
        if selected and total + duration > max_seconds:
            break
        selected.append(scene)
        total += duration
    return selected


def _inspect_scenes(
    scenes: list[dict[str, Any]],
    photos: list[dict[str, Any]],
    source_root: Path,
    *,
    limit: int | None,
    config: "RenderConfig | None" = None,
) -> list[RenderScene]:
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise RenderError("--limit musi być dodatnią liczbą całkowitą.")
    selected = scenes[:limit] if limit is not None else scenes
    by_id = {photo["photo_id"]: photo for photo in photos}
    checked: list[RenderScene] = []
    for scene in selected:
        scene_type = scene.get("scene_type", "photo")
        if scene_type == "title_card":
            checked.append(RenderScene(
                scene_order=scene["scene_order"], photo_id=None, caption=scene["caption"],
                duration_s=scene["duration_s"], image_path=None, relative_path="Plansza",
                image_width=0, image_height=0, scene_type="title_card",
            ))
            continue
        photo = by_id[scene["photo_id"]]
        relative_path = photo.get("relative_path")
        image_path = _resolve_original_path(source_root, relative_path)
        if scene_type == "video":
            dimensions = photo.get("dimensions") if isinstance(photo.get("dimensions"), dict) else {}
            width = int(photo.get("width") or dimensions.get("width") or 0)
            height = int(photo.get("height") or dimensions.get("height") or 0)
            if width < 1 or height < 1:
                raise RenderError(f"Nieprawidłowe wymiary klipu wideo {relative_path!r}.")
            checked.append(RenderScene(
                scene_order=scene["scene_order"], photo_id=scene["photo_id"], caption="",
                duration_s=scene["duration_s"], image_path=image_path, relative_path=str(relative_path),
                image_width=width, image_height=height, scene_type="video",
                clip_start_s=scene["clip_start_s"], clip_end_s=scene["clip_end_s"],
                video_audio=scene["video_audio"], has_audio=scene["has_audio"],
                comments=_comment_pairs(scene.get("comments") or []),
            ))
        else:
            width, height = inspect_image(image_path)
            if width < 1 or height < 1:
                raise RenderError(f"Nieprawidłowe wymiary zdjęcia {relative_path!r}.")
            photo_duration = float(scene["duration_s"])
            if config is not None:
                photo_duration = effective_scene_duration_s("photo", scene["caption"], photo_duration, config)
            checked.append(RenderScene(
                scene_order=scene["scene_order"], photo_id=scene["photo_id"], caption=scene["caption"],
                duration_s=photo_duration, image_path=image_path, relative_path=str(relative_path),
                image_width=width, image_height=height, scene_type="photo",
                preserve_full_frame=scene.get("preserve_full_frame") is True and crop_eligibility_and_bands(width, height)["crop_eligible"],
            ))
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
    video_encoder: str = "libx264",
    narration_mode: str = "subtitles",
    voice_label: str = "Bodi (głęboki, dokumentalny)",
    voice_speed_label: str = "Normalna",
    voice_clip_count: int = 0,
    voice_cached_count: int = 0,
    voice_generated_count: int = 0,
    scene_extensions: Iterable[Any] = (),
) -> None:
    profile = plan.profile
    print("PLAN RENDERU (dry-run)" if dry_run else "PLAN RENDERU", file=stream)
    if narration_mode == "voiceover":
        print(f"Lektor: {voice_label.split(' (', 1)[0]} · tempo: {voice_speed_label.casefold()}", file=stream)
        print(f"Sceny z lektorem: {voice_clip_count} · z cache: {voice_cached_count} · wygenerowane: {voice_generated_count}.", file=stream)
        extensions = list(scene_extensions)
        if extensions:
            total_growth_s = sum(max(0.0, item.new_s - item.previous_s) for item in extensions)
            print(
                f"Sceny wydłużone: {len(extensions)} · łączny przyrost czasu {total_growth_s:.2f} s.",
                file=stream,
            )
    else:
        print("Lektor: Napisy na zdjęciach", file=stream)
    print(f"Projekt: {project_id} | profil: {profile.name} | {profile.width}×{profile.height} @ {profile.fps} fps", file=stream)
    print(f"Tytuł: {title}", file=stream)
    print(f"Kodowanie wideo: {video_encoder}", file=stream)
    title_cards = sum(scene.scene_type == "title_card" for scene in scenes)
    photos_only = [scene for scene in scenes if scene.scene_type == "photo"]
    videos = [scene for scene in scenes if scene.scene_type == "video"]
    active_video_audio = sum(scene.video_audio == "on" and scene.has_audio for scene in videos)
    print(f"Sceny: {plan.scene_count} | plansze: {title_cards} | wideo: {len(videos)} (dźwięk włączony: {active_video_audio}) | zdjęcia pionowe: {sum(scene.orientation == 'portrait' for scene in photos_only)} | poziome: {sum(scene.orientation == 'landscape' for scene in photos_only)}", file=stream)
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
            if segment.scene.scene_type == "title_card" and segment.scene.caption.strip():
                label += f" · {segment.scene.caption.replace(chr(10), ' / ')}"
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


def _build_music_filter_graph(
    music: MusicPlan,
    audio_indexes: tuple[int, ...] | list[int],
    config: RenderConfig,
    duration_s: float,
) -> list[str]:
    graph: list[str] = []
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
        if music.loops_for(duration_s):
            if len(audio_indexes) == 1:
                # The single-file input is looped by -stream_loop, so no aloop filter is needed.
                looped_label = music_label
            else:
                sample_count = max(1, int(round(music.duration_s * 48000)))
                graph.append(f"[{music_label}]aloop=loop=-1:size={sample_count}[musicloop]")
                looped_label = "musicloop"
        else:
            looped_label = music_label
        total_s = duration_s
        fade_in = min(config.music_fade_in_s, total_s)
        fade_out = min(config.music_fade_out_s, total_s)
        fade_out_start = max(0.0, total_s - fade_out)
        graph.append(
            f"[{looped_label}]atrim=duration={total_s:.9f},asetpts=PTS-STARTPTS,"
            f"volume={config.music_volume:.6f},afade=t=in:st=0:d={fade_in:.6f},"
            f"afade=t=out:st={fade_out_start:.9f}:d={fade_out:.6f}[aout]"
        )
    return graph


def _motion_ease(frame_expression: str, motion_frames: int) -> str:
    """Symmetric cubic ease-in/out, clamped at the last pre-xfade frame."""
    denominator = max(1, int(motion_frames) - 1)
    linear = f"min(1,max(0,{frame_expression}/{denominator}))"
    return f"({linear})*({linear})*(3-2*({linear}))"


def _zoompan_filter(
    *,
    motion_index: int,
    render_frames: int,
    motion_frames: int,
    width: int,
    height: int,
    fps: int,
    zoom: float,
    pan: float,
    supersample: int,
    crop_vertical_bias: float,
    zoom_scale: float = 1.0,
    pan_scale: float = 1.0,
) -> str:
    """Full-frame fill motion; easing reaches its target on the final pre-xfade frame."""
    progress = "1" if int(motion_frames) <= 1 else _motion_ease("on", motion_frames)
    phase = motion_index % 4
    z0 = max(0.0, float(zoom))
    pan = max(0.0, min(1.0, float(pan)))
    if phase in {0, 2}:
        zoom_amplitude = min(z0 * float(zoom_scale), max(z0, 0.30))
        zoom_progress = f"(1-{progress})" if phase == 0 else progress
        zoom_expr = f"1+{zoom_amplitude:.6f}*{zoom_progress}"
        x_expr = "(iw-iw/zoom)*0.5"
    else:
        raw_travel = pan * float(pan_scale)
        if raw_travel <= 1.0:
            travel_fraction = raw_travel
            pan_zoom = z0
        else:
            travel_fraction = 1.0
            pan_zoom = min(z0 * raw_travel, max(z0, 0.20))
        zoom_expr = f"1+{pan_zoom:.6f}"
        x_progress = progress if phase == 1 else f"(1-{progress})"
        x_expr = f"(iw-iw/zoom)*{travel_fraction:.6f}*{x_progress}"
    y_expr = f"(ih-ih/zoom)*{crop_vertical_bias:.6f}"
    scale = max(1, min(int(supersample), 7680 // width))
    source_width, source_height = width * scale, height * scale
    return (
        f"setpts=PTS-STARTPTS,format=yuv444p,scale={source_width}:{source_height}:flags=lanczos,"
        f"zoompan=z='{zoom_expr}':x='{x_expr}':y='{y_expr}':"
        f"d={render_frames}:s={width}x{height}:fps={fps},"
        f"settb=1/{fps},setsar=1,format=yuv444p"
    )


def _blur_motion_filter(
    *,
    motion_index: int,
    render_frames: int,
    motion_frames: int,
    width: int,
    height: int,
    fps: int,
    zoom: float,
    pan: float,
    input_index: int,
    label: str,
) -> str:
    """Animate a contained sharp layer over a gently drifting, blurred source background."""
    phase = motion_index % 4
    zoom = min(0.09, max(0.0, float(zoom)))
    pan = max(0.0, min(1.0, float(pan)))
    p_on = _motion_ease("on", motion_frames)
    p_n = _motion_ease("n", motion_frames)
    if phase == 0:  # zoom-out, from full fit to the safe inset
        size_factor = f"(1-{zoom:.6f}*{p_n})"
        bg_start, bg_delta = 0.47, 0.06
    elif phase == 1:  # pan L→R
        size_factor = f"(1-{zoom * 0.35:.6f})"
        bg_start, bg_delta = 0.41, 0.18
    elif phase == 2:  # zoom-in, from safe inset back to full fit
        size_factor = f"(1-{zoom:.6f}*(1-{p_n}))"
        bg_start, bg_delta = 0.53, -0.06
    else:  # pan R→L
        size_factor = f"(1-{zoom * 0.35:.6f})"
        bg_start, bg_delta = 0.59, -0.18
    parallax_strength = min(1.0, max(0.0, zoom / 0.09 if phase in {0, 2} else pan))
    bg_delta *= parallax_strength
    bg_w = math.ceil(width * 1.08)
    bg_h = math.ceil(height * 1.08)
    bg_x = f"(iw-ow)*({bg_start:.6f}{bg_delta:+.6f}*{p_on})"
    fit_scale = f"min({width}/iw,{height}/ih)"
    foreground_w = f"max(2,trunc(iw*{fit_scale}*{size_factor}))"
    foreground_h = f"max(2,trunc(ih*{fit_scale}*{size_factor}))"
    if phase == 1:
        overlay_x = f"(W-w)*{pan:.6f}*{p_n}"
    elif phase == 3:
        overlay_x = f"(W-w)*{pan:.6f}*(1-{p_n})"
    else:
        overlay_x = "(W-w)/2"
    return (
        f"[{input_index}:v]split=2[{label}bgsrc][{label}fgsrc];"
        f"[{label}bgsrc]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={bg_w}:{bg_h},boxblur={max(8, round(min(width, height) * 0.025))}:2,"
        "eq=brightness=-0.15:saturation=0.85,format=yuv444p,"
        f"zoompan=z='1':x='{bg_x}':y='(ih-oh)*0.5':d={render_frames}:s={width}x{height}:fps={fps},"
        f"setsar=1,format=yuv444p[{label}bg];"
        f"[{label}fgsrc]loop=loop=-1:size=1:start=0,setpts=N/({fps}*TB),format=yuv444p,"
        f"scale=w='{foreground_w}':h='{foreground_h}':eval=frame:flags=lanczos,setsar=1,"
        f"trim=end_frame={render_frames},setpts=PTS-STARTPTS[{label}fg];"
        f"[{label}bg][{label}fg]overlay=x='{overlay_x}':y='(H-h)/2':eval=frame:shortest=1:format=auto,"
        f"trim=end_frame={render_frames},settb=1/{fps},setsar=1,format=yuv444p"
    )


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
        frame_count = segment.input_frames
        render_frames = segment.source_input_frames or frame_count
        visual_duration_frames = segment.source_duration_frames or segment.duration_frames
        clip_seconds = render_frames / fps
        if segment.kind == "chunk":
            graph.append(
                f"[{primary}:v]setpts=PTS-STARTPTS,fps=fps={fps},settb=1/{fps},setsar=1,"
                f"format=yuv420p,trim=end_frame={render_frames},{color_metadata}[{clip}]"
            )
        elif segment.kind in {"intro", "end"}:
            filters = [f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps=fps={fps},trim=end_frame={render_frames}"]
            fade_duration = min(0.8, clip_seconds / 4)
            if segment.kind == "intro":
                filters.append(f"fade=t=in:st=0:d={fade_duration:.6f}")
                intro_end_s = visual_duration_frames / fps
                intro_fade_out = min(0.8, intro_end_s / 3)
                filters.append(
                    f"fade=t=out:st={max(0.0, intro_end_s - intro_fade_out):.6f}:"
                    f"d={intro_fade_out:.6f}:color=black"
                )
            # THE END's only entrance is the incoming xfade. Do not spend the
            # configured exposure on another fade-in or an internal fade-out;
            # its full visibility and the music fade are timed together at EOF.
            filters.extend([
                "setsar=1",
                "format=yuv420p",
                color_metadata,
                # Keep the exact planned duration when FPS conversion rounds the terminal frame.
                f"tpad=stop_mode=clone:stop_duration={1 / fps:.9f}",
                f"fps=fps={fps}",
                f"trim=end_frame={render_frames}",
                f"settb=1/{fps}",
            ])
            graph.append(",".join(filters) + f"[{clip}]")
        elif segment.kind == "scene":
            scene = segment.scene
            assert scene is not None
            if scene.scene_type == "title_card":
                scene_duration_s = visual_duration_frames / fps
                scene_filters = [f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps=fps={fps},trim=end_frame={render_frames}"]
                is_first_scene = scene.scene_order == 1
                is_last_scene = scene.scene_order == (plan.total_scene_count or plan.scene_count)
                fade_in = min(config.first_scene_fade_in_s, scene_duration_s) if is_first_scene else 0.0
                fade_out = min(config.last_scene_fade_out_s, max(0.0, scene_duration_s - fade_in)) if is_last_scene else 0.0
                if fade_in > 0:
                    scene_filters.append(f"fade=t=in:st=0:d={fade_in:.6f}:color=black")
                if fade_out > 0:
                    scene_filters.append(f"fade=t=out:st={max(0.0, scene_duration_s - fade_out):.6f}:d={fade_out:.6f}:color=black")
                scene_filters.extend(["setsar=1", "format=yuv420p", color_metadata, f"tpad=stop_mode=clone:stop_duration={1 / fps:.9f}", f"fps=fps={fps}", f"trim=end_frame={render_frames}", f"settb=1/{fps}"])
                graph.append(",".join(scene_filters) + f"[{clip}]")
            elif scene.scene_type == "video":
                clip_duration = scene.duration_s
                # With comment overlays the picture is labelled first, then overlaid below.
                base_label = f"vbase{index}" if asset.overlays else clip
                visual = f"[{primary}:v]setpts=PTS-STARTPTS,fps=fps={fps},settb=1/{fps},"
                if scene.image_height > scene.image_width and config.portrait_background == "blur":
                    blur_w = max(160, (width // 6) // 2 * 2)
                    blur_h = max(90, (height // 6) // 2 * 2)
                    visual += (
                        f"split=2[vidbgsrc{index}][vidfgsrc{index}];"
                        f"[vidbgsrc{index}]scale={blur_w}:{blur_h}:force_original_aspect_ratio=increase:flags=bilinear,"
                        f"crop={blur_w}:{blur_h},boxblur=4:2,scale={width}:{height}:flags=bilinear,"
                        f"setsar=1[vidbg{index}];"
                        f"[vidfgsrc{index}]scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bicubic,"
                        f"setsar=1[vidfg{index}];"
                        f"[vidbg{index}][vidfg{index}]overlay=(W-w)/2:(H-h)/2:shortest=1,"
                    )
                elif scene.image_height > scene.image_width:
                    visual += (
                        f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=bicubic,"
                        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,"
                    )
                else:
                    visual += f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=bicubic,crop={width}:{height},"
                visual += (
                    f"trim=duration={clip_duration:.9f},tpad=stop_mode=clone:stop_duration={max(0, render_frames - _round_frames(clip_duration, fps)) / fps:.9f},"
                    f"fps=fps={fps},trim=end_frame={render_frames},settb=1/{fps},setsar=1,format=yuv420p,{color_metadata}[{base_label}]"
                )
                graph.append(visual)
                previous_label = base_label
                for overlay_number, (_overlay_path, overlay_start_s, overlay_end_s) in enumerate(asset.overlays):
                    overlay_input = indexes[1 + overlay_number]
                    fade_s = min(COMMENT_FADE_S, (overlay_end_s - overlay_start_s) / 2)
                    overlay_label = f"cmt{index}_{overlay_number}"
                    is_last = overlay_number == len(asset.overlays) - 1
                    out_label = clip if is_last else f"vcmt{index}_{overlay_number}"
                    graph.append(
                        f"[{overlay_input}:v]format=rgba,fade=t=in:st={overlay_start_s:.6f}:d={fade_s:.6f}:alpha=1,"
                        f"fade=t=out:st={overlay_end_s - fade_s:.6f}:d={fade_s:.6f}:alpha=1[{overlay_label}]"
                    )
                    graph.append(
                        # No `shortest=1`: it drops the last frame of the clip. The main input ends the segment.
                        f"[{previous_label}][{overlay_label}]overlay=x=0:y=0:format=auto[{out_label}]"
                    )
                    previous_label = out_label
            else:
                if segment.motion_index is None:
                    raise RenderError("Scena zdjęciowa nie ma globalnego indeksu ruchu Ken Burns.")
                motion = segment.motion_index
                scene_duration_s = visual_duration_frames / fps
                is_first_scene = scene.scene_order == 1
                is_last_scene = scene.scene_order == (plan.total_scene_count or plan.scene_count)
                fade_out_end_s = scene_duration_s
                if is_first_scene and is_last_scene:
                    first_fade = min(config.first_scene_fade_in_s, scene_duration_s)
                    last_fade = min(config.last_scene_fade_out_s, max(0.0, fade_out_end_s - first_fade))
                else:
                    first_fade = min(config.first_scene_fade_in_s, scene_duration_s) if is_first_scene else 0.0
                    last_fade = min(config.last_scene_fade_out_s, fade_out_end_s) if is_last_scene else 0.0
                motion_frames = visual_duration_frames
                has_outgoing_xfade = any(item.after_label == segment.label for item in plan.transitions)
                if config.landscape_fit == "fill" and is_last_scene and not has_outgoing_xfade and last_fade > 0:
                    fade_start_s = max(0.0, fade_out_end_s - last_fade)
                    motion_frames = max(1, min(visual_duration_frames, int(round(fade_start_s * fps))))
                if segment.scene.preserve_full_frame and config.landscape_fit == "fill":
                    # The prepared asset already is the composed 16:9 frame; keep it static.
                    motion_filter = f"fps=fps={fps},trim=end_frame={render_frames},settb=1/{fps},setsar=1"
                    source_prefix = f"[{primary}:v]"
                elif config.landscape_fit == "blur":
                    motion_filter = _blur_motion_filter(
                        motion_index=motion,
                        render_frames=render_frames,
                        motion_frames=visual_duration_frames,
                        width=width,
                        height=height,
                        fps=fps,
                        zoom=config.ken_burns_zoom,
                        pan=config.ken_burns_pan,
                        input_index=primary,
                        label=f"motion{index}_",
                    )
                    source_prefix = ""
                else:
                    motion_filter = _zoompan_filter(
                        motion_index=motion,
                        render_frames=render_frames,
                        motion_frames=motion_frames,
                        width=width,
                        height=height,
                        fps=fps,
                        zoom=config.ken_burns_zoom,
                        pan=config.ken_burns_pan,
                        supersample=config.ken_burns_supersample,
                        crop_vertical_bias=config.crop_vertical_bias,
                        zoom_scale=config.ken_burns_zoom_scale,
                        pan_scale=config.ken_burns_pan_scale,
                    )
                    source_prefix = f"[{primary}:v]"
                scene_filters = [motion_filter]
                if first_fade > 0:
                    scene_filters.append(f"fade=t=in:st=0:d={first_fade:.6f}:color=black")
                if last_fade > 0:
                    fade_out_start = max(0.0, fade_out_end_s - last_fade)
                    scene_filters.append(
                        f"fade=t=out:st={fade_out_start:.6f}:d={last_fade:.6f}:color=black"
                    )
                graph.append(
                    f"{source_prefix}{','.join(scene_filters)},trim=end_frame={render_frames},"
                    f"setsar=1,format=yuv420p,{color_metadata}[base{index}]"
                )
                if len(indexes) > 1:
                    caption_index = indexes[1]
                    transition_s = plan.transition_frames / fps
                    scene_duration_s = visual_duration_frames / fps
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
                        f"trim=end_frame={render_frames},setsar=1,format=yuv420p,{color_metadata},"
                        f"fps=fps={fps},settb=1/{fps},tpad=stop_mode=clone:stop_duration={1 / fps:.9f},"
                        f"fps=fps={fps},trim=end_frame={render_frames},settb=1/{fps}[{clip}]"
                    )
                else:
                    # A silent visual-breath scene has no caption PNG or overlay input.
                    graph.append(
                        f"[base{index}]fps=fps={fps},settb=1/{fps},setsar=1,format=yuv420p,"
                        f"trim=end_frame={render_frames}[{clip}]"
                    )
        elif segment.kind in {"opening_black", "pre_credits_black"}:
            graph.append(
                f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps={fps},trim=end_frame={render_frames},"
                f"setsar=1,format=yuv420p,{color_metadata},"
                f"tpad=stop_mode=clone:stop_duration={1 / fps:.9f},fps=fps={fps},"
                f"trim=end_frame={render_frames},settb=1/{fps}[{clip}]"
            )
        elif segment.kind == "credits":
            credits_index = indexes[1]
            graph.append(f"[{primary}:v]scale={width}:{height}:flags=lanczos,setpts=PTS-STARTPTS,fps={fps},trim=end_frame={render_frames}[creditbg{index}]")
            # Begin exactly below the frame, and finish with the full transparent
            # credits canvas above it at the scheduled end of this segment.
            scroll_duration_s = visual_duration_frames / fps
            y = f"{height}-({height}+overlay_h)*t/{scroll_duration_s:.9f}"
            graph.append(
                f"[{credits_index}:v]format=rgba[credittext{index}];"
                f"[creditbg{index}][credittext{index}]overlay=x=(W-w)/2:y='{y}':eval=frame:shortest=1,"
                f"trim=end_frame={render_frames},setsar=1,format=yuv420p,{color_metadata},"
                f"fps=fps={fps},settb=1/{fps},tpad=stop_mode=clone:stop_duration={1 / fps:.9f},"
                f"fps=fps={fps},trim=end_frame={render_frames},settb=1/{fps}[{clip}]"
            )
        else:
            raise RenderError(f"Nieznany typ segmentu renderowania: {segment.kind}.")

        if segment.trim_start_frames or render_frames != frame_count:
            trimmed_clip = f"trim{index}"
            graph.append(
                f"[{clip}]trim=start_frame={segment.trim_start_frames}:"
                f"end_frame={segment.trim_start_frames + frame_count},setpts=PTS-STARTPTS[{trimmed_clip}]"
            )
            clip_labels[-1] = trimmed_clip
        if segment.source_input_frames is not None:
            normalized_clip = f"norm{index}"
            graph.append(
                f"[{clip_labels[-1]}]setpts=PTS-STARTPTS,fps=fps={fps},"
                f"settb=1/{fps}[{normalized_clip}]"
            )
            clip_labels[-1] = normalized_clip

    if transition_indices is not None and len(transition_indices) != len(plan.transitions):
        raise RenderError("Liczba indeksów przejść nie pasuje do osi czasu.")
    current = clip_labels[0]
    for transition_index, (next_clip, transition) in enumerate(zip(clip_labels[1:], plan.transitions), start=1):
        output_label = f"xf{transition_index}"
        offset_s = transition.offset_frame / fps
        current_segment = plan.segments[transition_index - 1]
        next_segment = plan.segments[transition_index]
        safe_transition_frames = min(
            transition.duration_frames,
            max(1, current_segment.duration_frames - 1),
            max(1, next_segment.duration_frames - 1),
        )
        duration_s = safe_transition_frames / fps
        transition_cycle_index = (
            transition_indices[transition_index - 1]
            if transition_indices is not None
            else transition_index - 1
        )
        same_video_source = (
            current_segment.scene is not None and next_segment.scene is not None
            and current_segment.scene.scene_type == next_segment.scene.scene_type == "video"
            and current_segment.scene.photo_id == next_segment.scene.photo_id
        )
        transition_name = (
            "fadeblack" if same_video_source else
            "fade"
            if next_segment.kind in {"opening_black", "pre_credits_black"}
            or current_segment.kind == "opening_black"
            or (current_segment.scene is not None and current_segment.scene.scene_type == "title_card")
            or (next_segment.scene is not None and next_segment.scene.scene_type == "title_card")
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
        graph.extend(_build_music_filter_graph(music, audio_indexes, config, plan.duration_s))
    return ";\n".join(graph)


def _qsv_preset(profile_preset: str) -> str:
    if profile_preset in {"ultrafast", "superfast", "veryfast"}:
        return "veryfast"
    if profile_preset in {"faster", "fast"}:
        return "faster"
    return "medium"


def _append_h264_options(
    command: list[str],
    profile: RenderProfile,
    config: RenderConfig,
    *,
    intermediate: bool,
) -> None:
    fps = profile.fps
    gop = max(1, round(fps / 2))
    encoder = config.video_encoder if config.video_encoder != "auto" else "libx264"
    if encoder == "h264_qsv":
        command.extend([
            "-c:v", "h264_qsv",
            "-profile:v", "high",
            "-global_quality", str(min(51, profile.crf + 4)),
            "-preset", _qsv_preset(profile.preset),
            "-pix_fmt", "nv12",
            "-g", str(gop),
            "-keyint_min", str(gop),
        ])
    else:
        command.extend([
            "-c:v", "libx264",
            "-profile:v", "high",
            "-preset", profile.preset,
            "-crf", str(profile.crf),
            "-pix_fmt", "yuv420p",
            "-g", str(gop),
            "-keyint_min", str(gop),
            "-sc_threshold", "0",
        ])
    command.extend(["-flags:v", "+cgop"])
    if intermediate:
        # No reordered frames makes package boundaries particularly robust for
        # concat demuxing, while closed GOPs keep references within each file.
        command.extend(["-bf", "0"])
    command.extend([
        "-r", str(fps),
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-colorspace", "bt709",
        "-video_track_timescale", str(fps * 1000),
        "-fflags", "+bitexact",
        "-map_metadata", "-1",
    ])
    if not intermediate:
        command.extend([
            "-metadata", "creation_time=1970-01-01T00:00:00Z",
            "-movflags", "+faststart",
        ])
    if config.threads:
        command.extend(["-threads:v", str(config.threads)])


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
    for segment, asset in zip(plan.segments, assets):
        indexes = [input_index]
        if asset.is_video and segment.scene is not None and segment.scene.scene_type == "video":
            scene = segment.scene
            clip_duration = max(0.0, scene.clip_end_s - scene.clip_start_s)
            input_duration = clip_duration + 2 / plan.profile.fps
            if scene.clip_start_s > 0:
                command.extend(["-ss", f"{scene.clip_start_s:.9f}"])
            command.extend(["-t", f"{input_duration:.9f}", "-i", str(asset.primary)])
        elif asset.is_video or (
            segment.kind == "scene" and segment.scene is not None
            and segment.scene.scene_type == "photo"
            and not (config.landscape_fit == "fill" and segment.scene.preserve_full_frame)
        ):
            # Ken Burns filters animate one still frame; the opt-in composed
            # full-frame asset is static and must be looped for its whole segment.
            command.extend(["-i", str(asset.primary)])
        else:
            command.extend(["-loop", "1", "-framerate", str(plan.profile.fps), "-i", str(asset.primary)])
        input_index += 1
        if asset.secondary is not None:
            indexes.append(input_index)
            command.extend(["-loop", "1", "-framerate", str(plan.profile.fps), "-i", str(asset.secondary)])
            input_index += 1
        for overlay_path, _overlay_start, _overlay_end in asset.overlays:
            indexes.append(input_index)
            command.extend(["-loop", "1", "-framerate", str(plan.profile.fps), "-i", str(overlay_path)])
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
    command.extend(["-frames:v", str(plan.total_frames)])
    _append_h264_options(command, profile, config, intermediate=intermediate)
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



def _concat_file_entry(path: Path) -> str:
    normalized = path.resolve().as_posix().replace("'", "'\\''")
    return f"file '{normalized}'\n"


def build_ffmpeg_concat_command(
    ffmpeg: str,
    concat_list_path: Path,
    output_path: Path,
    audio_filter_script: Path,
    plan: RenderPlan,
    *,
    music: MusicPlan | None,
    config: RenderConfig,
) -> list[str]:
    """Mux compatible H.264 packages by stream copy, optionally encoding music."""
    command = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_list_path)]
    audio_indexes: list[int] = []
    if music is not None:
        input_index = 1
        for track in music.tracks:
            if len(music.tracks) == 1 and music.loops_for(plan.duration_s):
                command.extend(["-stream_loop", "-1"])
            command.extend(["-i", str(track.path)])
            audio_indexes.append(input_index)
            input_index += 1
        audio_graph = _build_music_filter_graph(music, audio_indexes, config, plan.duration_s)
        audio_filter_script.parent.mkdir(parents=True, exist_ok=True)
        audio_filter_script.write_text(";\n".join(audio_graph), encoding="utf-8", newline="\n")
        command.extend(["-/filter_complex", str(audio_filter_script), "-map", "0:v:0", "-map", "[aout]"])
    else:
        command.extend(["-map", "0:v:0", "-an"])
    command.extend([
        "-c:v", "copy",
        "-frames:v", str(plan.total_frames),
        "-video_track_timescale", str(plan.profile.fps * 1000),
        "-fflags", "+bitexact",
        "-map_metadata", "-1",
    ])
    if music is not None:
        command.extend([
            "-c:a", "aac",
            "-profile:a", "aac_low",
            "-b:a", plan.profile.audio_bitrate,
            "-ac", "2",
            "-ar", "48000",
        ])
    command.extend([
        "-metadata", "creation_time=1970-01-01T00:00:00Z",
        "-movflags", "+faststart",
        "-y", str(output_path),
    ])
    return command


def render_title_card_png(text: str, path: Path, *, width: int, height: int, font_path: Path) -> None:
    """Create a pure-black chapter card with centered, safely wrapped text."""
    image = Image.new("RGB", (width, height), (0, 0, 0))
    if text.strip():
        font_size = max(24, round(58 * width / 1920))
        font = _font(font_path, font_size, bold=True)
        lines = _wrap_for_font(text, font, round(width * 0.78), max_lines=8)
        boxes = [_measure_text(font, line) for line in lines]
        spacing = max(8, round(font_size * 0.35))
        line_heights = [max(font_size, bottom - top) for _left, top, _right, bottom in boxes]
        total_height = sum(line_heights) + spacing * max(0, len(lines) - 1)
        y = max(round(height * 0.08), (height - total_height) // 2)
        draw = ImageDraw.Draw(image)
        for line, box, line_height in zip(lines, boxes, line_heights):
            left, top, right, bottom = box
            x = (width - (right - left)) // 2 - left
            draw.text((x, y - top), line, font=font, fill=(245, 242, 235))
            y += line_height + spacing
    image.save(path, format="PNG", optimize=False)
    image.close()


def _comment_pairs(comments: list[dict[str, Any]]) -> tuple[tuple[float, str], ...]:
    from .video_comments import comment_pairs
    return comment_pairs(comments)


def _comment_overlays(
    scene: "RenderScene", index: int, config: "RenderConfig", width: int, height: int,
    font_path: Path, temporary_dir: Path,
) -> tuple[tuple[Path, float, float], ...]:
    """Render one caption PNG per visible video comment, with the photo caption renderer.

    The adaptive style needs a background frame, which a video comment does not have, so it
    falls back to the cinema style for these overlays.
    """
    from .video_comments import active_comments, caption_window
    clip_s = scene.clip_end_s - scene.clip_start_s
    active = active_comments(scene.comments, scene.clip_start_s, scene.clip_end_s)
    style = "cinema" if config.caption_style == "adaptive" else config.caption_style
    overlays: list[tuple[Path, float, float]] = []
    for position, (number, rel_s, text) in enumerate(active):
        next_rel_s = active[position + 1][1] if position + 1 < len(active) else None
        window = caption_window(
            rel_s, next_rel_s, clip_s, text,
            chars_per_s=config.subtitle_chars_per_s, tail_s=config.subtitle_tail_s,
        )
        if window is None:
            continue
        path = temporary_dir / f"segment-{index:03d}-comment-{number:02d}.png"
        render_caption_png(text, path, width=width, height=height, font_path=font_path, style=style)
        overlays.append((path, window[0], window[1]))
    return tuple(overlays)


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
            if segment.scene.scene_type == "title_card":
                path = temporary_dir / f"segment-{index:03d}-title-card.png"
                render_title_card_png(segment.scene.caption, path, width=width, height=height, font_path=font_path)
                assets.append(SegmentAsset(path))
                continue
            assert segment.scene.image_path is not None
            # Prepared photos are per-render temporary assets, never shared cache entries.
            if segment.scene.scene_type == "video":
                # Comments burn in only in subtitles mode; in voiceover mode they are narration.
                overlays = () if config.narration_mode == "voiceover" else _comment_overlays(
                    segment.scene, index, config, width, height, font_path, temporary_dir,
                )
                assets.append(SegmentAsset(segment.scene.image_path, is_video=True, overlays=overlays))
                continue
            cache_key = prepared_frame_cache_key(
                segment.scene.image_path, width, height,
                landscape_fit=config.landscape_fit,
                portrait_background=config.portrait_background,
                crop_vertical_bias=config.crop_vertical_bias,
                ken_burns_zoom=config.ken_burns_zoom,
                ken_burns_pan=config.ken_burns_pan,
                ken_burns_supersample=config.ken_burns_supersample,
                preserve_full_frame=segment.scene.preserve_full_frame and config.landscape_fit == "fill",
            )
            frame = prepare_scene_frame(
                segment.scene.image_path, width, height, config.portrait_background,
                crop_vertical_bias=config.crop_vertical_bias,
                landscape_fit=config.landscape_fit,
                preserve_full_frame=segment.scene.preserve_full_frame,
            )
            if config.landscape_fit == "blur":
                source_image = _open_oriented_image(segment.scene.image_path)
                try:
                    motion_source = ImageOps.contain(source_image, (width, height), method=Image.Resampling.LANCZOS)
                    frame_path = temporary_dir / f"segment-{index:03d}-photo-{cache_key[:12]}.png"
                    motion_source.save(frame_path, format="PNG", optimize=False)
                    motion_source.close()
                finally:
                    source_image.close()
            else:
                frame_path = temporary_dir / f"segment-{index:03d}-photo-{cache_key[:12]}.jpg"
                frame.save(frame_path, format="JPEG", quality=95, subsampling=0, optimize=False)
            caption_path = None
            if segment.scene.caption.strip() and config.narration_mode != "voiceover":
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
_RENDER_BATCH_SIZE = 6


def _batch_parallelism(batch_count: int, config: RenderConfig, *, cpu_count: int | None = None) -> tuple[int, int]:
    if batch_count < 1:
        raise RenderError("Liczba paczek renderowania musi być dodatnia.")
    available = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 2))
    automatic_workers = min(batch_count, max(1, min(3, available // 4)))
    workers = min(batch_count, config.parallel_batches or automatic_workers)
    threads = config.threads or max(1, available // workers)
    return workers, threads


def _parse_ffmpeg_progress(lines: Iterable[str]) -> Iterator[dict[str, str]]:
    """Yield one key/value progress record at each FFmpeg progress marker."""
    values: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value
        if key == "progress":
            yield values
            values = {}


def _ffmpeg_command_with_progress(command: list[str]) -> list[str]:
    result = list(command)
    output_option_index = len(result) - 2 if len(result) >= 2 and result[-2] == "-y" else len(result) - 1
    result[output_option_index:output_option_index] = ["-progress", "pipe:1", "-nostats"]
    return result


class _FfmpegProcessGroup:
    """Track sibling FFmpeg encoders so a failed batch can stop all workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: set[Any] = set()
        self._cancelled = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def register(self, process: Any) -> None:
        with self._lock:
            cancelled = self._cancelled.is_set()
            if not cancelled:
                self._processes.add(process)
        if cancelled:
            self._terminate(process)

    def unregister(self, process: Any) -> None:
        with self._lock:
            self._processes.discard(process)

    @staticmethod
    def _terminate(process: Any) -> None:
        try:
            if process.poll() is None:
                process.terminate()
        except (OSError, ProcessLookupError):
            pass

    def terminate_all(self) -> None:
        self._cancelled.set()
        with self._lock:
            processes = tuple(self._processes)
        for process in processes:
            self._terminate(process)
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except (OSError, ProcessLookupError):
                    pass
                try:
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            except (OSError, ProcessLookupError):
                pass


def _write_render_timeline(
    *,
    output_file: Path,
    profile: str,
    config: RenderConfig,
    tts_config: Any,
    plan: Any,
    scenes: list[RenderScene],
    storyboard_scenes: list[dict[str, Any]],
    voice_windows: list[Any],
    speech_clips: dict[int, Any],
    music_path: Any,
    title: str,
    subtitle: str | None,
    year: str | None,
    limit: int | None,
    output_stream: TextIO,
) -> None:
    """Record the timeline next to a full MP4 so the narration can be replaced without re-encoding.

    A partial (`--limit`) render removes any older timeline: it no longer describes the file.
    Failing to write the timeline never fails the render; the fast remux is then just unavailable.
    """
    from .voiceover_remux import (
        build_timeline_document, remove_timeline, subtitles_timeline_document,
        visual_fingerprint, write_timeline_atomic,
    )

    try:
        if limit is not None:
            remove_timeline(output_file)
        elif config.narration_mode == "voiceover":
            document = build_timeline_document(
                output_file=output_file, profile_name=profile, config=config, tts_config=tts_config,
                voice_id=config.voice_id, voice_speed=config.voice_speed, plan=plan, scenes=scenes,
                storyboard_scenes=storyboard_scenes, voice_windows=voice_windows,
                speech_clips=speech_clips, music_path=str(music_path) if music_path is not None else None,
                visual=visual_fingerprint(config, title=title, subtitle=subtitle, year=year),
            )
            write_timeline_atomic(output_file, document)
        else:
            write_timeline_atomic(output_file, subtitles_timeline_document(output_file=output_file, profile_name=profile))
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        remove_timeline(output_file)
        print(f"Ostrzeżenie: nie zapisano osi czasu lektora ({type(exc).__name__}); szybka podmiana będzie niedostępna.", file=output_stream, flush=True)


def _execute_ffmpeg(
    command: list[str],
    *,
    stage: str,
    progress_callback: Callable[[dict[str, str]], None] | None = None,
    process_group: _FfmpegProcessGroup | None = None,
) -> None:
    def run_once(current_command: list[str]) -> tuple[int, str]:
        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            try:
                process = subprocess.Popen(
                    _ffmpeg_command_with_progress(current_command),
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
            except OSError as exc:
                raise RenderError(f"Nie udało się uruchomić ffmpeg ({stage}).") from exc
            if process_group is not None:
                process_group.register(process)
            try:
                if process.stdout is not None:
                    for event in _parse_ffmpeg_progress(process.stdout):
                        if progress_callback is not None:
                            progress_callback(event)
            except BaseException:
                if process.stdout is not None:
                    close_stdout = getattr(process.stdout, "close", None)
                    if close_stdout is not None:
                        close_stdout()
                _FfmpegProcessGroup._terminate(process)
                process.wait()
                raise
            finally:
                if process.stdout is not None:
                    close_stdout = getattr(process.stdout, "close", None)
                    if close_stdout is not None:
                        close_stdout()
                if process_group is not None:
                    process_group.unregister(process)
            return_code = process.wait()
            stderr_file.flush()
            stderr_file.seek(0, os.SEEK_END)
            end = stderr_file.tell()
            stderr_file.seek(max(0, end - 65536))
            stderr_text = stderr_file.read().decode("utf-8", errors="replace")
            if end > 65536 and "\n" in stderr_text:
                stderr_text = stderr_text.split("\n", 1)[1]
        return return_code, stderr_text

    try:
        return_code, stderr = run_once(command)
        if (
            return_code != 0
            and "filter_complex" in stderr
            and "Unrecognized option" in stderr
            and "-/filter_complex" in command
        ):
            compatible_command = list(command)
            compatible_command[compatible_command.index("-/filter_complex")] = "-filter_complex_script"
            return_code, stderr = run_once(compatible_command)
    except OSError as exc:
        raise RenderError(f"Nie udało się uruchomić ffmpeg ({stage}).") from exc
    if return_code != 0:
        detail = [line.rstrip() for line in stderr.splitlines() if line.strip()]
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



@lru_cache(maxsize=8)
def _probe_qsv_encoder(ffmpeg: str) -> bool:
    """Cache a real short QSV encode probe for each FFmpeg executable."""
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "lavfi", "-i", "color=black:s=320x180:d=0.1",
        "-frames:v", "3", "-pix_fmt", "nv12", "-c:v", "h264_qsv",
        "-profile:v", "high", "-global_quality", "25", "-preset", "veryfast",
        "-bf", "0", "-flags:v", "+cgop", "-f", "null", "-",
    ]
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _resolve_video_encoder(requested: str, ffmpeg: str, stream: TextIO) -> str:
    if requested == "libx264":
        return "libx264"
    if _probe_qsv_encoder(ffmpeg):
        return "h264_qsv"
    if requested == "h264_qsv":
        raise RenderError(
            "Nie udało się uruchomić Intel Quick Sync (h264_qsv). "
            "Sprawdź sterowniki i kompilację FFmpeg albo ustaw render.video_encoder na `libx264` lub `auto`."
        )
    print("Intel QSV niedostępne; używam libx264.", file=stream, flush=True)
    return "libx264"


def _prepare_voiceover_clips(
    spoken_scenes: list[Any],
    *,
    tts_config: Any,
    cache_dir: Path,
    voice_id: str,
    voice_speed: str,
    backend: Any,
    ffmpeg: str | None,
    output_stream: TextIO,
    progress_callback: Callable[[int, int, str], None] | None,
) -> dict[int, Any]:
    """Prepare one voiceover clip per spoken scene, sequentially or on a thread pool.

    Clips are keyed by `scene_order`, so the result never depends on completion order.
    Parallel workers share one rate limiter, so the API quota is paced across threads
    and an HTTP 429 cools down the whole pool. The first failure cancels queued scenes.
    """
    from .tts import TTSError, prepare_tts_clip, shared_rate_limiter

    total = len(spoken_scenes)
    workers = min(int(tts_config.max_workers), total)
    clips: dict[int, Any] = {}
    # RLock: the completion counter is updated under the same lock that guards printing.
    print_lock = threading.RLock()
    progress = {"completed": 0}

    def emit(message: str) -> None:
        with print_lock:
            print(message, file=output_stream, flush=True)
            if progress_callback:
                progress_callback(progress["completed"], total, message)

    if workers <= 1:
        for index, scene in enumerate(spoken_scenes, start=1):
            progress["completed"] = index - 1
            emit(f"Przygotowywanie lektora ({index}/{total})...")
            clips[scene.scene_order] = prepare_tts_clip(
                scene.caption, cache_dir=cache_dir, voice_id=voice_id, speed=voice_speed,
                config=tts_config, backend=backend, ffmpeg_path=ffmpeg, progress_callback=emit,
            )
            progress["completed"] = index
        return clips

    limiter = shared_rate_limiter()
    cancelled = threading.Event()

    def prepare(scene: Any) -> Any:
        if cancelled.is_set():
            raise TTSError("Przygotowanie lektora anulowane po błędzie innego klipu.")
        return prepare_tts_clip(
            scene.caption, cache_dir=cache_dir, voice_id=voice_id, speed=voice_speed,
            config=tts_config, backend=backend, ffmpeg_path=ffmpeg, progress_callback=emit,
            rate_limiter=limiter,
        )

    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lektor-tts")
    try:
        futures = {executor.submit(prepare, scene): scene for scene in spoken_scenes}
        for future in as_completed(futures):
            error = future.exception()
            if error is not None:
                cancelled.set()
                raise error
            clips[futures[future].scene_order] = future.result()
            with print_lock:
                progress["completed"] += 1
                emit(f"Przygotowywanie lektora ({progress['completed']}/{total})...")
    finally:
        cancelled.set()
        # Queued scenes are dropped; scenes already running finish their current request.
        executor.shutdown(wait=True, cancel_futures=True)
    return clips


def _comment_speech_jobs(scenes: list[Any]) -> list[Any]:
    """One TTS job per active video comment, keyed by (scene_order, comment number)."""
    from types import SimpleNamespace
    from .video_comments import active_comments
    jobs: list[Any] = []
    for scene in scenes:
        if scene.scene_type != "video":
            continue
        for number, _rel_s, text in active_comments(scene.comments, scene.clip_start_s, scene.clip_end_s):
            jobs.append(SimpleNamespace(scene_order=(scene.scene_order, number), caption=text))
    return jobs


def _comment_speech_slots(plan: Any) -> list[Any]:
    """Where every active comment may be spoken on the render timeline (also used by remux)."""
    from .video_comments import speech_slots
    slots: list[Any] = []
    for segment in plan.segments:
        scene = segment.scene
        if segment.kind != "scene" or scene is None or scene.scene_type != "video":
            continue
        slots.extend(speech_slots(
            scene.scene_order, segment.start_frame / plan.profile.fps,
            scene.clip_start_s, scene.clip_end_s, scene.comments,
        ))
    return slots


def run_render(
    project_id: str,
    *,
    project_dir: str | os.PathLike[str] | None = None,
    config_path: str | os.PathLike[str] | None = None,
    profile: str = "draft",
    music_path: str | os.PathLike[str] | None = None,
    credits_path: str | os.PathLike[str] | None = None,
    include_intro: bool | None = None,
    include_credits: bool | None = None,
    include_outro: bool | None = None,
    output_path: str | os.PathLike[str] | None = None,
    preview_start_scene: int | None = None,
    preview_max_seconds: float = PREVIEW_MAX_SECONDS,
    limit: int | None = None,
    dry_run: bool = False,
    force: bool = False,
    stream: TextIO | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    tts_config_path: str | os.PathLike[str] | None = None,
    tts_backend: Any | None = None,
) -> dict[str, Any]:
    """Render a project; progress_callback receives (completed_frames, total_frames, message)."""
    output_stream = stream or sys.stdout
    slug = _safe_project_id(project_id)
    ffmpeg, ffprobe = _require_binaries()
    config, profiles, config_dir = load_render_config(config_path, tts_config_path=tts_config_path)
    if include_intro is not None and not isinstance(include_intro, bool):
        raise RenderError("include_intro musi mieć wartość logiczną.")
    if include_intro is not None:
        config = replace(config, include_intro=include_intro)
    if include_credits is not None and not isinstance(include_credits, bool):
        raise RenderError("include_credits musi mieć wartość logiczną.")
    if include_credits is not None:
        config = replace(config, include_credits=include_credits)
    if include_outro is not None and not isinstance(include_outro, bool):
        raise RenderError("include_outro musi mieć wartość logiczną.")
    if include_outro is not None:
        config = replace(config, include_outro=include_outro)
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
    if preview_start_scene is not None:
        # Quick test: a short excerpt from one scene onwards, without intro, credits or THE END.
        config = replace(config, include_intro=False, include_credits=False, include_outro=False)
        credits_path = None
        storyboard_scenes = select_preview_scenes(
            storyboard_scenes, preview_start_scene, config, max_seconds=preview_max_seconds,
        )
    pace_transition = _pace_transition_seconds(folder / "storyboard.json", config_path)
    if pace_transition is not None:
        config = replace(config, transition_s=pace_transition)
    scenes = _inspect_scenes(storyboard_scenes, photos, source_root, limit=limit, config=config)
    credits = load_credits(credits_path, config)
    subtitle, year = _title_metadata(config, credits)
    font_path = _resolve_font_path(config.font_path, config_dir)
    credits_layout = layout_credits(title, credits, width=render_profile.width, font_path=font_path)
    credits_duration = _credit_duration(
        credits_layout, config, width=render_profile.width, height=render_profile.height
    )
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
    music = _load_audio_tracks(music_path, ffprobe, config.music_crossfade_s) if music_path is not None else None
    speech_clips: dict[int, Any] = {}
    speech_durations: dict[int, float] = {}
    comment_clips: dict[tuple[int, int], Any] = {}
    voice_windows: list[Any] = []
    scene_extensions: list[Any] = []
    voice_cached_count = 0
    voice_generated_count = 0
    tts_config = None
    if config.narration_mode == "voiceover":
        from .tts import is_spoken_scene
        spoken_scenes = [scene for scene in scenes if is_spoken_scene(scene)]
        comment_jobs = _comment_speech_jobs(scenes)
        if spoken_scenes or comment_jobs:
            from .tts import load_tts_config, preflight_tts_clip, project_cache_dir
            tts_config = load_tts_config(tts_config_path or config_path)
            cache_dir = project_cache_dir(folder)
            if not dry_run:
                # Preflight every requested clip before any video assets or FFmpeg render jobs start.
                preflights = [
                    preflight_tts_clip(
                        scene.caption, cache_dir=cache_dir, voice_id=config.voice_id,
                        speed=config.voice_speed, config=tts_config, backend=tts_backend,
                        ffmpeg_path=ffmpeg,
                    )
                    for scene in spoken_scenes
                ]
                cached_before = sum(item.final_cached for item in preflights)
                print(
                    f"Przygotowanie lektora: {cached_before} klipów w cache, "
                    f"{len(spoken_scenes) - cached_before} do przygotowania.",
                    file=output_stream, flush=True,
                )
                speech_clips.update(_prepare_voiceover_clips(
                    spoken_scenes,
                    tts_config=tts_config,
                    cache_dir=cache_dir,
                    voice_id=config.voice_id,
                    voice_speed=config.voice_speed,
                    backend=tts_backend,
                    ffmpeg=ffmpeg,
                    output_stream=output_stream,
                    progress_callback=progress_callback,
                ))
                speech_durations.update({order: clip.duration_s for order, clip in speech_clips.items()})
                if comment_jobs:
                    comment_clips.update(_prepare_voiceover_clips(
                        comment_jobs,
                        tts_config=tts_config,
                        cache_dir=cache_dir,
                        voice_id=config.voice_id,
                        voice_speed=config.voice_speed,
                        backend=tts_backend,
                        ffmpeg=ffmpeg,
                        output_stream=output_stream,
                        progress_callback=progress_callback,
                    ))
                voice_cached_count = sum(item.cached for item in speech_clips.values())
                voice_generated_count = len(speech_clips) - voice_cached_count
            else:
                print("DRY-RUN: klipy lektora nie są pobierane ani generowane.", file=output_stream)

    if config.narration_mode == "voiceover" and speech_durations:
        from .render_voiceover import fit_voiceover_timeline, SpeechWindow
        plan, scenes, voice_windows, scene_extensions = fit_voiceover_timeline(
            scenes, render_profile, config,
            credits_duration_s=credits_duration,
            credits_line_count=credits_layout.line_count,
            speech_durations=speech_durations,
            lead_in_s=tts_config.lead_in_s,
            tail_margin_s=tts_config.tail_margin_s,
        )
        voice_windows = [
            SpeechWindow(
                window.scene_order, window.start_s, window.end_s, speech_clips[window.scene_order].path,
                max_end_s=window.max_end_s,
            )
            for window in voice_windows
        ]
    else:
        plan = build_timeline_plan(
            scenes,
            render_profile,
            config,
            credits_duration_s=credits_duration,
            credits_line_count=credits_layout.line_count,
        )
    has_video_audio = any(
        segment.kind == "scene" and segment.scene is not None
        and segment.scene.scene_type == "video" and segment.scene.video_audio == "on"
        and segment.scene.has_audio
        for segment in plan.segments
    )
    selected_video_encoder = _resolve_video_encoder(config.video_encoder, ffmpeg, output_stream)
    config = replace(config, video_encoder=selected_video_encoder)
    _print_plan(
        plan,
        project_id=slug,
        output_path=output_file,
        scenes=scenes,
        music=music,
        title=title,
        dry_run=dry_run,
        stream=output_stream,
        video_encoder=selected_video_encoder,
        narration_mode=config.narration_mode,
        voice_label=(tts_config.voices or {}).get(config.voice_id, {}).get("label", config.voice_id.title()) if tts_config else config.voice_id.title(),
        voice_speed_label=(tts_config.speeds or {}).get(config.voice_speed, {}).get("label", config.voice_speed) if tts_config else config.voice_speed,
        voice_clip_count=len([scene for scene in scenes if scene.scene_type == "photo" and scene.caption.strip()]) if config.narration_mode == "voiceover" else 0,
        voice_cached_count=voice_cached_count,
        voice_generated_count=voice_generated_count,
        scene_extensions=scene_extensions,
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

    progress_lock = threading.RLock()

    def report_progress(message: str, completed_frames: int) -> None:
        with progress_lock:
            print(message, file=output_stream, flush=True)
            if progress_callback is not None:
                progress_callback(max(0, min(plan.total_frames, completed_frames)), plan.total_frames, message)

    def event_frames(event: dict[str, str], fps: int, maximum: int) -> int:
        raw_frame = event.get("frame")
        if raw_frame and raw_frame.isdigit():
            return max(0, min(maximum, int(raw_frame)))
        raw_time = event.get("out_time_us")
        if raw_time and raw_time.lstrip("-").isdigit():
            return max(0, min(maximum, round(int(raw_time) * fps / 1_000_000)))
        return 0

    def speed_label(event: dict[str, str]) -> str:
        speed = event.get("speed", "").strip()
        if not speed or speed.upper() == "N/A":
            return ""
        return speed.replace("x", "×")

    def progress_message(label: str, event: dict[str, str], current: int, total: int) -> str:
        percent = 100 if total <= 0 else max(0, min(100, int(current * 100 / total)))
        speed = speed_label(event)
        return f"{label} · {percent}%" + (f" · {speed}" if speed else "")

    try:
        with tempfile.TemporaryDirectory(prefix="photo-inventory-render-") as temporary:
            temporary_dir = Path(temporary)
            voiceover_track_path = None
            video_audio_track_path = None
            video_duck_expression = ""
            video_audio_windows = []
            if has_video_audio:
                from .render_voiceover import build_duck_envelope, build_video_audio_track, SpeechWindow
                video_audio_track_path = build_video_audio_track(
                    ffmpeg, plan, config, temporary_dir / "video_audio_track.wav",
                )
                video_audio_windows = [
                    SpeechWindow(
                        scene_order=segment.scene.scene_order,
                        start_s=segment.start_frame / plan.profile.fps,
                        end_s=(segment.start_frame + segment.duration_frames) / plan.profile.fps,
                        clip_path=Path(),
                    )
                    for segment in plan.segments
                    if segment.kind == "scene" and segment.scene is not None
                    and segment.scene.scene_type == "video" and segment.scene.video_audio == "on"
                    and segment.scene.has_audio
                ]
                if music is not None:
                    video_duck_expression = build_duck_envelope(
                        video_audio_windows,
                        duck_level=config.video_audio_duck_level,
                        fade_down_s=config.video_audio_duck_fade_down_s,
                        fade_up_s=config.video_audio_duck_fade_up_s,
                        merge_gap_s=0.0,
                    )
            # Narration and timed video comments share one voice track and one set of duck windows.
            comment_windows: list[Any] = []
            if config.narration_mode == "voiceover" and comment_clips:
                from .video_comments import place_comment_speech
                comment_windows = place_comment_speech(
                    _comment_speech_slots(plan), comment_clips, ffmpeg=ffmpeg, temp_dir=temporary_dir,
                    sample_rate=tts_config.sample_rate if tts_config else 24_000,
                )
            speech_windows = [*voice_windows, *comment_windows]
            if config.narration_mode == "voiceover" and speech_windows:
                from .render_voiceover import compose_voiceover_track
                voiceover_track_path = temporary_dir / "voiceover_track.wav"
                compose_voiceover_track(
                    {scene_order: clip.path for scene_order, clip in speech_clips.items()},
                    speech_windows,
                    duration_s=plan.duration_s,
                    output_path=voiceover_track_path,
                    sample_rate=tts_config.sample_rate if tts_config else 24_000,
                )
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
                chunk_paths: list[Path | None] = [None] * len(batches)
                batch_frames = [0] * len(batches)
                batch_finished = [False] * len(batches)
                mux_progress_start = max(0, int(plan.total_frames * 0.97))
                forced_fades = _forced_fade_indices(plan)
                process_group = _FfmpegProcessGroup()

                def aggregated_batch_progress(batch_index: int, event: dict[str, str]) -> None:
                    batch = batches[batch_index]
                    local_frames = event_frames(event, plan.profile.fps, batch.plan.total_frames)
                    with progress_lock:
                        batch_frames[batch_index] = max(batch_frames[batch_index], local_frames)
                        total_rendered = min(plan.total_frames, sum(batch_frames))
                        completed = round(total_rendered / plan.total_frames * mux_progress_start)
                        finished_count = sum(batch_finished)
                        percent = int(completed * 100 / plan.total_frames) if plan.total_frames else 0
                        message = f"Renderowanie paczek ({finished_count}/{len(batches)} gotowe) · {percent}%"
                        speed = speed_label(event)
                        if speed:
                            message += f" · {speed}"
                        report_progress(message, completed)

                workers, threads_per_worker = _batch_parallelism(len(batches), config)

                def render_package(batch_index: int, batch: RenderBatch) -> Path:
                    if process_group.cancelled:
                        raise RenderError("Renderowanie paczki anulowano po błędzie innej paczki.")
                    chunk_path = temporary_dir / f"render-batch-{batch_index + 1:03d}.mp4"
                    batch_filter = temporary_dir / f"filter-batch-{batch_index + 1:03d}.txt"
                    batch_assets = [assets[index] for index in batch.asset_indexes]
                    transition_indices = list(range(batch.start_index, batch.stop_index - 1))
                    if batch.stop_index < len(plan.segments):
                        transition_indices.append(batch.stop_index - 1)
                    if len(transition_indices) != len(batch.plan.transitions):
                        raise RenderError("Błąd wewnętrzny mapowania przejść w paczce.")
                    batch_command, _batch_graph = build_ffmpeg_command(
                        ffmpeg,
                        chunk_path,
                        batch_filter,
                        batch.plan,
                        batch_assets,
                        music=None,
                        config=replace(config, threads=threads_per_worker),
                        credits_layout=credits_layout,
                        transition_indices=transition_indices,
                        forced_fade_indices=forced_fades,
                        intermediate=True,
                    )
                    _execute_ffmpeg(
                        batch_command,
                        stage=f"Renderowanie paczki {batch_index + 1}/{len(batches)}",
                        progress_callback=lambda event: aggregated_batch_progress(batch_index, event),
                        process_group=process_group,
                    )
                    if not chunk_path.is_file() or chunk_path.stat().st_size == 0:
                        raise RenderError(
                            f"ffmpeg nie utworzył prawidłowego pliku pośredniego dla paczki {batch_index + 1}/{len(batches)}."
                        )
                    return chunk_path

                with progress_lock:
                    report_progress(f"Renderowanie paczek (0/{len(batches)} gotowe) · 0%", 0)
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="render-batch") as executor:
                    futures = {
                        executor.submit(render_package, index, batch): index
                        for index, batch in enumerate(batches)
                    }
                    try:
                        for future in as_completed(futures):
                            batch_index = futures[future]
                            chunk_paths[batch_index] = future.result()
                            with progress_lock:
                                batch_frames[batch_index] = batches[batch_index].plan.total_frames
                                batch_finished[batch_index] = True
                                total_rendered = min(plan.total_frames, sum(batch_frames))
                                completed = round(total_rendered / plan.total_frames * mux_progress_start)
                                finished_count = sum(batch_finished)
                                percent = int(completed * 100 / plan.total_frames) if plan.total_frames else 0
                                message = f"Renderowanie paczek ({finished_count}/{len(batches)} gotowe) · {percent}%"
                                report_progress(message, completed)
                    except BaseException:
                        process_group.terminate_all()
                        for future in futures:
                            future.cancel()
                        raise

                if sum(batch.plan.total_frames for batch in batches) != plan.total_frames:
                    raise RenderError(
                        f"Błąd wewnętrzny sumy klatek paczek: "
                        f"{sum(batch.plan.total_frames for batch in batches)} zamiast {plan.total_frames}."
                    )
                if any(path is None for path in chunk_paths):
                    raise RenderError("Nie wszystkie paczki renderowania zostały ukończone.")
                ordered_chunk_paths = [path for path in chunk_paths if path is not None]
                concat_list = temporary_dir / "concat_list.txt"
                concat_list.write_text(
                    "".join(_concat_file_entry(path) for path in ordered_chunk_paths),
                    encoding="utf-8",
                    newline="\n",
                )
                filter_script = temporary_dir / "filter-audio.txt"
                descriptor, temp_name = tempfile.mkstemp(
                    prefix=f".{output_file.stem}.render-", suffix=".mp4", dir=output_file.parent
                )
                os.close(descriptor)
                temp_output = Path(temp_name)
                temp_output.unlink()
                combine_stage = "Łączenie gotowych paczek i dodawanie muzyki"
                command = build_ffmpeg_concat_command(
                    ffmpeg,
                    concat_list,
                    temp_output,
                    filter_script,
                    plan,
                    music=music if config.narration_mode == "subtitles" and not has_video_audio else None,
                    config=config,
                )
                report_progress(f"{combine_stage} · 0%", mux_progress_start)

                def concat_progress(event: dict[str, str]) -> None:
                    local_frames = event_frames(event, plan.profile.fps, plan.total_frames)
                    fraction = min(1.0, local_frames / plan.total_frames) if plan.total_frames else 1.0
                    mux_span = max(1, plan.total_frames - mux_progress_start - 1)
                    completed = mux_progress_start + round(fraction * mux_span)
                    report_progress(progress_message(combine_stage, event, local_frames, plan.total_frames), completed)

                _execute_ffmpeg(command, stage=combine_stage, progress_callback=concat_progress)
            else:
                stage = f"Renderowanie {len(scenes)} scen i kodowanie końcowe"
                report_progress(f"{stage} · 0%", 0)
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
                    music=music if config.narration_mode == "subtitles" and not has_video_audio else None,
                    config=config,
                    credits_layout=credits_layout,
                )

                def direct_progress(event: dict[str, str]) -> None:
                    local_frames = event_frames(event, plan.profile.fps, plan.total_frames)
                    completed = min(plan.total_frames - 1, local_frames)
                    report_progress(progress_message(stage, event, local_frames, plan.total_frames), completed)

                _execute_ffmpeg(command, stage=stage, progress_callback=direct_progress)

            if has_video_audio or (config.narration_mode == "voiceover" and (voiceover_track_path is not None or music is not None)):
                from .render_voiceover import (
                    build_duck_envelope, build_voiceover_mux_command, default_duck_merge_gap_s,
                )
                video_only_path = temp_output
                descriptor, mux_name = tempfile.mkstemp(
                    prefix=f".{output_file.stem}.voiceover-", suffix=".mp4", dir=output_file.parent,
                )
                os.close(descriptor)
                mux_output = Path(mux_name)
                mux_output.unlink(missing_ok=True)
                audio_filter_script = temporary_dir / "voiceover-filter-complex.txt"
                duck_expression = ""
                if speech_windows and music is not None and tts_config is not None:
                    duck_expression = build_duck_envelope(
                        speech_windows,
                        duck_level=tts_config.duck_level,
                        fade_down_s=tts_config.duck_fade_down_s,
                        fade_up_s=tts_config.duck_fade_up_s,
                        merge_gap_s=(
                            tts_config.duck_merge_gap_s
                            if tts_config.duck_merge_gap_s is not None
                            else default_duck_merge_gap_s(
                                lead_in_s=tts_config.lead_in_s,
                                tail_margin_s=tts_config.tail_margin_s,
                                transition_s=plan.transition_frames / render_profile.fps,
                            )
                        ),
                    )
                # Speech (narration or comment) also lowers the clip's own sound, not only the music.
                video_audio_speech_duck = ""
                if speech_windows and video_audio_track_path is not None:
                    video_audio_speech_duck = build_duck_envelope(
                        speech_windows,
                        duck_level=config.video_audio_duck_level,
                        fade_down_s=config.video_audio_duck_fade_down_s,
                        fade_up_s=config.video_audio_duck_fade_up_s,
                        merge_gap_s=0.0,
                    )
                mux_command, _audio_graph = build_voiceover_mux_command(
                    ffmpeg,
                    video_only_path,
                    mux_output,
                    audio_filter_script,
                    voiceover_path=voiceover_track_path,
                    music=music,
                    config=config,
                    duration_s=plan.duration_s,
                    audio_bitrate=plan.profile.audio_bitrate,
                    duck_expression=duck_expression,
                    video_audio_path=video_audio_track_path,
                    video_duck_expression=video_duck_expression,
                    video_audio_speech_duck_expression=video_audio_speech_duck,
                )
                mux_stage = "Końcowy miks lektora, dźwięku wideo i muzyki"
                temp_output = mux_output
                report_progress(f"{mux_stage} · 0%", max(0, int(plan.total_frames * 0.97)))
                _execute_ffmpeg(
                    mux_command,
                    stage=mux_stage,
                    progress_callback=lambda event: report_progress(
                        progress_message(mux_stage, event, event_frames(event, plan.profile.fps, plan.total_frames), plan.total_frames),
                        min(plan.total_frames, event_frames(event, plan.profile.fps, plan.total_frames)),
                    ),
                )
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
            report_progress(f"Render zakończony — {len(scenes)}/{len(scenes)} scen.", plan.total_frames)
            if preview_start_scene is None:
                _write_render_timeline(
                    output_file=output_file, profile=profile, config=config, tts_config=tts_config,
                    plan=plan, scenes=scenes, storyboard_scenes=storyboard_scenes,
                    voice_windows=speech_windows, speech_clips=speech_clips, music_path=music_path,
                    title=title, subtitle=subtitle, year=year, limit=limit, output_stream=output_stream,
                )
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
    parser.add_argument("--no-intro", action="store_true", help="Pomiń planszę początkową (INTRO).")
    parser.add_argument("--no-credits", action="store_true", help="Pomiń segment napisów końcowych.")
    parser.add_argument("--no-outro", action="store_true", help="Pomiń planszę końcową (THE END).")
    parser.add_argument("--output", help="Docelowy plik MP4; domyślnie output_<profile>.mp4 w katalogu projektu.")
    parser.add_argument("--limit", type=int, help="Renderuj pierwsze N scen (z uwzględnieniem flag --no-intro, --no-credits i --no-outro).")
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
            include_intro=False if args.no_intro else None,
            include_credits=False if args.no_credits else None,
            include_outro=False if args.no_outro else None,
            output_path=args.output,
            limit=args.limit,
            dry_run=args.dry_run,
            force=args.force,
        )
    except (OSError, ValueError, RenderError) as exc:
        print(f"Błąd renderowania: {exc}", file=sys.stderr)
        return 2
    return 0
