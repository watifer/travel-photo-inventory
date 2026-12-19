"""Lossless concatenation of already-rendered MP4 parts with FFmpeg (`concat -c copy`).

This module only joins finished files. It never re-encodes, never generates title
cards and never touches the AI or TTS pipelines: chapter cards are created inside
the individual projects (regular `title_card` scenes with intro/outro disabled).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

MIN_PARTS = 2
MAX_PARTS = 50
FPS_TOLERANCE = 0.01
PROBE_TIMEOUT_S = 60
CONCAT_TIMEOUT_S = 3600

_OUTPUT_STEM_RE = re.compile(r"^[\w][\w .\-]{0,79}$")
_MERGED_FILE_RE = re.compile(r"^[\w][\w .\-]{0,79}\.mp4$")
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


class MergeError(ValueError):
    """User-facing error raised for any problem with merging."""


@dataclass(frozen=True)
class AudioInfo:
    codec: str
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    size_bytes: int
    duration_s: float
    codec: str
    width: int
    height: int
    fps: float
    pix_fmt: str
    audio: AudioInfo | None

    @property
    def resolution_label(self) -> str:
        return f"{self.width}×{self.height}"


@dataclass(frozen=True)
class MergeResult:
    output_path: Path
    size_bytes: int
    duration_s: float
    part_count: int
    ffmpeg_stderr: str


# ---------------------------------------------------------------------------
# Binaries
# ---------------------------------------------------------------------------

def require_ffmpeg_binaries() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg:
        raise MergeError("Nie znaleziono `ffmpeg` w PATH. Zainstaluj FFmpeg i uruchom ponownie Kreator.")
    if not ffprobe:
        raise MergeError("Nie znaleziono `ffprobe` w PATH. Zainstaluj FFmpeg (ffprobe) i uruchom ponownie Kreator.")
    return ffmpeg, ffprobe


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------

def _parse_rate(text: object) -> float | None:
    if not isinstance(text, str) or not text:
        return None
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            value = float(numerator) / float(denominator)
        else:
            value = float(text)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def _as_int(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def probe_video(path: Path, ffprobe: str) -> VideoInfo:
    """Read the parameters that decide whether `concat -c copy` is lossless."""
    path = Path(path)
    if not path.is_file():
        raise MergeError(f"Nie znaleziono pliku filmu: {path.name}.")
    command = [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MergeError(f"Nie udało się uruchomić ffprobe dla pliku {path.name}.") from exc
    if completed.returncode != 0:
        raise MergeError(f"ffprobe nie może odczytać pliku {path.name}.")
    try:
        data = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MergeError(f"ffprobe zwrócił nieczytelne dane dla pliku {path.name}.") from exc
    streams = data.get("streams") if isinstance(data, dict) else None
    streams = streams if isinstance(streams, list) else []
    video = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None)
    if video is None:
        raise MergeError(f"Plik {path.name} nie zawiera strumienia wideo.")
    audio_stream = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"), None)

    width = _as_int(video.get("width"))
    height = _as_int(video.get("height"))
    if not width or not height:
        raise MergeError(f"ffprobe nie odczytał rozdzielczości pliku {path.name}.")
    fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate"))
    if fps is None:
        raise MergeError(f"ffprobe nie odczytał liczby klatek na sekundę w pliku {path.name}.")

    duration = None
    format_info = data.get("format") if isinstance(data, dict) else None
    if isinstance(format_info, dict):
        try:
            duration = float(format_info.get("duration"))
        except (TypeError, ValueError):
            duration = None
    if duration is None:
        try:
            duration = float(video.get("duration"))
        except (TypeError, ValueError):
            duration = 0.0

    audio = None
    if audio_stream is not None:
        sample_rate = _as_int(audio_stream.get("sample_rate"))
        channels = _as_int(audio_stream.get("channels"))
        audio = AudioInfo(
            codec=str(audio_stream.get("codec_name") or "nieznany"),
            sample_rate=sample_rate or 0,
            channels=channels or 0,
        )

    return VideoInfo(
        path=path,
        size_bytes=path.stat().st_size,
        duration_s=max(0.0, duration),
        codec=str(video.get("codec_name") or "nieznany"),
        width=width,
        height=height,
        fps=fps,
        pix_fmt=str(video.get("pix_fmt") or "nieznany"),
        audio=audio,
    )


# ---------------------------------------------------------------------------
# Compatibility pre-flight
# ---------------------------------------------------------------------------

def check_compatibility(parts: Sequence[tuple[str, VideoInfo]]) -> None:
    """Raise MergeError with a precise Polish message if parts cannot be concatenated losslessly.

    `parts` is an ordered list of (label, info); the first part is the reference.
    """
    if len(parts) < MIN_PARTS:
        raise MergeError("Wybierz co najmniej 2 filmy do połączenia.")
    ref_label, ref = parts[0]
    hint = "Wyrenderuj wszystkie części w tej samej jakości i tym samym koderze."

    for label, info in parts[1:]:
        if info.codec != ref.codec:
            raise MergeError(
                f"{label} używa kodeku wideo {info.codec}, a {ref_label} używa {ref.codec}. {hint}"
            )
        if (info.width, info.height) != (ref.width, ref.height):
            raise MergeError(
                f"{label} ma {info.resolution_label}, a {ref_label} ma {ref.resolution_label}. {hint}"
            )
        if info.pix_fmt != ref.pix_fmt:
            raise MergeError(
                f"{label} ma format pikseli {info.pix_fmt}, a {ref_label} ma {ref.pix_fmt}. {hint}"
            )
        if abs(info.fps - ref.fps) > FPS_TOLERANCE:
            raise MergeError(
                f"{label} ma {info.fps:.3f} kl./s, a {ref_label} ma {ref.fps:.3f} kl./s. {hint}"
            )
        if (info.audio is None) != (ref.audio is None):
            with_audio, without_audio = (label, ref_label) if info.audio is not None else (ref_label, label)
            raise MergeError(
                f"{with_audio} ma ścieżkę dźwiękową, a {without_audio} nie ma. "
                "Wszystkie części muszą mieć dźwięk albo wszystkie muszą być bez dźwięku."
            )
        if info.audio is not None and ref.audio is not None:
            if info.audio.codec != ref.audio.codec:
                raise MergeError(
                    f"{label} ma dźwięk w kodeku {info.audio.codec}, a {ref_label} ma {ref.audio.codec}. {hint}"
                )
            if info.audio.sample_rate != ref.audio.sample_rate:
                raise MergeError(
                    f"{label} ma dźwięk o próbkowaniu {info.audio.sample_rate} Hz, a {ref_label} ma "
                    f"{ref.audio.sample_rate} Hz. {hint}"
                )
            if info.audio.channels != ref.audio.channels:
                raise MergeError(
                    f"{label} ma dźwięk o {info.audio.channels} kan., a {ref_label} ma {ref.audio.channels} kan. {hint}"
                )


# ---------------------------------------------------------------------------
# Concat list and names
# ---------------------------------------------------------------------------

def concat_path_entry(path: str | os.PathLike[str]) -> str:
    """Escape one path for an FFmpeg concat list line (`file '...'`)."""
    text = str(path)
    if "\n" in text or "\r" in text:
        raise MergeError("Ścieżka pliku nie może zawierać znaków nowej linii.")
    if os.name == "nt":
        text = text.replace("\\", "/")
    # Inside single quotes FFmpeg cannot escape a quote, so close, escape and reopen it.
    return text.replace("'", "'\\''")


def build_concat_list(paths: Sequence[str | os.PathLike[str]]) -> str:
    return "".join(f"file '{concat_path_entry(path)}'\n" for path in paths)


def safe_output_stem(name: object) -> str:
    """Validate a user-provided output name and return it without the `.mp4` suffix."""
    if not isinstance(name, str):
        raise MergeError("Podaj nazwę wynikowego filmu.")
    stem = name.strip()
    if stem.casefold().endswith(".mp4"):
        stem = stem[:-4].rstrip()
    if not stem:
        raise MergeError("Podaj nazwę wynikowego filmu.")
    if not _OUTPUT_STEM_RE.fullmatch(stem) or ".." in stem or stem.endswith((".", " ")):
        raise MergeError(
            "Nazwa filmu może zawierać litery, cyfry, spacje, kropkę, myślnik i podkreślenie (do 80 znaków)."
        )
    if stem.split(".", 1)[0].upper() in _RESERVED_NAMES:
        raise MergeError("Ta nazwa jest zarezerwowana przez system. Wybierz inną.")
    return stem


def validate_merged_filename(name: object) -> str:
    """Strict check for names of files inside the merged-movies folder (no paths at all)."""
    if not isinstance(name, str) or not _MERGED_FILE_RE.fullmatch(name) or ".." in name:
        raise ValueError("Nieprawidłowy plik filmu.")
    return name


# ---------------------------------------------------------------------------
# Concatenation
# ---------------------------------------------------------------------------

def merge_videos(
    parts: Sequence[tuple[str, VideoInfo]],
    output_path: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
) -> MergeResult:
    """Losslessly concatenate already-probed parts into `output_path` (atomic replace)."""
    output_path = Path(output_path)
    if len(parts) < MIN_PARTS:
        raise MergeError("Wybierz co najmniej 2 filmy do połączenia.")
    if len(parts) > MAX_PARTS:
        raise MergeError(f"Można połączyć najwyżej {MAX_PARTS} części naraz.")
    if output_path.suffix.casefold() != ".mp4":
        raise MergeError("Plik wynikowy musi mieć rozszerzenie .mp4.")
    if output_path.exists() or output_path.is_symlink():
        raise MergeError(
            f"Plik `{output_path.name}` już istnieje. Wybierz inną nazwę lub usuń poprzedni."
        )
    check_compatibility(parts)

    parent = output_path.parent
    list_fd, list_name = tempfile.mkstemp(prefix=f".{output_path.stem}.concat-", suffix=".txt", dir=parent)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.stem}.merge-", suffix=".tmp", dir=parent)
    list_path, tmp_out = Path(list_name), Path(tmp_name)
    os.close(tmp_fd)
    try:
        with os.fdopen(list_fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(build_concat_list([info.path.resolve() for _label, info in parts]))

        command = [
            ffmpeg, "-y", "-hide_banner", "-nostdin", "-loglevel", "warning",
            "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c", "copy", "-movflags", "+faststart", "-f", "mp4", str(tmp_out),
        ]
        try:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=CONCAT_TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise MergeError("Nie udało się uruchomić ffmpeg podczas łączenia filmów.") from exc
        if completed.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
            details = (completed.stderr or "").strip().splitlines()[-3:]
            suffix = f" Szczegóły: {' | '.join(details)}" if details else ""
            raise MergeError(f"ffmpeg nie zdołał połączyć filmów.{suffix}")

        output_info = probe_video(tmp_out, ffprobe)
        if output_path.exists() or output_path.is_symlink():
            raise MergeError(
                f"Plik `{output_path.name}` już istnieje. Wybierz inną nazwę lub usuń poprzedni."
            )
        try:
            os.chmod(tmp_out, 0o644)  # mkstemp creates 0600; keep ordinary file permissions
        except OSError:
            pass
        os.replace(tmp_out, output_path)
        return MergeResult(
            output_path=output_path,
            size_bytes=output_path.stat().st_size,
            duration_s=output_info.duration_s,
            part_count=len(parts),
            ffmpeg_stderr=completed.stderr or "",
        )
    finally:
        for leftover in (list_path, tmp_out):
            try:
                leftover.unlink()
            except FileNotFoundError:
                pass
