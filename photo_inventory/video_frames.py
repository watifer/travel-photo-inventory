"""Shared local video key-frame extraction for ONNX indexing and Gemini Vision."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence


def _read_rgb_image(path: Path) -> Any | None:
    try:
        from PIL import Image, ImageOps
        if path.is_symlink() or not path.is_file() or path.stat().st_size <= 0:
            return None
        with Image.open(path) as opened:
            opened.load()
            oriented = ImageOps.exif_transpose(opened)
            try:
                return oriented.convert("RGB").copy()
            finally:
                if oriented is not opened:
                    oriented.close()
    except (OSError, ValueError):
        return None
    except Exception as exc:
        try:
            from PIL import Image
            if isinstance(exc, Image.DecompressionBombError):
                return None
        except ImportError:
            pass
        raise


def _keyframe_times(duration_s: float) -> list[float]:
    duration = float(duration_s)
    if not math.isfinite(duration) or duration <= 0:
        return []
    # Stay strictly before the nominal duration; some MP4s have no decodable
    # frame exactly at EOF. Preserve distinct samples even for tiny clips.
    epsilon = min(0.001, duration / 10)
    latest = max(0.0, duration - epsilon)
    marks: list[float] = []
    for fraction in (0.15, 0.50, 0.85):
        mark = min(latest, max(0.0, duration * fraction))
        mark = round(mark, 6)
        if mark not in marks:
            marks.append(mark)
    return marks


def extract_video_keyframes(
    video_path: str | os.PathLike[str] | None,
    duration_s: float,
    ffmpeg_path: str | os.PathLike[str] | None,
    *,
    fallback_thumb_path: str | os.PathLike[str] | None = None,
    runner: Callable[..., Any] | None = None,
) -> tuple[list[Image.Image], str | None]:
    """Return 1–3 decoded RGB frames and an optional non-fatal warning.

    FFmpeg writes temporary JPEGs; verified images are copied into memory before
    the temporary directory is removed. Input-side ``-ss`` keeps seeks quick.
    """
    run = runner or subprocess.run
    frames: list[Image.Image] = []
    failures: list[str] = []
    source = Path(video_path).expanduser() if isinstance(video_path, (str, os.PathLike)) else None
    executable = os.fspath(ffmpeg_path) if ffmpeg_path else None
    source_ready = False
    try:
        source_ready = bool(source and not source.is_symlink() and source.is_file())
    except OSError:
        source_ready = False

    if source_ready and executable:
        try:
            with tempfile.TemporaryDirectory(prefix="photo-inventory-video-frames-") as temporary:
                temp_root = Path(temporary)
                for index, timestamp in enumerate(_keyframe_times(duration_s)):
                    output = temp_root / f"frame-{index:02d}.jpg"
                    try:
                        completed = run(
                            [executable, "-hide_banner", "-loglevel", "error", "-ss", f"{timestamp:.6f}",
                             "-i", str(source), "-frames:v", "1", "-q:v", "2", "-y", str(output)],
                            check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        )
                        if getattr(completed, "returncode", 1) != 0:
                            failures.append(f"klatka {timestamp:.3f} s: FFmpeg zwrócił błąd")
                            continue
                        decoded = _read_rgb_image(output)
                        if decoded is None:
                            failures.append(f"klatka {timestamp:.3f} s: brak poprawnego obrazu")
                            continue
                        frames.append(decoded)
                    except (OSError, ValueError, subprocess.SubprocessError) as exc:
                        failures.append(f"klatka {timestamp:.3f} s: {type(exc).__name__}")
        except OSError as exc:
            failures.append(f"nie można utworzyć katalogu tymczasowego ({type(exc).__name__})")
    elif not executable:
        failures.append("brak programu ffmpeg")
    elif not source_ready:
        failures.append("źródłowy klip jest niedostępny")

    if frames:
        warning = "Nie udało się pobrać wszystkich klatek; użyto pozostałych poprawnych." if failures else None
        return frames, warning

    fallback = Path(fallback_thumb_path).expanduser() if fallback_thumb_path is not None else None
    if fallback is not None:
        image = _read_rgb_image(fallback)
        if image is not None:
            detail = "Użyto miniatury projektu zamiast klatek wideo."
            if failures:
                detail += " " + "; ".join(failures[:3]) + "."
            return [image], detail

    reason = "; ".join(failures[:3]) or "nie udało się odczytać żadnej klatki"
    if fallback is not None:
        reason += "; miniatura projektu jest niedostępna lub nieczytelna"
    else:
        reason += "; brak miniatury projektu"
    return [], f"Pominięto klip wideo: {reason}."


def build_video_contact_sheet(
    frames: Sequence[Any],
    *,
    tile_height: int = 416,
    tile_width: int = 448,
    separator: int = 6,
) -> bytes:
    """Build a compact, EXIF-free horizontal JPEG sheet for Gemini Vision only."""
    from PIL import Image, ImageOps
    if not 384 <= tile_height <= 448 or tile_width < 64 or not 0 <= separator <= 32:
        raise ValueError("Nieprawidłowy rozmiar tryptyku wideo.")
    if not frames or len(frames) > 3:
        raise ValueError("Tryptyk wymaga od 1 do 3 poprawnych klatek.")
    tiles: list[Image.Image] = []
    try:
        for frame in frames:
            if isinstance(frame, Image.Image):
                frame.load()
                image = ImageOps.exif_transpose(frame).convert("RGB")
            else:
                image = _read_rgb_image(Path(frame))
                if image is None:
                    continue
            image.thumbnail((tile_width, tile_height), Image.Resampling.LANCZOS)
            tiles.append(image)
        if not tiles:
            raise ValueError("Tryptyk nie zawiera czytelnych klatek.")
        canvas = Image.new("RGB", (len(tiles) * tile_width + (len(tiles) - 1) * separator, tile_height), (22, 24, 28))
        try:
            for index, tile in enumerate(tiles):
                x = index * (tile_width + separator) + (tile_width - tile.width) // 2
                y = (tile_height - tile.height) // 2
                canvas.paste(tile, (x, y))
            from io import BytesIO
            buffer = BytesIO()
            canvas.save(buffer, format="JPEG", quality=84, optimize=True, exif=b"")
            return buffer.getvalue()
        finally:
            canvas.close()
    finally:
        for tile in tiles:
            tile.close()
