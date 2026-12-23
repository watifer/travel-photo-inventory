"""Timed comments on video scenes (Stage 4B).

A comment is `{"at_s": seconds, "text": str}` stored on a `video` scene. `at_s` uses the clock
of the ORIGINAL video file, the same clock as `clip_start_s` / `clip_end_s` (Od / Do). Comments
outside `[clip_start_s, clip_end_s)` stay in the storyboard (the UI warns about them) but are
skipped by the renderer. The video itself is never lengthened for a comment.

This module only holds pure logic. It deliberately imports the renderer lazily, so both
`render` and `voiceover_remux` can import it at module level without a cycle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

MAX_VIDEO_COMMENTS = 30
MAX_COMMENT_CHARS = 300
# Closer comments are allowed in the storyboard (the UI shows a warning). Subtitles shorten
# their on-screen time; voiceover needs the speech itself to end before the next comment.
COMMENT_FADE_S = 0.35
MIN_SUBTITLE_WINDOW_S = 0.2


def format_mmss_d(seconds: float) -> str:
    """Format clip-file time as mm:ss.d, the notation used in the UI and in error messages."""
    tenths = round(max(0.0, float(seconds)) * 10)
    minutes, rest = divmod(tenths, 600)
    return f"{minutes:02d}:{rest / 10:04.1f}"


def normalize_comments(raw: Any) -> list[dict[str, Any]]:
    """Validate storyboard comments and return them sorted by `at_s`.

    A row with an empty text is dropped (the UI keeps it only as an unsaved draft).
    Raises ValueError with a Polish message for anything malformed.
    """
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > MAX_VIDEO_COMMENTS:
        raise ValueError(f"Komentarze sceny wideo muszą być listą (maks. {MAX_VIDEO_COMMENTS}).")
    cleaned: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Nieprawidłowy komentarz w scenie wideo.")
        at = item.get("at_s")
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(float(at)) or float(at) < 0:
            raise ValueError("Czas komentarza musi być liczbą sekund od 0.")
        text = item.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Tekst komentarza musi być tekstem.")
        text = text.strip()
        if not text:
            continue
        if len(text) > MAX_COMMENT_CHARS:
            raise ValueError(f"Komentarz może mieć maksymalnie {MAX_COMMENT_CHARS} znaków.")
        cleaned.append({"at_s": round(float(at), 3), "text": text})
    cleaned.sort(key=lambda comment: comment["at_s"])
    return cleaned


def comment_pairs(comments: Iterable[dict[str, Any]]) -> tuple[tuple[float, str], ...]:
    """Immutable `(at_s, text)` pairs for `RenderScene`, already sorted."""
    return tuple((float(item["at_s"]), str(item["text"])) for item in comments)


def outside_clip(at_s: float, clip_start_s: float, clip_end_s: float) -> bool:
    return not (clip_start_s <= at_s < clip_end_s)


def active_comments(
    comments: Sequence[tuple[float, str]], clip_start_s: float, clip_end_s: float,
) -> list[tuple[int, float, str]]:
    """Comments inside the clip as `(number, seconds from clip start, text)`.

    `number` is the 1-based position in the full list, so it stays stable when comments outside
    the clip are ignored.
    """
    active: list[tuple[int, float, str]] = []
    for number, (at_s, text) in enumerate(comments, start=1):
        if outside_clip(float(at_s), clip_start_s, clip_end_s):
            continue
        active.append((number, float(at_s) - clip_start_s, text))
    return active


def caption_window(
    rel_s: float, next_rel_s: float | None, clip_s: float, text: str, *,
    chars_per_s: float, tail_s: float,
) -> tuple[float, float] | None:
    """On-screen window of a subtitle comment, in seconds from the clip start.

    Reading time follows the same rule as photo captions (`chars_per_s`, `tail_s`). The window
    is cut before the next comment and at the end of the clip, and never extends the clip.
    Returns None when less than MIN_SUBTITLE_WINDOW_S is left.
    """
    reading_s = len(text) / chars_per_s + tail_s
    end_s = min(rel_s + reading_s, clip_s)
    if next_rel_s is not None:
        end_s = min(end_s, next_rel_s)
    if end_s - rel_s < MIN_SUBTITLE_WINDOW_S:
        return None
    return rel_s, end_s


@dataclass(frozen=True)
class SpeechSlot:
    """Where one comment's speech may sit on the render timeline."""

    key: tuple[int, int]  # (scene_order, comment number): the TTS clip key
    scene_order: int
    number: int
    at_s: float  # clip-file time, quoted in messages as mm:ss.d
    start_s: float  # render-timeline start
    max_end_s: float  # latest render-timeline end: next comment, or the end of the clip
    text: str


def speech_slots(
    scene_order: int, scene_start_s: float, clip_start_s: float, clip_end_s: float,
    comments: Sequence[tuple[float, str]],
) -> list[SpeechSlot]:
    active = active_comments(comments, clip_start_s, clip_end_s)
    scene_end_s = scene_start_s + (clip_end_s - clip_start_s)
    slots: list[SpeechSlot] = []
    for position, (number, rel_s, text) in enumerate(active):
        if position + 1 < len(active):
            max_end_s = min(scene_start_s + active[position + 1][1], scene_end_s)
        else:
            max_end_s = scene_end_s
        slots.append(SpeechSlot(
            key=(scene_order, number), scene_order=scene_order, number=number,
            at_s=clip_start_s + rel_s, start_s=scene_start_s + rel_s,
            max_end_s=max_end_s, text=text,
        ))
    return slots


def comment_too_long_message(slot: SpeechSlot, clip_s: float, window_s: float) -> str:
    from .voiceover_remux import ATEMPO_MAX_RATIO

    return (
        f"Scena {slot.scene_order}, komentarz {format_mmss_d(slot.at_s)}: nagranie trwa {clip_s:.1f} s, "
        f"a w filmie jest na nie miejsce {max(0.0, window_s):.1f} s "
        f"(maks. z przyspieszeniem {max(0.0, window_s) * ATEMPO_MAX_RATIO:.1f} s). "
        "Skróć tekst albo przesuń komentarz wcześniej."
    )


def place_comment_speech(
    slots: Sequence[SpeechSlot],
    clips: dict[tuple[int, int], Any],
    *,
    ffmpeg: str,
    temp_dir: Path,
    sample_rate: int,
    run_atempo: Any | None = None,
) -> list[Any]:
    """Fit each comment clip into its slot, speeding it up by at most ATEMPO_MAX_RATIO.

    All slots are checked before any FFmpeg work, so a too-long comment fails fast with the
    scene number and the clip time (mm:ss.d). Returns SpeechWindow objects with kind="comment".
    """
    from .render import RenderError
    from .render_voiceover import SpeechWindow
    from .voiceover_remux import _atempo_clip, fit_clip_to_window

    run = run_atempo or _atempo_clip
    decisions: list[tuple[SpeechSlot, Any, str, float]] = []
    problems: list[str] = []
    for slot in slots:
        clip = clips.get(slot.key)
        if clip is None:
            continue
        window_s = slot.max_end_s - slot.start_s
        action, factor = fit_clip_to_window(clip_duration_s=float(clip.duration_s), window_s=window_s)
        if action == "too_long":
            problems.append(comment_too_long_message(slot, float(clip.duration_s), window_s))
        else:
            decisions.append((slot, clip, action, factor))
    if problems:
        raise RenderError(" ".join(problems))

    windows: list[Any] = []
    for slot, clip, action, factor in decisions:
        clip_path = Path(clip.path)
        used_s = float(clip.duration_s)
        if action == "speed":
            clip_path = temp_dir / f"comment-{slot.scene_order:04d}-{slot.number:02d}.wav"
            run(ffmpeg, Path(clip.path), clip_path, factor, sample_rate)
            used_s = float(clip.duration_s) / factor
        windows.append(SpeechWindow(
            slot.scene_order, slot.start_s, slot.start_s + used_s, clip_path,
            max_end_s=slot.max_end_s, kind="comment",
        ))
    return windows
