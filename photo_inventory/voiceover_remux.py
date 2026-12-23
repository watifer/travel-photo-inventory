"""Render timeline metadata and fast voiceover remux (`ffmpeg -c:v copy`).

A full voiceover render writes `<mp4 name>.timeline.json` next to the MP4. The timeline
records where every scene sits on the film's clock, which part of the scene the narration
may use, and the audio settings used. With it, a changed narration (new voice, new speed,
edited captions, re-recorded clips) can be mixed into the existing video without
re-encoding the picture. Structural changes still require a full render.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, TextIO

from .render import RenderError, RenderScene, TimelineSegment

TIMELINE_SCHEMA_VERSION = 1
TIMELINE_SUFFIX = ".timeline.json"
# A narration clip may be sped up by at most this factor to fit its window.
ATEMPO_MAX_RATIO = 1.18

NOT_REMUXABLE_HINT = "Szybka podmiana lektora jest niedostępna"


class VoiceoverRemuxError(RenderError):
    """Raised with a Polish, user-facing reason when a fast voice remux is not possible."""


def timeline_path_for(output_file: str | os.PathLike[str]) -> Path:
    output = Path(output_file)
    return output.with_name(output.name + TIMELINE_SUFFIX)


def _round(value: Any, digits: int = 3) -> float:
    try:
        return round(float(value or 0), digits)
    except (TypeError, ValueError):
        return 0.0


def scene_signature(scene: dict[str, Any]) -> dict[str, Any]:
    """Everything about a storyboard scene that shapes the picture or its timing.

    Photo captions are deliberately absent: in voiceover mode they are not burned into the
    video, so editing them only changes the narration.
    """
    scene_type = scene.get("scene_type", "photo")
    signature: dict[str, Any] = {
        "scene_type": scene_type,
        "media_id": scene.get("photo_id"),
        "duration_s": _round(scene.get("duration_s")),
        "preserve_full_frame": scene.get("preserve_full_frame") is True,
    }
    if scene_type == "video":
        signature["clip_start_s"] = _round(scene.get("clip_start_s"))
        signature["clip_end_s"] = _round(scene.get("clip_end_s"))
        signature["video_audio"] = scene.get("video_audio", "muted")
    if scene_type == "title_card":
        signature["caption"] = scene.get("caption", "")
    return signature


def _sorted_by_order(items: Iterable[Any], key: str = "scene_order") -> dict[int, Any]:
    return {getattr(item, key): item for item in items}


def _comment_entries(windows: Iterable[Any], scene_order: int) -> list[dict[str, Any]]:
    """Where a video scene's timed comments were spoken on the film's clock (Stage 4B)."""
    placed = sorted(
        (w for w in windows if getattr(w, "kind", "narration") == "comment" and w.scene_order == scene_order),
        key=lambda window: window.start_s,
    )
    return [
        {
            "start_s": round(window.start_s, 6),
            "end_s": round(window.end_s, 6),
            "max_end_s": round(window.max_end_s, 6) if window.max_end_s is not None else None,
        }
        for window in placed
    ]


def attach_storyboard_comments(plan: Any, storyboard_scenes: list[dict[str, Any]]) -> None:
    """Give the remux plan the CURRENT comments from the storyboard.

    Comments are narration, not picture, so editing them never needs a full render. Their
    positions come from the stored timeline (`start_frame`), which the picture still matches.
    """
    from .video_comments import comment_pairs, normalize_comments
    by_order = {scene.get("scene_order"): scene for scene in storyboard_scenes if isinstance(scene, dict)}
    updated = []
    for segment in plan.segments:
        scene = segment.scene
        if segment.kind != "scene" or scene is None or scene.scene_type != "video":
            updated.append(segment)
            continue
        try:
            comments = normalize_comments((by_order.get(scene.scene_order) or {}).get("comments"))
        except ValueError as exc:
            raise VoiceoverRemuxError(f"Scena {scene.scene_order}: {exc}") from exc
        updated.append(replace(segment, scene=replace(scene, comments=comment_pairs(comments))))
    plan.segments = updated


def build_timeline_document(
    *,
    output_file: Path,
    profile_name: str,
    config: Any,
    tts_config: Any,
    voice_id: str,
    voice_speed: str,
    plan: Any,
    scenes: list[RenderScene],
    storyboard_scenes: list[dict[str, Any]],
    voice_windows: Iterable[Any],
    speech_clips: dict[int, Any],
    music_path: str | None,
    visual: dict[str, Any],
) -> dict[str, Any]:
    """Describe a finished voiceover render so that its narration can be replaced later."""
    fps = plan.profile.fps
    segments: dict[int, TimelineSegment] = {
        segment.scene.scene_order: segment
        for segment in plan.segments
        if segment.kind == "scene" and segment.scene is not None
    }
    voice_windows = list(voice_windows)
    windows = _sorted_by_order(w for w in voice_windows if getattr(w, "kind", "narration") == "narration")
    stat = output_file.stat()
    entries: list[dict[str, Any]] = []
    for index, (scene, source) in enumerate(zip(scenes, storyboard_scenes), start=1):
        segment = segments[scene.scene_order]
        window = windows.get(scene.scene_order)
        # Window fields are flat and null for scenes without narration.
        speech_start_s = speech_max_s = None
        if window is not None and window.max_end_s is not None:
            speech_start_s = round(window.start_s, 6)
            speech_max_s = round(window.max_end_s - window.start_s, 6)
        entry: dict[str, Any] = {
            "index": index,
            "scene_order": scene.scene_order,
            "scene_type": scene.scene_type,
            "media_id": scene.photo_id,
            "start_frame": segment.start_frame,
            "duration_frames": segment.duration_frames,
            "start_s": round(segment.start_frame / fps, 6),
            "end_s": round((segment.start_frame + segment.duration_frames) / fps, 6),
            "signature": scene_signature(source),
            "relative_path": scene.relative_path,
            "clip_start_s": round(scene.clip_start_s, 6),
            "clip_end_s": round(scene.clip_end_s, 6),
            "video_audio_mode": scene.video_audio,
            "has_audio": bool(scene.has_audio),
            "speech_start_s": speech_start_s,
            "speech_max_s": speech_max_s,
            "comments": _comment_entries(voice_windows, scene.scene_order),
        }
        entries.append(entry)
    return {
        "schema_version": TIMELINE_SCHEMA_VERSION,
        "kind": "render_timeline",
        "profile": profile_name,
        "narration_mode": "voiceover",
        "video_filename": output_file.name,
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "rendered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fps": fps,
        "total_duration_s": round(plan.duration_s, 6),
        "total_frames": plan.total_frames,
        "voice": {"voice_id": voice_id, "voice_speed": voice_speed},
        "tts": {
            "sample_rate": tts_config.sample_rate if tts_config is not None else 24_000,
            "lead_in_s": tts_config.lead_in_s if tts_config is not None else None,
            "tail_margin_s": tts_config.tail_margin_s if tts_config is not None else None,
            "duck_level": tts_config.duck_level if tts_config is not None else None,
            "duck_fade_down_s": tts_config.duck_fade_down_s if tts_config is not None else None,
            "duck_fade_up_s": tts_config.duck_fade_up_s if tts_config is not None else None,
        },
        "audio": audio_settings(config, music_path),
        "visual": visual,
        "scenes": entries,
    }


def audio_settings(config: Any, music_path: str | None) -> dict[str, Any]:
    return {
        "music_path": music_path,
        "music_volume": config.music_volume,
        "music_fade_in_s": config.music_fade_in_s,
        "music_fade_out_s": config.music_fade_out_s,
        "music_crossfade_s": config.music_crossfade_s,
        "video_audio_volume": config.video_audio_volume,
        "video_audio_fade_s": config.video_audio_fade_s,
        "video_audio_duck_level": config.video_audio_duck_level,
        "video_audio_duck_fade_down_s": config.video_audio_duck_fade_down_s,
        "video_audio_duck_fade_up_s": config.video_audio_duck_fade_up_s,
        "video_audio_target_rms_dbfs": config.video_audio_target_rms_dbfs,
        "video_audio_max_gain_db": config.video_audio_max_gain_db,
        "video_audio_peak_ceiling_dbfs": config.video_audio_peak_ceiling_dbfs,
        "video_audio_min_active_rms_dbfs": config.video_audio_min_active_rms_dbfs,
    }


def subtitles_timeline_document(*, output_file: Path, profile_name: str) -> dict[str, Any]:
    """Marker for subtitle renders: the picture has burned-in captions, so no remux is possible."""
    stat = output_file.stat()
    return {
        "schema_version": TIMELINE_SCHEMA_VERSION,
        "kind": "render_timeline",
        "profile": profile_name,
        "narration_mode": "subtitles",
        "video_filename": output_file.name,
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "rendered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def visual_fingerprint(
    config: Any, *, title: str, subtitle: str | None, year: str | None,
) -> dict[str, Any]:
    """Settings that change the picture (not the narration). A mismatch needs a full render."""
    return {
        "title": title or "",
        "subtitle": subtitle or "",
        "year": year or "",
        "include_intro": bool(config.include_intro),
        "include_credits": bool(config.include_credits),
        "include_outro": bool(config.include_outro),
        "landscape_fit": config.landscape_fit,
        "transition_s": round(float(config.transition_s), 6),
    }


def write_timeline_atomic(output_file: Path, document: dict[str, Any]) -> Path:
    target = timeline_path_for(output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
    return target


def remove_timeline(output_file: Path) -> None:
    try:
        timeline_path_for(output_file).unlink()
    except FileNotFoundError:
        pass


def read_timeline(output_file: Path) -> dict[str, Any]:
    """Load the timeline for an MP4 and check it still describes that exact file."""
    path = timeline_path_for(output_file)
    if not output_file.is_file() or output_file.is_symlink():
        raise VoiceoverRemuxError("Nie znaleziono wyrenderowanego filmu. Wykonaj pełny render.")
    if path.is_symlink() or not path.is_file():
        raise VoiceoverRemuxError(
            "Brak osi czasu dla tego filmu (powstaje przy pełnym renderze w trybie lektora). "
            "Wykonaj pełny render, aby włączyć szybką podmianę lektora."
        )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VoiceoverRemuxError("Oś czasu filmu jest uszkodzona. Wykonaj pełny render.") from exc
    if not isinstance(document, dict) or document.get("schema_version") != TIMELINE_SCHEMA_VERSION:
        raise VoiceoverRemuxError("Oś czasu filmu ma nieobsługiwaną wersję. Wykonaj pełny render.")
    if document.get("narration_mode") != "voiceover":
        raise VoiceoverRemuxError(
            "Ten film ma napisy wypalone na obrazie, więc lektora nie da się podmienić bez ponownego renderu. "
            "Wykonaj pełny render w trybie lektora."
        )
    stat = output_file.stat()
    if document.get("video_filename") != output_file.name:
        raise VoiceoverRemuxError("Oś czasu dotyczy innego pliku MP4. Wykonaj pełny render.")
    if document.get("video_size") != stat.st_size or document.get("video_mtime_ns") != stat.st_mtime_ns:
        raise VoiceoverRemuxError(
            "Plik MP4 został zmieniony poza renderem, więc oś czasu nie pasuje do wideo. Wykonaj pełny render."
        )
    if not isinstance(document.get("scenes"), list):
        raise VoiceoverRemuxError("Oś czasu filmu jest niekompletna. Wykonaj pełny render.")
    return document


def _numbers(indexes: Iterable[int]) -> str:
    return ", ".join(f"Scena {index}" for index in indexes)


def _seconds(value: Any) -> str:
    return f"{float(value):.1f} s".replace(".", ",")


def describe_scene_change(index: int, stored: dict[str, Any], current: dict[str, Any]) -> str:
    """One short Polish sentence per changed scene, naming the scene and the kind of change."""
    parts: list[str] = []
    if stored.get("scene_type") != current.get("scene_type"):
        parts.append(f"zmieniono typ sceny ({stored.get('scene_type')} → {current.get('scene_type')}).")
    elif stored.get("media_id") != current.get("media_id"):
        parts.append("zmieniono zdjęcie lub klip wideo.")
    if (stored.get("clip_start_s"), stored.get("clip_end_s")) != (current.get("clip_start_s"), current.get("clip_end_s")):
        parts.append(
            f"zmieniono przycięcie wideo (od {_seconds(stored.get('clip_start_s') or 0)} "
            f"do {_seconds(stored.get('clip_end_s') or 0)} → od {_seconds(current.get('clip_start_s') or 0)} "
            f"do {_seconds(current.get('clip_end_s') or 0)})."
        )
    if stored.get("video_audio") != current.get("video_audio"):
        parts.append(f"zmieniono dźwięk klipu wideo ({stored.get('video_audio')} → {current.get('video_audio')}).")
    if stored.get("preserve_full_frame") != current.get("preserve_full_frame"):
        parts.append("zmieniono kadrowanie (zachowanie pełnego zdjęcia).")
    if stored.get("duration_s") != current.get("duration_s"):
        parts.append(
            f"zmieniono czas wyświetlania (z {_seconds(stored.get('duration_s') or 0)} na "
            f"{_seconds(current.get('duration_s') or 0)}) — to zmienia długość obrazu."
        )
    if not parts:
        parts.append("zmieniono strukturę sceny.")
    return f"Scena {index}: " + " ".join(parts)


def describe_structure_changes(entries: list[dict[str, Any]], storyboard_scenes: list[dict[str, Any]]) -> str:
    """Explain what changed since the render, or return '' when the picture structure matches."""
    stored = [entry.get("signature") or {} for entry in entries]
    current = [scene_signature(scene) for scene in storyboard_scenes]
    changed = [index for index, (old, new) in enumerate(zip(stored, current), start=1) if old != new]
    if not changed:
        return ""
    if sorted(json.dumps(item, sort_keys=True) for item in stored) == sorted(json.dumps(item, sort_keys=True) for item in current):
        return f"Kolejność scen się zmieniła ({_numbers(changed)}). Wykonaj pełny render."
    sentences = [describe_scene_change(index, stored[index - 1], current[index - 1]) for index in changed]
    return " ".join(sentences) + " Wykonaj pełny render."


def check_structure(
    timeline: dict[str, Any],
    storyboard_scenes: list[dict[str, Any]],
    visual: dict[str, Any],
    *,
    is_spoken: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Return the scenes whose narration must be recomputed, or raise if the film changed."""
    entries = timeline["scenes"]
    if len(entries) != len(storyboard_scenes):
        raise VoiceoverRemuxError(
            f"Zmieniła się liczba scen (wyrenderowano {len(entries)}, teraz {len(storyboard_scenes)}). "
            "Wykonaj pełny render."
        )
    if timeline.get("visual") != visual:
        raise VoiceoverRemuxError(
            "Ustawienia tytułu, napisów końcowych lub kadrowania zmieniły się od ostatniego renderu. "
            "Wykonaj pełny render."
        )
    structure_message = describe_structure_changes(entries, storyboard_scenes)
    if structure_message:
        raise VoiceoverRemuxError(structure_message)
    needs_window: list[int] = []
    spoken: list[dict[str, Any]] = []
    for index, (entry, scene) in enumerate(zip(entries, storyboard_scenes), start=1):
        if not is_spoken(scene):
            continue
        if entry.get("speech_max_s") is None or entry.get("speech_start_s") is None:
            needs_window.append(index)
            continue
        spoken.append({
            "index": index,
            "scene_order": entry["scene_order"],
            "caption": scene["caption"],
            "speech_max_s": float(entry["speech_max_s"]),
            "start_s": float(entry["speech_start_s"]),
        })
    if needs_window:
        raise VoiceoverRemuxError(
            f"{_numbers(needs_window)}: dodano podpis, dla którego w wyrenderowanym wideo nie ma miejsca "
            "na lektora. Wykonaj pełny render."
        )
    return spoken


def fit_clip_to_window(
    *, clip_duration_s: float, window_s: float,
) -> tuple[str, float]:
    """Decide how a narration clip fits its window: 'fits', 'speed', or 'too_long'.

    Returns (action, tempo factor). The factor is exact: the clip is sped up to end at the window.
    """
    if window_s <= 0:
        return "too_long", 1.0
    if clip_duration_s <= window_s + 1e-6:
        return "fits", 1.0
    if clip_duration_s <= window_s * ATEMPO_MAX_RATIO + 1e-9:
        return "speed", clip_duration_s / window_s
    return "too_long", clip_duration_s / window_s


def _atempo_clip(ffmpeg: str, source: Path, target: Path, factor: float, sample_rate: int) -> None:
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-i", str(source), "-filter:a", f"atempo={factor:.9f}",
        "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(target),
    ]
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise VoiceoverRemuxError("Nie udało się uruchomić FFmpeg do przyspieszenia lektora.") from exc
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        raise VoiceoverRemuxError("FFmpeg nie przyspieszył klipu lektora. Spróbuj ponownie lub wykonaj pełny render.")


def too_long_message(items: Iterable[tuple[int, float, float]]) -> str:
    """items: (scene number, new narration seconds, seconds available in the render)."""
    lines = []
    for index, clip_s, window_s in items:
        lines.append(
            f"Scena {index}: nowy lektor trwa {_seconds(clip_s)}, a w wyrenderowanym filmie ma miejsce "
            f"{_seconds(window_s)} (maks. z przyspieszeniem {_seconds(window_s * ATEMPO_MAX_RATIO)}) — "
            "skróć tekst, przyspiesz tempo głosu albo wykonaj pełny render."
        )
    return " ".join(lines)


def fit_voice_windows(
    spoken: list[dict[str, Any]],
    clips: dict[int, Any],
    *,
    ffmpeg: str,
    temp_dir: Path,
    sample_rate: int,
    run_atempo: Callable[..., None] | None = None,
) -> tuple[list[Any], list[int]]:
    """Place every narration clip in its scene window.

    All scenes are classified first, so a too-long narration fails before any FFmpeg work.
    Returns (windows, sped_up scene numbers). Clips that fit keep their original file.
    """
    from .render_voiceover import SpeechWindow

    run_atempo = run_atempo or _atempo_clip
    decisions: list[tuple[dict[str, Any], Any, str, float]] = []
    too_long: list[tuple[int, float, float]] = []
    for item in spoken:
        clip = clips[item["scene_order"]]
        action, factor = fit_clip_to_window(clip_duration_s=float(clip.duration_s), window_s=item["speech_max_s"])
        if action == "too_long":
            too_long.append((item["index"], float(clip.duration_s), float(item["speech_max_s"])))
        else:
            decisions.append((item, clip, action, factor))
    if too_long:
        raise VoiceoverRemuxError(too_long_message(too_long))

    windows: list[Any] = []
    sped_up: list[int] = []
    for item, clip, action, factor in decisions:
        clip_path = Path(clip.path)
        used_s = float(clip.duration_s)
        if action == "speed":
            clip_path = temp_dir / f"voice-{item['scene_order']:04d}.wav"
            run_atempo(ffmpeg, Path(clip.path), clip_path, factor, sample_rate)
            used_s = float(clip.duration_s) / factor
            sped_up.append(item["index"])
        windows.append(SpeechWindow(
            item["scene_order"], item["start_s"], item["start_s"] + used_s, clip_path,
            max_end_s=item["start_s"] + item["speech_max_s"],
        ))
    return windows, sped_up


def plan_for_remux(timeline: dict[str, Any], source_root: Path, resolve: Callable[[Path, Any], Path]) -> SimpleNamespace:
    """Rebuild just enough of the render plan (scene segments) to extract video audio."""
    fps = int(timeline["fps"])
    segments: list[TimelineSegment] = []
    for entry in timeline["scenes"]:
        image_path = None
        if entry["scene_type"] == "video":
            image_path = resolve(source_root, entry["relative_path"])
        scene = RenderScene(
            scene_order=entry["scene_order"],
            photo_id=entry.get("media_id"),
            caption="",
            duration_s=entry["duration_frames"] / fps,
            image_path=image_path,
            relative_path=entry["relative_path"],
            image_width=0,
            image_height=0,
            scene_type=entry["scene_type"],
            clip_start_s=float(entry["clip_start_s"]),
            clip_end_s=float(entry["clip_end_s"]),
            video_audio=entry["video_audio_mode"],
            has_audio=bool(entry["has_audio"]),
        )
        segments.append(TimelineSegment(
            label=f"scene-{entry['scene_order']}", kind="scene",
            start_frame=int(entry["start_frame"]), duration_frames=int(entry["duration_frames"]),
            input_frames=int(entry["duration_frames"]), scene=scene,
        ))
    return SimpleNamespace(
        segments=segments,
        profile=SimpleNamespace(fps=fps),
        total_frames=int(timeline["total_frames"]),
        duration_s=float(timeline["total_duration_s"]),
    )


def remux_voiceover_audio(
    *,
    project_dir: Path,
    output_file: Path,
    profile_name: str,
    config_path: str | os.PathLike[str] | None,
    tts_config_path: str | os.PathLike[str] | None,
    music_path: str | None,
    include_intro: bool,
    include_credits: bool,
    include_outro: bool,
    progress_callback: Callable[[int, int, str], None] | None = None,
    output_stream: TextIO | None = None,
    tts_backend: Any | None = None,
) -> dict[str, Any]:
    """Replace only the narration (and mix) of an existing voiceover MP4, copying its video."""
    from .render import (
        _execute_ffmpeg, _load_audio_tracks, _prepare_voiceover_clips, _require_binaries,
        _resolve_original_path, load_render_config,
    )
    from .render_voiceover import (
        SpeechWindow, build_duck_envelope, build_video_audio_track, build_voiceover_mux_command,
        compose_voiceover_track, default_duck_merge_gap_s,
    )
    from .tts import is_spoken_scene, load_tts_config, project_cache_dir

    stream = output_stream or io.StringIO()
    ffmpeg, ffprobe = _require_binaries()
    timeline = read_timeline(output_file)
    if timeline.get("profile") != profile_name:
        raise VoiceoverRemuxError("Oś czasu dotyczy innego profilu jakości. Wybierz profil, którego film jest zapisany.")

    config, profiles, _config_dir = load_render_config(config_path, tts_config_path=tts_config_path)
    if config.narration_mode != "voiceover":
        raise VoiceoverRemuxError("Projekt jest ustawiony na napisy. Przełącz tryb na lektora i wykonaj pełny render.")
    render_profile = profiles[profile_name]
    settings = effective_render_settings(
        project_dir, config_path, config,
        include_intro=include_intro, include_credits=include_credits, include_outro=include_outro,
    )
    config = settings.config
    source_root = settings.source_root
    spoken = check_structure(
        timeline, settings.storyboard_scenes, settings.visual, is_spoken=is_spoken_scene,
    )

    tts_config = load_tts_config(tts_config_path or config_path)
    cache_dir = project_cache_dir(project_dir)
    clips: dict[int, Any] = {}
    if spoken:
        clips = _prepare_voiceover_clips(
            [SimpleNamespace(scene_order=item["scene_order"], caption=item["caption"]) for item in spoken],
            tts_config=tts_config,
            cache_dir=cache_dir,
            voice_id=config.voice_id,
            voice_speed=config.voice_speed,
            backend=tts_backend,
            ffmpeg=ffmpeg,
            output_stream=stream,
            progress_callback=progress_callback,
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="photo-inventory-remux-"))
    mux_output: Path | None = None
    try:
        voice_windows, sped_up = fit_voice_windows(
            spoken, clips, ffmpeg=ffmpeg, temp_dir=temp_dir, sample_rate=tts_config.sample_rate,
        )
        plan = plan_for_remux(timeline, source_root, _resolve_original_path)
        attach_storyboard_comments(plan, settings.storyboard_scenes)
        fps = plan.profile.fps
        comment_scenes = [
            segment.scene for segment in plan.segments
            if segment.kind == "scene" and segment.scene is not None and segment.scene.comments
        ]
        comment_clips: dict[tuple[int, int], Any] = {}
        if comment_scenes:
            from .render import _comment_speech_jobs
            comment_clips = _prepare_voiceover_clips(
                _comment_speech_jobs(comment_scenes),
                tts_config=tts_config,
                cache_dir=cache_dir,
                voice_id=config.voice_id,
                voice_speed=config.voice_speed,
                backend=tts_backend,
                ffmpeg=ffmpeg,
                output_stream=stream,
                progress_callback=progress_callback,
            )
        from .render import _comment_speech_slots
        from .video_comments import place_comment_speech
        comment_windows = place_comment_speech(
            _comment_speech_slots(plan), comment_clips,
            ffmpeg=ffmpeg, temp_dir=temp_dir, sample_rate=tts_config.sample_rate,
        ) if comment_clips else []
        speech_windows = [*voice_windows, *comment_windows]
        voice_track = None
        if speech_windows:
            voice_track = temp_dir / "voiceover_track.wav"
            compose_voiceover_track(
                {window.scene_order: window.clip_path for window in voice_windows},
                speech_windows,
                duration_s=plan.duration_s,
                output_path=voice_track,
                sample_rate=tts_config.sample_rate,
            )
        video_audio_track = build_video_audio_track(ffmpeg, plan, config, temp_dir / "video_audio_track.wav")
        video_windows = [
            SpeechWindow(
                segment.scene.scene_order,
                segment.start_frame / fps,
                (segment.start_frame + segment.duration_frames) / fps,
                Path(),
            )
            for segment in plan.segments
            if segment.kind == "scene" and segment.scene is not None
            and segment.scene.scene_type == "video" and segment.scene.video_audio == "on" and segment.scene.has_audio
        ]
        music = _load_audio_tracks(music_path, ffprobe, config.music_crossfade_s) if music_path else None
        duck_expression = ""
        if speech_windows and music is not None:
            duck_expression = build_duck_envelope(
                speech_windows,
                duck_level=tts_config.duck_level,
                fade_down_s=tts_config.duck_fade_down_s,
                fade_up_s=tts_config.duck_fade_up_s,
                merge_gap_s=(
                    tts_config.duck_merge_gap_s if tts_config.duck_merge_gap_s is not None
                    else default_duck_merge_gap_s(
                        lead_in_s=tts_config.lead_in_s,
                        tail_margin_s=tts_config.tail_margin_s,
                        transition_s=config.transition_s,
                    )
                ),
            )
        video_duck_expression = ""
        if music is not None and video_audio_track is not None and video_windows:
            video_duck_expression = build_duck_envelope(
                video_windows,
                duck_level=config.video_audio_duck_level,
                fade_down_s=config.video_audio_duck_fade_down_s,
                fade_up_s=config.video_audio_duck_fade_up_s,
                merge_gap_s=0.0,
            )
        video_audio_speech_duck = ""
        if speech_windows and video_audio_track is not None:
            video_audio_speech_duck = build_duck_envelope(
                speech_windows,
                duck_level=config.video_audio_duck_level,
                fade_down_s=config.video_audio_duck_fade_down_s,
                fade_up_s=config.video_audio_duck_fade_up_s,
                merge_gap_s=0.0,
            )
        if voice_track is None and music is None and video_audio_track is None:
            raise VoiceoverRemuxError("Brak ścieżek audio do złożenia (lektor, muzyka ani dźwięk z klipów są puste).")

        descriptor, mux_name = tempfile.mkstemp(prefix=f".{output_file.stem}.remux-", suffix=".mp4", dir=output_file.parent)
        os.close(descriptor)
        mux_output = Path(mux_name)
        mux_output.unlink(missing_ok=True)
        command, _graph = build_voiceover_mux_command(
            ffmpeg, output_file, mux_output, temp_dir / "remux-filter-complex.txt",
            voiceover_path=voice_track,
            music=music,
            config=config,
            duration_s=plan.duration_s,
            audio_bitrate=render_profile.audio_bitrate,
            duck_expression=duck_expression,
            video_audio_path=video_audio_track,
            video_duck_expression=video_duck_expression,
            video_audio_speech_duck_expression=video_audio_speech_duck,
        )
        # `-c:v copy` in the mux command: the picture stream is copied, never re-encoded.
        if "copy" not in command:
            raise VoiceoverRemuxError("Wewnętrzny błąd: polecenie remuksu nie kopiuje obrazu.")
        if progress_callback:
            progress_callback(0, 1, "Podmieniam lektora w gotowym filmie…")
        _execute_ffmpeg(command, stage="Podmiana lektora (bez renderu wideo)", progress_callback=None)
        if not mux_output.is_file() or mux_output.stat().st_size == 0:
            raise VoiceoverRemuxError("FFmpeg nie utworzył pliku MP4 z nowym lektorem.")
        try:
            os.replace(mux_output, output_file)
        except PermissionError as exc:
            raise VoiceoverRemuxError(
                f"Nie można zastąpić pliku MP4 {output_file.name}; zamknij go w odtwarzaczu i spróbuj ponownie."
            ) from exc
        mux_output = None
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if mux_output is not None:
            mux_output.unlink(missing_ok=True)

    # Refresh the timeline so the next remux compares against the new file and voice.
    stat = output_file.stat()
    timeline["video_size"] = stat.st_size
    timeline["video_mtime_ns"] = stat.st_mtime_ns
    timeline["remuxed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for entry in timeline["scenes"]:
        if entry.get("scene_type") == "video":
            entry["comments"] = _comment_entries(speech_windows, entry["scene_order"])
    timeline["voice"] = {"voice_id": config.voice_id, "voice_speed": config.voice_speed}
    timeline["audio"] = audio_settings(config, music_path)
    write_timeline_atomic(output_file, timeline)
    return {
        "voice_id": config.voice_id,
        "voice_speed": config.voice_speed,
        "clip_count": len(speech_windows),
        "comment_count": len(comment_windows),
        "cached_count": sum(1 for clip in clips.values() if getattr(clip, "cached", False)),
        "generated_count": sum(1 for clip in clips.values() if getattr(clip, "generated", False)),
        "sped_up_scenes": sped_up,
        "sped_up_count": len(sped_up),
        "output_name": output_file.name,
        "size_mb": round(stat.st_size / (1024 * 1024), 1),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


@dataclass(frozen=True)
class RenderSettings:
    config: Any
    storyboard_scenes: list[dict[str, Any]]
    source_root: Path
    title: str
    subtitle: str | None
    year: str | None
    visual: dict[str, Any]


def effective_render_settings(
    project_dir: Path,
    config_path: str | os.PathLike[str] | None,
    config: Any,
    *,
    include_intro: bool,
    include_credits: bool,
    include_outro: bool,
) -> RenderSettings:
    """The exact settings a render of this project would use, shared by render and remux."""
    from .render import _load_project, _pace_transition_seconds, _safe_project_id, _title_metadata, load_credits

    config = replace(config, include_intro=include_intro, include_credits=include_credits, include_outro=include_outro)
    _photos, storyboard_scenes, source_root, title = _load_project(_safe_project_id(project_dir.name), project_dir)
    pace_transition = _pace_transition_seconds(project_dir / "storyboard.json", config_path)
    if pace_transition is not None:
        config = replace(config, transition_s=pace_transition)
    credits = load_credits(project_dir / "credits.yaml" if config.include_credits else None, config)
    subtitle, year = _title_metadata(config, credits)
    visual = visual_fingerprint(config, title=title, subtitle=subtitle, year=year)
    return RenderSettings(config, storyboard_scenes, source_root, title, subtitle, year, visual)


def remux_status(
    *,
    project_dir: Path,
    output_file: Path,
    profile_name: str,
    config_path: str | os.PathLike[str] | None,
    config: Any,
    include_intro: bool,
    include_credits: bool,
    include_outro: bool,
    narration_mode: str,
) -> tuple[bool, str]:
    """Cheap readiness check for the UI: (ready, reason). Never calls TTS or FFmpeg."""
    from .tts import is_spoken_scene

    if narration_mode != "voiceover":
        return False, f"{NOT_REMUXABLE_HINT}: projekt jest ustawiony na napisy. Przełącz na lektora i wykonaj pełny render."
    if not output_file.is_file() or output_file.is_symlink():
        return False, f"{NOT_REMUXABLE_HINT}: najpierw wygeneruj film w tym profilu."
    try:
        timeline = read_timeline(output_file)
        if timeline.get("profile") != profile_name:
            raise VoiceoverRemuxError("Oś czasu dotyczy innego profilu. Wykonaj pełny render.")
        settings = effective_render_settings(
            project_dir, config_path, config,
            include_intro=include_intro, include_credits=include_credits, include_outro=include_outro,
        )
        check_structure(timeline, settings.storyboard_scenes, settings.visual, is_spoken=is_spoken_scene)
    except VoiceoverRemuxError as exc:
        return False, f"{NOT_REMUXABLE_HINT}: {exc}"
    return True, ""
