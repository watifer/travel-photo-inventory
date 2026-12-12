"""Voiceover timing, exact-length PCM assembly, and one-pass FFmpeg audio mux."""
from __future__ import annotations

import math
import os
import tempfile
import wave
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class SpeechWindow:
    scene_order: int
    start_s: float
    end_s: float
    clip_path: Path

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class SceneExtension:
    scene_order: int
    previous_s: float
    new_s: float
    speech_s: float


def fit_voiceover_timeline(
    scenes: list[Any],
    profile: Any,
    config: Any,
    *,
    credits_duration_s: float,
    credits_line_count: int,
    speech_durations: dict[int, float],
    lead_in_s: float,
    tail_margin_s: float,
) -> tuple[Any, list[Any], list[SpeechWindow], list[SceneExtension]]:
    """Rebuild the exact render timeline until every speech window fits its scene."""
    from .render import RenderError, _round_frames, build_timeline_plan

    fps = profile.fps
    transition_frames = _round_frames(config.transition_s, fps)
    adjusted = list(scenes)
    extensions: dict[int, SceneExtension] = {}
    for index, scene in enumerate(adjusted):
        if getattr(scene, "scene_type", "photo") == "title_card":
            continue
        if scene.scene_order in speech_durations:
            minimum = (transition_frames + 1) / fps
            if scene.duration_s < minimum:
                frames = max(transition_frames + 1, math.ceil(minimum * fps - 1e-10))
                adjusted[index] = replace(scene, duration_s=frames / fps)
                extensions[scene.scene_order] = SceneExtension(scene.scene_order, scene.duration_s, frames / fps, speech_durations[scene.scene_order])

    windows: list[SpeechWindow] = []
    for _attempt in range(len(adjusted) + 3):
        plan = build_timeline_plan(
            adjusted, profile, config,
            credits_duration_s=credits_duration_s,
            credits_line_count=credits_line_count,
        )
        segments = {segment.scene.scene_order: segment for segment in plan.segments if segment.kind == "scene" and segment.scene is not None}
        transition_by_before = {transition.before_label: transition for transition in plan.transitions}
        transition_by_after = {transition.after_label: transition for transition in plan.transitions}
        changed = False
        windows = []
        for scene in adjusted:
            if getattr(scene, "scene_type", "photo") == "title_card":
                continue
            speech_s = speech_durations.get(scene.scene_order)
            if speech_s is None:
                continue
            segment = segments[scene.scene_order]
            incoming = transition_by_before.get(segment.label)
            outgoing = transition_by_after.get(segment.label)
            incoming_s = incoming.duration_frames / fps if incoming else 0.0
            scene_start = segment.start_frame / fps
            speech_start = scene_start + max(lead_in_s, incoming_s * 0.5)
            speech_end = speech_start + speech_s
            outgoing_start = (outgoing.offset_frame / fps) if outgoing else (segment.start_frame + segment.duration_frames) / fps
            required_end = speech_end + tail_margin_s
            if required_end > outgoing_start + 1e-9:
                required_scene_s = max(0.0, max(lead_in_s, incoming_s * 0.5) + speech_s + tail_margin_s)
                required_frames = max(transition_frames + 1, math.ceil(required_scene_s * fps - 1e-10))
                if required_frames <= segment.duration_frames:
                    required_frames = segment.duration_frames + 1
                scene_index = next(i for i, candidate in enumerate(adjusted) if candidate.scene_order == scene.scene_order)
                previous_s = segment.duration_frames / fps
                new_s = required_frames / fps
                adjusted[scene_index] = replace(scene, duration_s=new_s)
                original = extensions.get(scene.scene_order)
                extensions[scene.scene_order] = SceneExtension(
                    scene.scene_order,
                    original.previous_s if original else previous_s,
                    new_s,
                    speech_s,
                )
                changed = True
        if changed:
            continue
        for scene in adjusted:
            if getattr(scene, "scene_type", "photo") == "title_card":
                continue
            speech_s = speech_durations.get(scene.scene_order)
            if speech_s is None:
                continue
            segment = segments[scene.scene_order]
            incoming = transition_by_before.get(segment.label)
            outgoing = transition_by_after.get(segment.label)
            incoming_s = incoming.duration_frames / fps if incoming else 0.0
            start_s = segment.start_frame / fps + max(lead_in_s, incoming_s * 0.5)
            end_s = start_s + speech_s
            outgoing_start = outgoing.offset_frame / fps if outgoing else plan.duration_s
            if end_s + tail_margin_s > outgoing_start + 1e-8:
                raise RenderError(f"Nie udało się zsynchronizować lektora w scenie {scene.scene_order}.")
            windows.append(SpeechWindow(scene.scene_order, start_s, end_s, Path()))
        return plan, adjusted, windows, list(extensions.values())
    raise RenderError("Nie udało się ustabilizować osi czasu lektora po wydłużeniu kadrów.")


def _read_pcm_mono(path: Path) -> tuple[list[int], int]:
    try:
        with wave.open(str(path), "rb") as source:
            if source.getcomptype() != "NONE" or source.getsampwidth() != 2 or source.getnframes() < 1 or source.getframerate() < 1:
                raise ValueError("unsupported WAV")
            channels, rate, frames = source.getnchannels(), source.getframerate(), source.getnframes()
            if channels not in (1, 2):
                raise ValueError("channels")
            raw = source.readframes(frames)
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        raise ValueError(f"Nieprawidłowy klip WAV: {path.name}.") from exc
    samples = [int.from_bytes(raw[i:i + 2], "little", signed=True) for i in range(0, len(raw), 2)]
    if channels == 2:
        samples = [(samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)]
    return samples, rate


def _resample_linear(samples: list[int], source_rate: int, target_rate: int) -> list[int]:
    if source_rate == target_rate:
        return samples
    if not samples:
        return []
    target_count = max(1, round(len(samples) * target_rate / source_rate))
    result = []
    for index in range(target_count):
        position = index * source_rate / target_rate
        left = min(len(samples) - 1, int(position))
        right = min(len(samples) - 1, left + 1)
        fraction = position - left
        result.append(max(-32768, min(32767, round(samples[left] * (1 - fraction) + samples[right] * fraction))))
    return result


def compose_voiceover_track(
    clips_by_scene: dict[int, str | os.PathLike[str]],
    windows: Iterable[SpeechWindow],
    *,
    duration_s: float,
    output_path: str | os.PathLike[str],
    sample_rate: int = 24_000,
) -> Path:
    """Write one mono signed-16 WAV with exactly round(duration * rate) samples."""
    target = Path(output_path)
    sample_count = max(1, round(duration_s * sample_rate))
    mix = [0] * sample_count
    for window in windows:
        clip_path = Path(clips_by_scene[window.scene_order])
        samples, rate = _read_pcm_mono(clip_path)
        samples = _resample_linear(samples, rate, sample_rate)
        offset = round(window.start_s * sample_rate)
        if offset >= sample_count:
            continue
        end = min(sample_count, offset + len(samples))
        for destination in range(offset, end):
            mix[destination] += samples[destination - offset]
    payload = bytearray()
    for sample in mix:
        payload.extend(max(-32768, min(32767, sample)).to_bytes(2, "little", signed=True))
    target.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(target), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(bytes(payload))
    return target


def merge_duck_windows(
    windows: Iterable[SpeechWindow], *, merge_gap_s: float, fade_down_s: float, fade_up_s: float,
) -> list[tuple[float, float]]:
    intervals = sorted((max(0.0, item.start_s), max(item.start_s, item.end_s)) for item in windows)
    if not intervals:
        return []
    threshold = max(merge_gap_s, fade_down_s + fade_up_s)
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        previous_start, previous_end = merged[-1]
        if start - previous_end < threshold:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def build_duck_envelope(
    windows: Iterable[SpeechWindow], *, duck_level: float, fade_down_s: float, fade_up_s: float,
    merge_gap_s: float = 1.0,
) -> str:
    """Create a flat FFmpeg volume expression with escaped commas."""
    if not 0.0 < duck_level <= 1.0 or fade_down_s <= 0 or fade_up_s <= 0:
        raise ValueError("Nieprawidłowe ustawienia duckingu.")
    merged = merge_duck_windows(windows, merge_gap_s=merge_gap_s, fade_down_s=fade_down_s, fade_up_s=fade_up_s)
    if not merged:
        return ""
    terms = []
    esc = r"\,"
    for start, end in merged:
        ramp_start = max(0.0, start - fade_down_s)
        ramp_end = end + fade_up_s
        up = f"clip((t-{ramp_start:.9f})/{fade_down_s:.9f}{esc}0{esc}1)"
        down = f"clip(({ramp_end:.9f}-t)/{fade_up_s:.9f}{esc}0{esc}1)"
        terms.append(f"clip(min({up}{esc}{down}){esc}0{esc}1)")
    return f"1-(1-{duck_level:.9f})*({'+'.join(terms)})"


def build_voiceover_mux_command(
    ffmpeg: str,
    video_path: Path,
    output_path: Path,
    filter_script: Path,
    *,
    voiceover_path: Path | None,
    music: Any | None,
    config: Any,
    duration_s: float,
    audio_bitrate: str,
    duck_expression: str = "",
) -> tuple[list[str], str]:
    """Mux one prebuilt narration track and optional music exactly once."""
    command = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(video_path)]
    input_index = 1
    voice_index: int | None = None
    if voiceover_path is not None:
        voice_index = input_index
        command.extend(["-i", str(voiceover_path)])
        input_index += 1
    music_indexes: list[int] = []
    if music is not None:
        for track in music.tracks:
            if len(music.tracks) == 1 and music.loops_for(duration_s):
                command.extend(["-stream_loop", "-1"])
            command.extend(["-i", str(track.path)])
            music_indexes.append(input_index)
            input_index += 1
    graph: list[str] = []
    if voice_index is not None:
        graph.append(
            f"[{voice_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,apad,atrim=duration={duration_s:.9f},alimiter=limit=0.891251:level=false[voice]"
        )
    if music is not None and music_indexes:
        labels = []
        for index, input_id in enumerate(music_indexes):
            label = f"music{index}"
            graph.append(f"[{input_id}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[{label}]")
            labels.append(label)
        if len(labels) == 1:
            mixed_music = labels[0]
        elif music.crossfade_s > 0:
            mixed_music = labels[0]
            for index, next_label in enumerate(labels[1:], start=1):
                joined = f"musicjoin{index}"
                graph.append(f"[{mixed_music}][{next_label}]acrossfade=d={music.crossfade_s:.6f}:c1=tri:c2=tri[{joined}]")
                mixed_music = joined
        else:
            graph.append("".join(f"[{label}]" for label in labels) + f"concat=n={len(labels)}:v=0:a=1[musicconcat]")
            mixed_music = "musicconcat"
        if music.loops_for(duration_s):
            if len(labels) > 1:
                loop_samples = max(1, round(music.duration_s * 48000))
                graph.append(f"[{mixed_music}]aloop=loop=-1:size={loop_samples}[musicloop]")
                mixed_music = "musicloop"
        fade_in = min(config.music_fade_in_s, duration_s)
        fade_out = min(config.music_fade_out_s, duration_s)
        fade_out_start = max(0.0, duration_s - fade_out)
        graph.append(
            f"[{mixed_music}]apad,atrim=duration={duration_s:.9f},asetpts=PTS-STARTPTS,"
            f"volume={config.music_volume:.6f},afade=t=in:st=0:d={fade_in:.6f},"
            f"afade=t=out:st={fade_out_start:.9f}:d={fade_out:.6f}[musicbase]"
        )
        music_label = "musicbase"
        if voice_index is not None and duck_expression:
            graph.append(f"[musicbase]volume='{duck_expression}':eval=frame[ducked]")
            music_label = "ducked"
        if voice_index is not None:
            graph.append(
                f"[voice][{music_label}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mixed]"
            )
            graph.append("[mixed]alimiter=limit=0.95:level=false[aout]")
        else:
            graph.append(f"[{music_label}]anull[aout]")
    elif voice_index is not None:
        graph.append("[voice]anull[aout]")
    else:
        raise ValueError("Brak ścieżek audio do miksowania.")

    graph_text = ";\n".join(graph)
    filter_script.parent.mkdir(parents=True, exist_ok=True)
    filter_script.write_text(graph_text, encoding="utf-8", newline="\n")
    command.extend([
        "-filter_complex_script", str(filter_script), "-map", "0:v:0", "-map", "[aout]",
        "-c:v", "copy", "-c:a", "aac", "-profile:a", "aac_low", "-b:a", audio_bitrate,
        "-ac", "2", "-ar", "48000", "-t", f"{duration_s:.9f}", "-movflags", "+faststart", "-y", str(output_path),
    ])
    return command, graph_text
