"""Voiceover timing, exact-length PCM assembly, and one-pass FFmpeg audio mux."""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
import wave
from array import array
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class SpeechWindow:
    scene_order: int
    start_s: float
    end_s: float
    clip_path: Path
    # Latest moment the narration may end: the next scene's outgoing transition minus the
    # tail margin. Stored in the render timeline so a faster voice can be remuxed in place.
    max_end_s: float | None = None
    # "narration" windows look their clip up by scene_order; "comment" windows (Stage 4B) carry
    # their own clip_path because a video scene can have several comments.
    kind: str = "narration"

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

    def lead_for_scene(scene_index: int, incoming_s: float) -> float:
        previous = adjusted[scene_index - 1] if scene_index > 0 else None
        if (
            previous is not None
            and getattr(previous, "scene_type", "photo") == "video"
            and getattr(previous, "video_audio", "muted") == "on"
            and bool(getattr(previous, "has_audio", False))
        ):
            return incoming_s + lead_in_s
        return max(lead_in_s, incoming_s * 0.5)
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
        for scene_index, scene in enumerate(adjusted):
            if getattr(scene, "scene_type", "photo") != "photo":
                continue
            speech_s = speech_durations.get(scene.scene_order)
            if speech_s is None:
                continue
            segment = segments[scene.scene_order]
            incoming = transition_by_before.get(segment.label)
            outgoing = transition_by_after.get(segment.label)
            incoming_s = incoming.duration_frames / fps if incoming else 0.0
            scene_start = segment.start_frame / fps
            speech_start = scene_start + lead_for_scene(scene_index, incoming_s)
            speech_end = speech_start + speech_s
            outgoing_start = (outgoing.offset_frame / fps) if outgoing else (segment.start_frame + segment.duration_frames) / fps
            required_end = speech_end + tail_margin_s
            if required_end > outgoing_start + 1e-9:
                required_scene_s = max(0.0, lead_for_scene(scene_index, incoming_s) + speech_s + tail_margin_s)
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
        for scene_index, scene in enumerate(adjusted):
            if getattr(scene, "scene_type", "photo") != "photo":
                continue
            speech_s = speech_durations.get(scene.scene_order)
            if speech_s is None:
                continue
            segment = segments[scene.scene_order]
            incoming = transition_by_before.get(segment.label)
            outgoing = transition_by_after.get(segment.label)
            incoming_s = incoming.duration_frames / fps if incoming else 0.0
            scene_index = next(i for i, candidate in enumerate(adjusted) if candidate.scene_order == scene.scene_order)
            start_s = segment.start_frame / fps + lead_for_scene(scene_index, incoming_s)
            end_s = start_s + speech_s
            outgoing_start = outgoing.offset_frame / fps if outgoing else plan.duration_s
            if end_s + tail_margin_s > outgoing_start + 1e-8:
                raise RenderError(f"Nie udało się zsynchronizować lektora w scenie {scene.scene_order}.")
            windows.append(SpeechWindow(
                scene.scene_order, start_s, end_s, Path(), max_end_s=outgoing_start - tail_margin_s,
            ))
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
        clip_path = Path(window.clip_path) if window.kind == "comment" else Path(clips_by_scene[window.scene_order])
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


def default_duck_merge_gap_s(
    *, lead_in_s: float, tail_margin_s: float, transition_s: float, safety_margin_s: float = 0.20,
) -> float:
    """Cover the actual between-utterance gap while leaving longer pauses un-ducked."""
    values = (lead_in_s, tail_margin_s, transition_s, safety_margin_s)
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Nieprawidłowe czasy do wyliczenia odstępu duckingu.")
    return tail_margin_s + max(lead_in_s, transition_s / 2) + safety_margin_s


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


def normalize_video_audio_samples(
    samples: array,
    *,
    target_rms_dbfs: float,
    max_gain_db: float,
    peak_ceiling_dbfs: float,
    min_active_rms_dbfs: float,
) -> tuple[array, float]:
    """Normalize interleaved signed-16 stereo samples to float32 with safe gain limits."""
    if samples.typecode != "h" or len(samples) % 2:
        raise ValueError("Próbki wejściowe muszą być przeplatanym stereo PCM16.")
    if not samples:
        return array("f"), 1.0
    peak = max(abs(value) for value in samples)
    rms = math.sqrt(sum(value * value for value in samples) / len(samples))
    rms_dbfs = 20 * math.log10(max(rms / 32768.0, 1e-12))
    peak_dbfs = 20 * math.log10(max(peak / 32768.0, 1e-12))
    if rms_dbfs < min_active_rms_dbfs:
        gain_db = min(0.0, peak_ceiling_dbfs - peak_dbfs)
    else:
        gain_db = min(target_rms_dbfs - rms_dbfs, max_gain_db, peak_ceiling_dbfs - peak_dbfs)
    gain = 10 ** (gain_db / 20)
    normalized = array("f", (max(-1.0, min(1.0, sample / 32768.0 * gain)) for sample in samples))
    return normalized, gain


def _write_float32_stereo_wav(path: Path, samples: array, *, sample_rate: int = 48_000) -> None:
    """Write IEEE float32 PCM WAV (format tag 3), independent of wave-module quirks."""
    if samples.typecode != "f" or samples.itemsize != 4 or len(samples) % 2:
        raise ValueError("Wyjście audio musi zawierać parzystą liczbę próbek float32 stereo.")
    if sys.byteorder != "little":
        samples = array("f", samples)
        samples.byteswap()
    payload = samples.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 2, sample_rate, sample_rate * 8, 8, 32)
    fact = struct.pack("<I", len(samples) // 2)
    riff_size = 4 + 8 + len(fmt) + 8 + len(fact) + 8 + len(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        output.write(b"RIFF")
        output.write(struct.pack("<I", riff_size))
        output.write(b"WAVEfmt ")
        output.write(struct.pack("<I", len(fmt)))
        output.write(fmt)
        output.write(b"fact")
        output.write(struct.pack("<I", len(fact)))
        output.write(fact)
        output.write(b"data")
        output.write(struct.pack("<I", len(payload)))
        output.write(payload)


def build_video_audio_track(
    ffmpeg: str,
    plan: Any,
    config: Any,
    output_path: str | os.PathLike[str],
    *,
    runner: Any | None = None,
) -> Path | None:
    """Extract, normalize, align and sum all enabled video-audio excerpts into float32 WAV."""
    from .render import RenderError

    active_segments = [
        segment for segment in plan.segments
        if segment.kind == "scene" and segment.scene is not None
        and segment.scene.scene_type == "video" and segment.scene.video_audio == "on"
        and segment.scene.has_audio
    ]
    if not active_segments:
        return None
    run = runner or subprocess.run
    target = Path(output_path)
    total_audio_frames = round(plan.total_frames * 48_000 / plan.profile.fps)
    mix = array("f", [0.0]) * (total_audio_frames * 2)
    temp_paths: list[Path] = []
    try:
        for index, segment in enumerate(active_segments):
            scene = segment.scene
            assert scene is not None and scene.image_path is not None
            duration_s = scene.duration_s
            fade_s = min(config.video_audio_fade_s, duration_s / 3)
            extracted = target.parent / f"video-audio-extract-{index:04d}.wav"
            temp_paths.append(extracted)
            command = [
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-ss", f"{scene.clip_start_s:.9f}", "-i", str(scene.image_path),
                "-t", f"{duration_s:.9f}", "-vn",
            ]
            fades = []
            if fade_s > 0:
                fades.extend([
                    f"afade=t=in:st=0:d={fade_s:.9f}",
                    f"afade=t=out:st={max(0.0, duration_s-fade_s):.9f}:d={fade_s:.9f}",
                ])
            if fades:
                command.extend(["-af", ",".join(fades)])
            command.extend([
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", "-y", str(extracted),
            ])
            result = run(command, check=False, capture_output=True)
            if getattr(result, "returncode", 0) != 0:
                stderr = getattr(result, "stderr", b"")
                detail = stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr)
                raise RenderError(f"Nie udało się wyodrębnić audio z klipu {scene.relative_path}: {detail[-800:]}")
            try:
                with wave.open(str(extracted), "rb") as source:
                    if (source.getcomptype() != "NONE" or source.getsampwidth() != 2
                            or source.getnchannels() != 2 or source.getframerate() != 48_000):
                        raise ValueError("oczekiwano stereo PCM16 48 kHz")
                    raw = source.readframes(source.getnframes())
            except (OSError, EOFError, wave.Error, ValueError) as exc:
                raise RenderError(f"Nieprawidłowe tymczasowe audio z klipu {scene.relative_path}.") from exc
            samples = array("h")
            samples.frombytes(raw)
            if sys.byteorder != "little":
                samples.byteswap()
            normalized, _gain = normalize_video_audio_samples(
                samples,
                target_rms_dbfs=config.video_audio_target_rms_dbfs,
                max_gain_db=config.video_audio_max_gain_db,
                peak_ceiling_dbfs=config.video_audio_peak_ceiling_dbfs,
                min_active_rms_dbfs=config.video_audio_min_active_rms_dbfs,
            )
            start_audio_frame = round(segment.start_frame * 48_000 / plan.profile.fps)
            destination = start_audio_frame * 2
            count = min(len(normalized), len(mix) - destination)
            if count <= 0:
                continue
            for sample_index in range(count):
                mix[destination + sample_index] += normalized[sample_index]
        _write_float32_stereo_wav(target, mix, sample_rate=48_000)
        return target
    finally:
        for path in temp_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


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
    video_audio_path: Path | None = None,
    video_duck_expression: str = "",
    video_audio_speech_duck_expression: str = "",
) -> tuple[list[str], str]:
    """Mux 0–3 final audio sources through one limiter and preserve xfade audio overlap."""
    command = [ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(video_path)]
    input_index = 1
    voice_index: int | None = None
    video_audio_index: int | None = None
    if voiceover_path is not None:
        voice_index = input_index
        command.extend(["-i", str(voiceover_path)])
        input_index += 1
    if video_audio_path is not None:
        video_audio_index = input_index
        command.extend(["-i", str(video_audio_path)])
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
    active_labels: list[str] = []
    if voice_index is not None:
        graph.append(
            f"[{voice_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,apad,atrim=duration={duration_s:.9f}[voice]"
        )
        active_labels.append("voice")
    if video_audio_index is not None:
        graph.append(
            f"[{video_audio_index}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,volume={config.video_audio_volume:.6f},apad,"
            f"atrim=duration={duration_s:.9f}[videoaudio]"
        )
        if video_audio_speech_duck_expression:
            # Narration and timed comments lower the clip's own sound, not only the music.
            graph.append(f"[videoaudio]volume='{video_audio_speech_duck_expression}':eval=frame[videoaudioduck]")
            active_labels.append("videoaudioduck")
        else:
            active_labels.append("videoaudio")

    music_label: str | None = None
    if music is not None and music_indexes:
        labels = []
        for index, input_id in enumerate(music_indexes):
            label = f"music{index}"
            graph.append(
                f"[{input_id}:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[{label}]"
            )
            labels.append(label)
        if len(labels) == 1:
            mixed_music = labels[0]
        elif music.crossfade_s > 0:
            mixed_music = labels[0]
            for index, next_label in enumerate(labels[1:], start=1):
                joined = f"musicjoin{index}"
                graph.append(
                    f"[{mixed_music}][{next_label}]acrossfade=d={music.crossfade_s:.6f}:c1=tri:c2=tri[{joined}]"
                )
                mixed_music = joined
        else:
            graph.append("".join(f"[{label}]" for label in labels) + f"concat=n={len(labels)}:v=0:a=1[musicconcat]")
            mixed_music = "musicconcat"
        if music.loops_for(duration_s) and len(labels) > 1:
            loop_samples = max(1, round(music.duration_s * 48_000))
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
            graph.append(f"[{music_label}]volume='{duck_expression}':eval=frame[musicduckvoice]")
            music_label = "musicduckvoice"
        if video_audio_index is not None and video_duck_expression:
            graph.append(f"[{music_label}]volume='{video_duck_expression}':eval=frame[musicduckvideo]")
            music_label = "musicduckvideo"
        active_labels.append(music_label)

    if active_labels:
        if len(active_labels) == 1:
            graph.append(f"[{active_labels[0]}]alimiter=limit=0.95:level=false[aout]")
        else:
            graph.append(
                "".join(f"[{label}]" for label in active_labels)
                + f"amix=inputs={len(active_labels)}:duration=first:dropout_transition=0:normalize=0[mixed]"
            )
            graph.append("[mixed]alimiter=limit=0.95:level=false[aout]")

    graph_text = ";\n".join(graph)
    filter_script.parent.mkdir(parents=True, exist_ok=True)
    filter_script.write_text(graph_text, encoding="utf-8", newline="\n")
    # File-backed option of current FFmpeg; `_execute_ffmpeg` falls back to the older name.
    command.extend(["-/filter_complex", str(filter_script), "-map", "0:v:0"])
    if active_labels:
        command.extend(["-map", "[aout]"])
    else:
        command.append("-an")
    command.extend([
        "-c:v", "copy", "-c:a", "aac", "-profile:a", "aac_low", "-b:a", audio_bitrate,
        "-ac", "2", "-ar", "48000", "-t", f"{duration_s:.9f}", "-movflags", "+faststart", "-y", str(output_path),
    ])
    return command, graph_text
