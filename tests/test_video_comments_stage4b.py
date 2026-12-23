"""Stage 4B: timed comments on video scenes (subtitles overlays and voiceover narration)."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from photo_inventory.render import (
    CreditsLayout,
    RenderConfig,
    RenderError,
    RenderPlan,
    RenderProfile,
    RenderScene,
    SegmentAsset,
    TimelineSegment,
    _comment_overlays,
    _comment_speech_slots,
    _execute_ffmpeg,
    build_ffmpeg_command,
)
from photo_inventory.render_voiceover import (
    SpeechWindow,
    build_duck_envelope,
    build_voiceover_mux_command,
    compose_voiceover_track,
)
from photo_inventory.video_comments import (
    MAX_COMMENT_CHARS,
    MAX_VIDEO_COMMENTS,
    active_comments,
    caption_window,
    comment_pairs,
    format_mmss_d,
    normalize_comments,
    place_comment_speech,
    speech_slots,
)
from photo_inventory.voiceover_remux import (
    ATEMPO_MAX_RATIO,
    _comment_entries,
    attach_storyboard_comments,
)

FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
)


class FakeBackend:
    """Stands in for the TTS provider; every call returns the same synthetic take."""

    def __init__(self, level: int = 500):
        self.calls: list[str] = []
        self.level = level

    def generate_audio(self, *, model: str, gemini_voice: str, text: str, style_prompt: str = ""):
        self.calls.append(text)
        samples = [0] * 1200 + [self.level] * 4800 + [0] * 1200
        payload = b"".join(int(value).to_bytes(2, "little", signed=True) for value in samples)
        return payload, "audio/L16;rate=24000"


def _font() -> Path | None:
    return next((path for path in FONT_CANDIDATES if path.is_file()), None)


def _stream_report(ffmpeg: str, path: Path) -> str:
    """ffmpeg's own stream listing and decode stats; needs no ffprobe."""
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path), "-map", "0", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    return result.stderr


def _decoded_frames(report: str) -> int:
    import re
    matches = re.findall(r"frame=\s*(\d+)", report)
    return int(matches[-1]) if matches else 0


class NormalizeCommentsTests(unittest.TestCase):
    def test_comments_are_trimmed_sorted_and_empty_rows_dropped(self):
        cleaned = normalize_comments([
            {"at_s": 4.25, "text": "  Później  "},
            {"at_s": 1.0, "text": "Wcześniej"},
            {"at_s": 2.0, "text": "   "},
        ])
        self.assertEqual(cleaned, [{"at_s": 1.0, "text": "Wcześniej"}, {"at_s": 4.25, "text": "Później"}])

    def test_none_means_no_comments(self):
        self.assertEqual(normalize_comments(None), [])

    def test_malformed_values_are_rejected_with_polish_messages(self):
        bad_inputs = [
            "nie lista",
            [{"at_s": True, "text": "x"}],
            [{"at_s": -0.5, "text": "x"}],
            [{"at_s": float("nan"), "text": "x"}],
            [{"at_s": 1.0, "text": 5}],
            [{"at_s": 1.0, "text": "x" * (MAX_COMMENT_CHARS + 1)}],
            [{"at_s": 1.0, "text": "x"}] * (MAX_VIDEO_COMMENTS + 1),
            ["tekst zamiast obiektu"],
        ]
        for raw in bad_inputs:
            with self.subTest(raw=str(raw)[:40]), self.assertRaises(ValueError):
                normalize_comments(raw)

    def test_collisions_are_allowed_so_the_ui_can_warn_instead_of_blocking(self):
        cleaned = normalize_comments([{"at_s": 1.0, "text": "A"}, {"at_s": 1.2, "text": "B"}])
        self.assertEqual(len(cleaned), 2)


class ClockAndWindowTests(unittest.TestCase):
    def test_mmss_d_format_matches_the_ui_notation(self):
        self.assertEqual(format_mmss_d(0), "00:00.0")
        self.assertEqual(format_mmss_d(12.34), "00:12.3")
        self.assertEqual(format_mmss_d(75.3), "01:15.3")
        self.assertEqual(format_mmss_d(-1), "00:00.0")

    def test_only_comments_inside_the_clip_are_active_and_numbered_stably(self):
        comments = comment_pairs(normalize_comments([
            {"at_s": 0.5, "text": "przed klipem"},
            {"at_s": 2.0, "text": "w klipie"},
            {"at_s": 6.0, "text": "po Do"},
        ]))
        active = active_comments(comments, 1.0, 5.0)
        self.assertEqual(active, [(2, 1.0, "w klipie")])

    def test_end_boundary_is_exclusive(self):
        comments = ((5.0, "dokładnie na Do"),)
        self.assertEqual(active_comments(comments, 1.0, 5.0), [])

    def test_subtitle_window_follows_reading_time_and_is_cut_before_the_next_comment(self):
        window = caption_window(1.0, 1.8, 10.0, "Długi tekst komentarza", chars_per_s=14.0, tail_s=2.0)
        self.assertEqual(window, (1.0, 1.8))

    def test_subtitle_window_never_passes_the_clip_end(self):
        window = caption_window(3.0, None, 4.0, "Krótko", chars_per_s=14.0, tail_s=2.0)
        self.assertEqual(window, (3.0, 4.0))

    def test_too_short_subtitle_window_is_skipped(self):
        self.assertIsNone(caption_window(3.95, None, 4.0, "x", chars_per_s=14.0, tail_s=2.0))


class SpeechSlotTests(unittest.TestCase):
    def test_slots_sit_on_the_render_timeline_and_end_at_the_next_comment_or_clip_end(self):
        comments = ((1.5, "Pierwszy"), (3.0, "Drugi"), (9.0, "Poza klipem"))
        slots = speech_slots(7, 10.0, 1.0, 5.0, comments)
        self.assertEqual([slot.key for slot in slots], [(7, 1), (7, 2)])
        self.assertAlmostEqual(slots[0].start_s, 10.5)
        self.assertAlmostEqual(slots[0].max_end_s, 12.0)  # next comment at clip 3.0 -> timeline 12.0
        self.assertAlmostEqual(slots[1].start_s, 12.0)
        self.assertAlmostEqual(slots[1].max_end_s, 14.0)  # clip end 5.0 -> timeline 14.0
        self.assertAlmostEqual(slots[1].at_s, 3.0)

    def test_comment_clip_within_its_slot_is_placed_untouched(self):
        slots = speech_slots(2, 0.0, 0.0, 6.0, ((1.0, "Krótko"),))
        clip = SimpleNamespace(path=Path("clip.wav"), duration_s=1.2)
        windows = place_comment_speech(slots, {slots[0].key: clip}, ffmpeg="ffmpeg", temp_dir=Path("."), sample_rate=24000)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0].kind, "comment")
        self.assertEqual(windows[0].clip_path, Path("clip.wav"))
        self.assertAlmostEqual(windows[0].start_s, 1.0)
        self.assertAlmostEqual(windows[0].end_s, 2.2)

    def test_comment_up_to_eighteen_percent_longer_is_sped_up_exactly(self):
        slots = speech_slots(2, 0.0, 0.0, 4.0, ((1.0, "Dłuższy"),))  # window = 3.0 s
        clip = SimpleNamespace(path=Path("clip.wav"), duration_s=3.3)
        calls = []

        def fake_atempo(ffmpeg, source, target, factor, sample_rate):
            calls.append((factor, target.name))
            target.write_bytes(b"x")

        with tempfile.TemporaryDirectory() as temporary:
            windows = place_comment_speech(
                slots, {slots[0].key: clip}, ffmpeg="ffmpeg", temp_dir=Path(temporary),
                sample_rate=24000, run_atempo=fake_atempo,
            )
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0][0], 1.1)
        self.assertAlmostEqual(windows[0].duration_s, 3.0, places=6)

    def test_too_long_comment_fails_before_any_ffmpeg_work_with_scene_and_timecode(self):
        # Clip starts at 10 s, so the comment at 12.3 s is 2.3 s into the scene: 4.0 - 2.3 = 1.7 s left.
        slots = speech_slots(3, 0.0, 10.0, 14.0, ((12.3, "To jest bardzo długi komentarz"),))
        clip = SimpleNamespace(path=Path("clip.wav"), duration_s=6.0)
        calls = []
        with self.assertRaises(RenderError) as raised:
            place_comment_speech(
                slots, {slots[0].key: clip}, ffmpeg="ffmpeg", temp_dir=Path("."), sample_rate=24000,
                run_atempo=lambda *args: calls.append(args),
            )
        self.assertEqual(calls, [])
        message = str(raised.exception)
        self.assertIn("Scena 3", message)
        self.assertIn("00:12.3", message)
        self.assertIn(f"{1.7 * ATEMPO_MAX_RATIO:.1f}", message)

    def test_plan_slots_skip_photos_and_comments_outside_the_clip(self):
        video = RenderScene(
            1, "900000000001", "", 4.0, Path("v.mp4"), "v.mp4", 320, 180,
            scene_type="video", clip_start_s=1.0, clip_end_s=5.0,
            comments=((0.5, "przed"), (2.0, "w środku")),
        )
        photo = RenderScene(2, "000000000002", "Zdjęcie", 3.0, Path("p.jpg"), "p.jpg", 10, 10)
        profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
        plan = SimpleNamespace(
            profile=profile,
            segments=(
                TimelineSegment("V", "scene", 0, 40, 40, video, 0),
                TimelineSegment("P", "scene", 40, 30, 30, photo, 1),
            ),
        )
        slots = _comment_speech_slots(plan)
        # The 0.5 s comment lies before the clip start, so the surviving one keeps its list number 2.
        self.assertEqual([slot.key for slot in slots], [(1, 2)])
        self.assertAlmostEqual(slots[0].start_s, 1.0)


class VoiceoverRemuxCommentTests(unittest.TestCase):
    def test_timeline_records_comment_positions_for_video_scenes_only(self):
        windows = [
            SpeechWindow(1, 2.0, 3.0, Path("a.wav"), max_end_s=4.0, kind="comment"),
            SpeechWindow(1, 0.5, 1.0, Path("b.wav"), max_end_s=3.0, kind="comment"),
            SpeechWindow(2, 5.0, 6.0, Path("n.wav"), max_end_s=7.0),
        ]
        entries = _comment_entries(windows, 1)
        self.assertEqual([entry["start_s"] for entry in entries], [0.5, 2.0])
        self.assertEqual(_comment_entries(windows, 2), [])

    def test_remux_plan_uses_the_current_storyboard_comments(self):
        video = RenderScene(
            1, "900000000001", "", 4.0, Path("v.mp4"), "v.mp4", 320, 180,
            scene_type="video", clip_start_s=1.0, clip_end_s=5.0, comments=(),
        )
        plan = SimpleNamespace(segments=(TimelineSegment("V", "scene", 0, 40, 40, video, 0),))
        storyboard = [{"scene_order": 1, "scene_type": "video", "comments": [{"at_s": 2.5, "text": "Nowy"}]}]
        attach_storyboard_comments(plan, storyboard)
        self.assertEqual(plan.segments[0].scene.comments, ((2.5, "Nowy"),))


class DuckingAndMuxTests(unittest.TestCase):
    def test_speech_envelope_is_built_from_comment_windows_too(self):
        expression = build_duck_envelope(
            [SpeechWindow(1, 2.0, 3.0, Path("c.wav"), kind="comment")],
            duck_level=0.3, fade_down_s=0.2, fade_up_s=0.2, merge_gap_s=0.0,
        )
        self.assertIn("clip(", expression)
        self.assertIn("1-(1-0.300000000)", expression)

    def test_mux_ducks_the_video_audio_track_under_speech(self):
        config = RenderConfig()
        command, graph = build_voiceover_mux_command(
            "ffmpeg", Path("v.mp4"), Path("out.mp4"), Path("graph.txt"),
            voiceover_path=Path("voice.wav"), music=None, config=config, duration_s=4.0,
            audio_bitrate="96k", video_audio_path=Path("clip.wav"),
            video_audio_speech_duck_expression="1-(1-0.3)*clip(t\\,0\\,1)",
        )
        self.assertIn("[videoaudio]volume=", graph)
        self.assertIn("[videoaudioduck]", graph)

    def test_mux_without_speech_keeps_video_audio_unducked(self):
        config = RenderConfig()
        _command, graph = build_voiceover_mux_command(
            "ffmpeg", Path("v.mp4"), Path("out.mp4"), Path("graph.txt"),
            voiceover_path=None, music=None, config=config, duration_s=4.0,
            audio_bitrate="96k", video_audio_path=Path("clip.wav"),
        )
        self.assertNotIn("videoaudioduck", graph)

    def test_compose_places_comment_clip_from_its_own_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            clip = Path(temporary) / "comment.wav"
            _write_wav(clip, 0.5, 24000)
            track = compose_voiceover_track(
                {}, [SpeechWindow(9, 0.25, 0.75, clip, kind="comment")],
                duration_s=1.0, output_path=Path(temporary) / "track.wav", sample_rate=24000,
            )
            self.assertTrue(track.is_file())


def _write_wav(path: Path, seconds: float, rate: int) -> None:
    import wave
    frames = bytearray()
    for _ in range(round(seconds * rate)):
        frames.extend((1000).to_bytes(2, "little", signed=True))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))


class FfmpegCommentIntegrationTests(unittest.TestCase):
    """Real FFmpeg: comment PNGs are overlaid on the clip; the picture length stays the same."""

    def test_subtitle_comments_overlay_a_video_clip_without_lengthening_it(self):
        ffmpeg = shutil.which("ffmpeg")
        font = _font()
        if not ffmpeg or font is None:
            self.skipTest("FFmpeg and a TrueType font are required for this integration test")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "clip.mp4"
            generated = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=6",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(source),
            ], capture_output=True, text=True)
            if generated.returncode:
                self.skipTest(f"Local FFmpeg cannot create the test clip: {generated.stderr[-300:]}")
            profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
            scene = RenderScene(
                1, "900000000001", "", 4.0, source, source.name, 320, 180,
                scene_type="video", clip_start_s=1.0, clip_end_s=5.0,
                comments=((1.5, "Pierwszy komentarz"), (3.2, "Drugi komentarz")),
            )
            config = RenderConfig(threads=1, portrait_background="black", font_path=str(font))
            overlays = _comment_overlays(scene, 1, config, 320, 180, font, root)
            self.assertEqual(len(overlays), 2)
            plan = RenderPlan(
                profile, (TimelineSegment("VIDEO", "scene", 0, 40, 40, scene, 0),),
                (), 0, 40, 0, 1,
            )
            output, script = root / "render.mp4", root / "filter.txt"
            command, graph = build_ffmpeg_command(
                ffmpeg, output, script, plan,
                [SegmentAsset(source, is_video=True, overlays=overlays)],
                music=None, config=config, credits_layout=CreditsLayout((), (), 1, 0),
            )
            self.assertEqual(graph.count("overlay=x=0:y=0:format=auto"), 2)
            self.assertIn("fade=t=in:st=0.500000", graph)
            _execute_ffmpeg(command, stage="offline comment overlay test")
            self.assertEqual(_decoded_frames(_stream_report(ffmpeg, output)), 40)

    def test_voiceover_mux_with_comment_speech_ducks_the_clip_sound(self):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg is required for this offline integration test")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            picture = root / "picture.mp4"
            generated = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=navy:s=160x90:r=10:d=4",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", "-y", str(picture),
            ], capture_output=True, text=True)
            if generated.returncode:
                self.skipTest("Local FFmpeg cannot create the test picture")
            clip_audio = root / "clip.wav"
            _write_wav(clip_audio, 4.0, 48000)
            comment_audio = root / "comment.wav"
            _write_wav(comment_audio, 1.0, 24000)
            windows = [SpeechWindow(1, 1.0, 2.0, comment_audio, kind="comment", max_end_s=2.5)]
            voice = compose_voiceover_track({}, windows, duration_s=4.0, output_path=root / "voice.wav", sample_rate=24000)
            expression = build_duck_envelope(
                windows, duck_level=0.3, fade_down_s=0.1, fade_up_s=0.1, merge_gap_s=0.0,
            )
            output = root / "mixed.mp4"
            command, _graph = build_voiceover_mux_command(
                ffmpeg, picture, output, root / "graph.txt",
                voiceover_path=voice, music=None, config=RenderConfig(), duration_s=4.0,
                audio_bitrate="96k", video_audio_path=clip_audio,
                video_audio_speech_duck_expression=expression,
            )
            _execute_ffmpeg(command, stage="offline comment ducking test")
            self.assertIn("Audio:", _stream_report(ffmpeg, output))


if __name__ == "__main__":
    unittest.main()


class VoiceoverCommentEndToEndTests(unittest.TestCase):
    """Real FFmpeg: a full render with comments, then a quick voice swap that copies the picture."""

    def _project(self, root: Path, *, mode: str) -> tuple[Path, Path, Path]:
        from PIL import Image
        from photo_inventory.render import MANIFEST_SCHEMA, STORYBOARD_SCHEMA

        source = root / "originals"
        # The project folder name must match manifest `project_id` (remux checks it).
        project = root / "comments"
        source.mkdir()
        project.mkdir()
        Image.new("RGB", (320, 180), (200, 90, 40)).save(source / "photo.jpg", format="JPEG")
        ffmpeg = shutil.which("ffmpeg")
        generated = subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", "-y", str(source / "clip.mp4"),
        ], capture_output=True, text=True)
        if generated.returncode:
            self.skipTest(f"Local FFmpeg cannot create the test clip: {generated.stderr[-300:]}")
        (project / "manifest.json").write_text(json.dumps({
            "schema_version": MANIFEST_SCHEMA,
            "project_id": "comments",
            "source_root": str(source),
            "photos": [
                {"photo_id": "000000000001", "relative_path": "photo.jpg", "media_type": "photo"},
                {
                    "photo_id": "900000000001", "relative_path": "clip.mp4", "media_type": "video",
                    "duration_s": 6.0, "has_audio": True, "width": 320, "height": 180,
                },
            ],
        }), encoding="utf-8")
        storyboard = project / "storyboard.json"
        storyboard.write_text(json.dumps({
            "schema_version": STORYBOARD_SCHEMA,
            "title": "Komentarze",
            "scenes": [
                {"scene_order": 1, "scene_type": "photo", "photo_id": "000000000001",
                 "caption": "Zdjęcie z podpisem.", "duration_s": 3.0, "uncertain": False, "facts_used": []},
                {"scene_order": 2, "scene_type": "video", "photo_id": "900000000001", "caption": "",
                 "clip_start_s": 1.0, "clip_end_s": 5.0, "duration_s": 4.0, "video_audio": "on",
                 "comments": [{"at_s": 1.5, "text": "Pierwszy komentarz."},
                              {"at_s": 3.2, "text": "Drugi komentarz."}],
                 "uncertain": False, "facts_used": []},
            ],
        }), encoding="utf-8")
        config = root / "config.yaml"
        config.write_text(
            f"render:\n  narration_mode: {mode}\n  voice_id: bodi\n  voice_speed: normal\n"
            "  include_intro: false\n  include_credits: false\n  include_outro: false\n"
            "  transition_s: 0.2\n  intro_duration_s: 1\n  outro_duration_s: 1\n"
            "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 10\n"
            "      preset: ultrafast\n      crf: 35\n      audio_bitrate: 96k\n",
            encoding="utf-8",
        )
        return project, config, storyboard

    def test_voiceover_render_places_comment_speech_and_quick_swap_copies_the_picture(self):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg is required for this offline integration test")
        from photo_inventory.render import run_render
        from photo_inventory.voiceover_remux import read_timeline, remux_voiceover_audio

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project, config, storyboard = self._project(root, mode="voiceover")
            output = root / "film.mp4"
            log = io.StringIO()
            run_render(
                "comments", project_dir=project, config_path=config, output_path=output,
                force=True, stream=log, tts_backend=FakeBackend(level=800),
            )
            self.assertTrue(output.is_file(), log.getvalue()[-800:])
            timeline = read_timeline(output)
            video_entry = timeline["scenes"][1]
            self.assertEqual(len(video_entry["comments"]), 2)
            first = video_entry["comments"][0]
            # Scene 2 starts after the 3 s photo (transition overlap aside): comment at clip 1.5 s is 0.5 s in.
            self.assertAlmostEqual(first["start_s"] - video_entry["start_s"], 0.5, delta=0.15)
            self.assertIn("Audio:", _stream_report(ffmpeg, output))
            before = _video_stream_digest(ffmpeg, output)

            data = json.loads(storyboard.read_text(encoding="utf-8"))
            data["scenes"][1]["comments"][0]["text"] = "Zmieniony komentarz, inny tekst."
            storyboard.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            result = remux_voiceover_audio(
                project_dir=project, output_file=output, profile_name="draft", config_path=config,
                tts_config_path=None, music_path=None, include_intro=False, include_credits=False,
                include_outro=False, tts_backend=FakeBackend(level=300),
            )
            self.assertEqual(result["comment_count"], 2)
            self.assertEqual(_video_stream_digest(ffmpeg, output), before, "quick swap must copy the picture")

    def test_subtitles_render_burns_comments_and_keeps_the_frame_count(self):
        ffmpeg = shutil.which("ffmpeg")
        font = _font()
        if not ffmpeg or font is None:
            self.skipTest("FFmpeg and a TrueType font are required for this integration test")
        from photo_inventory.render import run_render

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project, config, _storyboard = self._project(root, mode="subtitles")
            output = root / "subtitles.mp4"
            log = io.StringIO()
            result = run_render(
                "comments", project_dir=project, config_path=config, output_path=output,
                force=True, stream=log,
            )
            self.assertTrue(output.is_file(), log.getvalue()[-800:])
            # The picture must have exactly the planned frames, comments included.
            self.assertEqual(_decoded_frames(_stream_report(ffmpeg, output)), result["total_frames"])


def _video_stream_digest(ffmpeg: str, path: Path) -> str:
    import hashlib
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "md5", "-"],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()
