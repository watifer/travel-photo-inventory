from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from photo_inventory.creator_web import CreatorApp, _render_output_name, create_server
from photo_inventory.render import RenderConfig
from photo_inventory.render_voiceover import build_voiceover_mux_command
from photo_inventory.tts import TTSConfig, is_spoken_scene, prepare_tts_clip
from photo_inventory.voiceover_remux import (
    TIMELINE_SCHEMA_VERSION,
    VoiceoverRemuxError,
    _atempo_clip,
    check_structure,
    fit_clip_to_window,
    fit_voice_windows,
    read_timeline,
    remove_timeline,
    scene_signature,
    subtitles_timeline_document,
    timeline_path_for,
    too_long_message,
    write_timeline_atomic,
)

ROOT = Path(__file__).resolve().parents[1]
VISUAL = {
    "title": "Oman", "subtitle": "", "year": "", "include_intro": True, "include_credits": True,
    "include_outro": True, "landscape_fit": "fill", "transition_s": 1.0,
}


class FakeBackend:
    """Stands in for the TTS provider; each call returns a different take."""

    def __init__(self, level: int = 500):
        self.calls = []
        self.level = level

    def generate_audio(self, *, model: str, gemini_voice: str, text: str, style_prompt: str = ""):
        self.calls.append(text)
        samples = [0] * 1200 + [self.level] * 4800 + [0] * 1200
        payload = b"".join(int(value).to_bytes(2, "little", signed=True) for value in samples)
        return payload, "audio/L16;rate=24000"


def photo(order: int, caption: str = "", photo_id: str | None = None) -> dict:
    return {
        "scene_type": "photo", "photo_id": photo_id or f"{order:012d}", "duration_s": 3.0,
        "caption": caption, "preserve_full_frame": False,
    }


def make_timeline_for(output: Path, storyboard: list[dict], *, profile: str = "draft") -> dict:
    """Write an MP4 stand-in plus a timeline that describes the storyboard exactly as rendered."""
    output.write_bytes(b"fake-mp4-" + output.name.encode())
    stat = output.stat()
    entries = []
    cursor = 0.0
    for index, scene in enumerate(storyboard, start=1):
        spoken = is_spoken_scene(scene)
        entries.append({
            "index": index,
            "scene_order": index,
            "scene_type": scene.get("scene_type", "photo"),
            "media_id": scene.get("photo_id"),
            "start_frame": int(cursor * 30),
            "duration_frames": 90,
            "start_s": round(cursor, 6),
            "end_s": round(cursor + 3.0, 6),
            "signature": scene_signature(scene),
            "relative_path": f"{index}.jpg",
            "clip_start_s": 0.0,
            "clip_end_s": 0.0,
            "video_audio_mode": "muted",
            "has_audio": False,
            "speech_start_s": round(cursor + 0.5, 6) if spoken else None,
            "speech_max_s": 2.5 if spoken else None,
        })
        cursor += 3.0
    document = {
        "schema_version": TIMELINE_SCHEMA_VERSION,
        "kind": "render_timeline",
        "profile": profile,
        "narration_mode": "voiceover",
        "video_filename": output.name,
        "video_size": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "fps": 30,
        "total_duration_s": cursor,
        "total_frames": int(cursor * 30),
        "visual": VISUAL,
        "scenes": entries,
    }
    write_timeline_atomic(output, document)
    return document


class ForceRefreshTests(unittest.TestCase):
    def test_force_refresh_regenerates_and_overwrites_the_same_cache_key(self):
        config = TTSConfig()
        with tempfile.TemporaryDirectory() as temporary:
            first = FakeBackend(level=500)
            second = FakeBackend(level=-900)
            original = prepare_tts_clip("Pierwsze ujęcie", cache_dir=temporary, backend=first, config=config)
            before = original.path.read_bytes()
            cached = prepare_tts_clip("Pierwsze ujęcie", cache_dir=temporary, backend=second, config=config)
            self.assertTrue(cached.cached)
            self.assertEqual(second.calls, [])

            refreshed = prepare_tts_clip(
                "Pierwsze ujęcie", cache_dir=temporary, backend=second, config=config, force_refresh=True,
            )
            self.assertTrue(refreshed.generated)
            self.assertEqual(second.calls, ["Pierwsze ujęcie"])
            self.assertEqual(refreshed.cache_key, original.cache_key)
            self.assertEqual(refreshed.path, original.path)
            self.assertNotEqual(refreshed.path.read_bytes(), before)

    def test_force_refresh_removes_stale_tempo_variants(self):
        config = TTSConfig()
        with tempfile.TemporaryDirectory() as temporary:
            clip = prepare_tts_clip("Tempo", cache_dir=temporary, backend=FakeBackend(), config=config)
            stale = Path(temporary) / f"{clip.cache_key}_atempo_1.100000.wav"
            stale.write_bytes(b"old take")
            prepare_tts_clip(
                "Tempo", cache_dir=temporary, backend=FakeBackend(level=200), config=config, force_refresh=True,
            )
            self.assertFalse(stale.exists())

    def test_default_call_does_not_regenerate_a_cached_clip(self):
        config = TTSConfig()
        with tempfile.TemporaryDirectory() as temporary:
            backend = FakeBackend()
            prepare_tts_clip("Cache", cache_dir=temporary, backend=backend, config=config)
            prepare_tts_clip("Cache", cache_dir=temporary, backend=backend, config=config)
            self.assertEqual(len(backend.calls), 1)


class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output = self.root / "oman_draft.mp4"
        self.storyboard = [photo(1, "Pierwsza"), photo(2, ""), photo(3, "Trzecia")]

    def tearDown(self):
        self.temp.cleanup()

    def load(self, storyboard=None):
        timeline = read_timeline(self.output)
        return check_structure(
            timeline, storyboard if storyboard is not None else self.storyboard, VISUAL, is_spoken=is_spoken_scene,
        )

    def test_matching_timeline_is_accepted_and_lists_spoken_scenes(self):
        make_timeline_for(self.output, self.storyboard)
        spoken = self.load()
        self.assertEqual([item["index"] for item in spoken], [1, 3])
        self.assertEqual(spoken[0]["speech_max_s"], 2.5)

    def test_caption_edits_and_voice_changes_do_not_invalidate_the_timeline(self):
        make_timeline_for(self.output, self.storyboard)
        edited = [photo(1, "Zupełnie inny tekst"), photo(2, ""), photo(3, "Poprawiony podpis")]
        spoken = self.load(edited)
        self.assertEqual([item["index"] for item in spoken], [1, 3])
        self.assertEqual(spoken[1]["speech_max_s"], 2.5)

    def test_added_scene_is_rejected_with_a_polish_message(self):
        make_timeline_for(self.output, self.storyboard)
        with self.assertRaisesRegex(VoiceoverRemuxError, "Zmieniła się liczba scen"):
            self.load(self.storyboard + [photo(4, "Nowa")])

    def test_removed_scene_is_rejected(self):
        make_timeline_for(self.output, self.storyboard)
        with self.assertRaisesRegex(VoiceoverRemuxError, "Zmieniła się liczba scen"):
            self.load(self.storyboard[:2])

    def test_reordered_scenes_name_the_changed_positions(self):
        make_timeline_for(self.output, self.storyboard)
        swapped = [self.storyboard[1], self.storyboard[0], self.storyboard[2]]
        with self.assertRaises(VoiceoverRemuxError) as context:
            self.load(swapped)
        message = str(context.exception)
        self.assertIn("Scena 1", message)
        self.assertIn("Scena 2", message)
        self.assertIn("Wykonaj pełny render", message)

    def test_only_duration_change_gets_its_own_message_with_both_times(self):
        make_timeline_for(self.output, self.storyboard)
        changed = [dict(self.storyboard[0]), dict(self.storyboard[1]), dict(self.storyboard[2], duration_s=5.5)]
        with self.assertRaises(VoiceoverRemuxError) as context:
            self.load(changed)
        self.assertEqual(
            str(context.exception),
            "Scena 3: zmieniono czas wyświetlania (z 3,0 s na 5,5 s) — to zmienia długość obrazu. Wykonaj pełny render.",
        )

    def test_photo_and_clip_changes_name_the_scene_and_the_kind(self):
        make_timeline_for(self.output, self.storyboard)
        photo_changed = [dict(self.storyboard[0], photo_id="000000000099"), self.storyboard[1], self.storyboard[2]]
        with self.assertRaisesRegex(VoiceoverRemuxError, r"^Scena 1: zmieniono zdjęcie lub klip wideo\. Wykonaj pełny render\.$"):
            self.load(photo_changed)

    def test_video_clip_trim_change_is_reported_with_seconds(self):
        video = {"scene_type": "video", "photo_id": "000000000777", "duration_s": 3.0, "clip_start_s": 1.0, "clip_end_s": 4.0}
        storyboard = [photo(1, "Pierwsza"), video]
        output = self.root / "video_draft.mp4"
        output.write_bytes(b"fake-mp4")
        make_timeline_for(output, storyboard)
        trimmed = dict(video, clip_end_s=3.5)
        timeline = read_timeline(output)
        with self.assertRaisesRegex(VoiceoverRemuxError, "Scena 2: zmieniono przycięcie wideo"):
            check_structure(timeline, [photo(1, "Pierwsza"), trimmed], VISUAL, is_spoken=is_spoken_scene)

    def test_subtitle_timeline_is_rejected_with_a_clear_message(self):
        self.output.write_bytes(b"fake-mp4")
        write_timeline_atomic(self.output, subtitles_timeline_document(output_file=self.output, profile_name="draft"))
        with self.assertRaisesRegex(VoiceoverRemuxError, "napisy wypalone"):
            read_timeline(self.output)

    def test_missing_timeline_is_a_readable_error_not_a_crash(self):
        self.output.write_bytes(b"fake-mp4")
        with self.assertRaisesRegex(VoiceoverRemuxError, "Brak osi czasu"):
            read_timeline(self.output)

    def test_mp4_changed_outside_render_is_rejected(self):
        make_timeline_for(self.output, self.storyboard)
        self.output.write_bytes(b"x" * 500)
        with self.assertRaisesRegex(VoiceoverRemuxError, "zmieniony poza renderem"):
            read_timeline(self.output)

    def test_visual_settings_change_needs_full_render(self):
        make_timeline_for(self.output, self.storyboard)
        timeline = read_timeline(self.output)
        changed = dict(VISUAL, title="Inny tytuł")
        with self.assertRaisesRegex(VoiceoverRemuxError, "Ustawienia tytułu"):
            check_structure(timeline, self.storyboard, changed, is_spoken=is_spoken_scene)

    def test_scene_that_gained_a_caption_without_a_window_needs_full_render(self):
        make_timeline_for(self.output, self.storyboard)
        with self.assertRaisesRegex(VoiceoverRemuxError, "Scena 2.*Wykonaj pełny render"):
            self.load([photo(1, "Pierwsza"), photo(2, "Nowy podpis"), photo(3, "Trzecia")])

    def test_remove_timeline_is_idempotent(self):
        make_timeline_for(self.output, self.storyboard)
        remove_timeline(self.output)
        remove_timeline(self.output)
        self.assertFalse(timeline_path_for(self.output).exists())


class FitTests(unittest.TestCase):
    def test_clip_within_window_is_untouched(self):
        self.assertEqual(fit_clip_to_window(clip_duration_s=2.0, window_s=2.5), ("fits", 1.0))

    def test_clip_up_to_eighteen_percent_longer_is_sped_up_exactly(self):
        action, factor = fit_clip_to_window(clip_duration_s=2.2, window_s=2.0)
        self.assertEqual(action, "speed")
        self.assertAlmostEqual(factor, 1.1)
        self.assertEqual(fit_clip_to_window(clip_duration_s=2.36, window_s=2.0)[0], "speed")

    def test_clip_beyond_eighteen_percent_is_too_long(self):
        self.assertEqual(fit_clip_to_window(clip_duration_s=2.4, window_s=2.0)[0], "too_long")

    def test_atempo_filter_uses_one_exact_factor(self):
        def fake_run(command, **_kwargs):
            Path(command[-1]).write_bytes(b"RIFF")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as temporary, patch("subprocess.run", side_effect=fake_run) as run:
            target = Path(temporary) / "fast.wav"
            _atempo_clip("ffmpeg", Path(temporary) / "src.wav", target, 1.1, 24000)
            command = run.call_args.args[0]
            self.assertIn("atempo=1.100000000", command)
            self.assertEqual(command.count("-filter:a"), 1)
            self.assertEqual(command[-1], str(target))

    def test_fit_voice_windows_places_fitting_and_sped_up_clips(self):
        clips = {
            1: SimpleNamespace(path=Path("a.wav"), duration_s=2.0),
            2: SimpleNamespace(path=Path("b.wav"), duration_s=2.2),
        }
        spoken = [
            {"index": 1, "scene_order": 1, "caption": "a", "speech_max_s": 2.5, "start_s": 1.0},
            {"index": 2, "scene_order": 2, "caption": "b", "speech_max_s": 2.0, "start_s": 5.0},
        ]
        calls = []

        def fake_atempo(ffmpeg, source, target, factor, sample_rate):
            calls.append((source.name, round(factor, 6), sample_rate))

        with tempfile.TemporaryDirectory() as temporary:
            windows, sped_up = fit_voice_windows(
                spoken, clips, ffmpeg="ffmpeg", temp_dir=Path(temporary), sample_rate=24000, run_atempo=fake_atempo,
            )
        self.assertEqual(sped_up, [2])
        self.assertEqual(calls, [("b.wav", 1.1, 24000)])
        self.assertEqual(windows[0].clip_path, Path("a.wav"))
        self.assertAlmostEqual(windows[0].end_s, 3.0)
        self.assertEqual(windows[1].clip_path.name, "voice-0002.wav")
        self.assertAlmostEqual(windows[1].end_s, 5.0 + 2.2 / 1.1)
        self.assertAlmostEqual(windows[1].max_end_s, 7.0)

    def test_too_long_scenes_fail_before_any_ffmpeg_work_and_name_every_scene(self):
        clips = {
            1: SimpleNamespace(path=Path("a.wav"), duration_s=2.0),
            4: SimpleNamespace(path=Path("d.wav"), duration_s=4.0),
            12: SimpleNamespace(path=Path("l.wav"), duration_s=5.0),
        }
        spoken = [
            {"index": 1, "scene_order": 1, "caption": "a", "speech_max_s": 2.5, "start_s": 0.0},
            {"index": 4, "scene_order": 4, "caption": "d", "speech_max_s": 2.0, "start_s": 9.0},
            {"index": 12, "scene_order": 12, "caption": "l", "speech_max_s": 2.0, "start_s": 30.0},
        ]
        calls = []
        with self.assertRaises(VoiceoverRemuxError) as context:
            fit_voice_windows(
                spoken, clips, ffmpeg="ffmpeg", temp_dir=Path("."), sample_rate=24000,
                run_atempo=lambda *args: calls.append(args),
            )
        message = str(context.exception)
        self.assertIn("Scena 4: nowy lektor trwa 4,0 s, a w wyrenderowanym filmie ma miejsce 2,0 s", message)
        self.assertIn("Scena 12: nowy lektor trwa 5,0 s", message)
        self.assertIn("(maks. z przyspieszeniem 2,4 s)", message)
        self.assertIn("skróć tekst, przyspiesz tempo głosu albo wykonaj pełny render", message)
        self.assertEqual(calls, [])
        self.assertEqual(message, too_long_message([(4, 4.0, 2.0), (12, 5.0, 2.0)]))

    def test_too_long_message_has_exact_seconds_per_scene(self):
        message = too_long_message([(4, 4.0, 2.0)])
        self.assertEqual(
            message,
            "Scena 4: nowy lektor trwa 4,0 s, a w wyrenderowanym filmie ma miejsce 2,0 s "
            "(maks. z przyspieszeniem 2,4 s) — skróć tekst, przyspiesz tempo głosu albo wykonaj pełny render.",
        )

    def test_mux_command_copies_the_picture_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            command, _graph = build_voiceover_mux_command(
                "ffmpeg", Path("old.mp4"), Path("new.mp4"), Path(temporary) / "filter.txt",
                voiceover_path=Path("voice.wav"), music=None, config=RenderConfig(), duration_s=8.0,
                audio_bitrate="96k",
            )
        index = command.index("-c:v")
        self.assertEqual(command[index + 1], "copy")
        self.assertNotIn("libx264", command)


class SceneTtsAndRemuxEndpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.app = CreatorApp(self.root)
        self.backend = FakeBackend()
        self.app.tts_backend = self.backend
        self.projects = self.app.project_root
        self.folder = self.projects / "oman"
        self.folder.mkdir(parents=True)
        self.storyboard = [photo(1, "Targ w Mascacie"), photo(2, "")]
        (self.folder / "storyboard.json").write_text(
            json.dumps({"title": "Oman", "scenes": self.storyboard}), encoding="utf-8",
        )
        self.server = create_server(self.app, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.token = self.server.creator_token

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def post(self, path, payload, *, token=None):
        request = Request(self.base + path, data=json.dumps(payload).encode(), method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", self.token if token is None else token)
        try:
            with urlopen(request, timeout=10) as response:
                return response.status, response.headers.get("Content-Type", ""), response.read()
        except HTTPError as exc:
            return exc.code, exc.headers.get("Content-Type", ""), exc.read()

    def voice(self) -> str:
        return self.app._tts_default_voice_id()

    def test_scene_preview_returns_wav_and_one_tts_call_per_click(self):
        status, content_type, _body = self.post(
            "/api/projects/oman/scene-tts-preview",
            {"scene_index": 1, "voice_id": self.voice(), "voice_speed": "normal", "force_refresh": False},
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "audio/wav")
        self.assertEqual(len(self.backend.calls), 1)

    def test_scene_preview_force_refresh_records_a_new_take(self):
        payload = {"scene_index": 1, "voice_id": self.voice(), "voice_speed": "normal"}
        self.post("/api/projects/oman/scene-tts-preview", dict(payload, force_refresh=False))
        status, _ctype, _body = self.post(
            "/api/projects/oman/scene-tts-preview", dict(payload, force_refresh=True),
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(self.backend.calls), 2)

    def test_scene_preview_accepts_unsaved_caption_text(self):
        status, _ctype, _body = self.post(
            "/api/projects/oman/scene-tts-preview",
            {"caption": "Tekst z pola edycji", "voice_id": self.voice(), "voice_speed": "normal", "force_refresh": True},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.backend.calls, ["Tekst z pola edycji"])

    def test_scene_preview_rejects_scenes_without_narration_and_bad_flags(self):
        status, _ctype, body = self.post(
            "/api/projects/oman/scene-tts-preview",
            {"scene_index": 2, "voice_id": self.voice(), "voice_speed": "normal"},
        )
        self.assertEqual(status, 400)
        self.assertIn("nie ma podpisu", json.loads(body)["error"])
        status, _ctype, body = self.post(
            "/api/projects/oman/scene-tts-preview",
            {"scene_index": 1, "voice_id": self.voice(), "voice_speed": "normal", "force_refresh": "yes"},
        )
        self.assertEqual(status, 400)
        self.assertIn("force_refresh", json.loads(body)["error"])
        self.assertEqual(self.backend.calls, [])

    def test_scene_preview_requires_token_and_is_blocked_during_render(self):
        status, _ctype, _body = self.post(
            "/api/projects/oman/scene-tts-preview", {"scene_index": 1}, token="wrong-token",
        )
        self.assertEqual(status, 403)
        with self.app._jobs_lock:
            self.app.active_render_jobs.add("render-job")
        try:
            status, _ctype, body = self.post(
                "/api/projects/oman/scene-tts-preview", {"scene_index": 1, "voice_id": self.voice()},
            )
        finally:
            with self.app._jobs_lock:
                self.app.active_render_jobs.discard("render-job")
        self.assertEqual(status, 409)
        self.assertIn("odsłuch lektora", json.loads(body)["error"])
        self.assertEqual(self.backend.calls, [])

    def test_remux_without_timeline_fails_with_a_readable_reason(self):
        output = self.folder / _render_output_name("oman", "draft", None)
        output.write_bytes(b"fake-mp4")
        voice_state = {"narration_mode": "voiceover"}
        with patch.object(self.app, "_state", return_value=voice_state):
            ready, reason = self.app._remux_status_for(self.folder, voice_state, "draft")
            self.assertFalse(ready)
            self.assertIn("Brak osi czasu", reason)
            status, _ctype, body = self.post(
                "/api/projects/oman/render-remux-voiceover", {"profile": "draft"},
            )
        self.assertEqual(status, 400)
        self.assertIn("Brak osi czasu", json.loads(body)["error"])

    def test_remux_rejects_unknown_profile_and_path_tricks(self):
        status, _ctype, body = self.post("/api/projects/oman/render-remux-voiceover", {"profile": "../evil"})
        self.assertEqual(status, 400)
        self.assertIn("jedną z jakości", json.loads(body)["error"])
        status, _ctype, _body = self.post("/api/projects/..%2Foman/render-remux-voiceover", {"profile": "draft"})
        self.assertIn(status, {400, 404})

    def test_summary_reports_readiness_for_both_profiles(self):
        summary = self.app._remux_summary(self.folder, {"narration_mode": "voiceover"})
        self.assertEqual(set(summary["voiceover_remux_ready"]), {"draft", "final"})
        self.assertFalse(summary["voiceover_remux_ready"]["final"])
        self.assertTrue(summary["voiceover_remux_reason"]["final"])


def compact_script(page: str) -> str:
    import re
    script = max(re.findall(r"<script>(.*?)</script>", page, re.S), key=len)
    return re.sub(r"\s+", "", script)


class RemuxUiContractTests(unittest.TestCase):
    def setUp(self):
        self.html = (ROOT / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")

    def test_step_two_has_voice_bar_synced_with_step_three(self):
        for marker in (
            'id="voiceBar"', 'id="voiceBarVoice"', 'id="voiceBarSpeed"', "Odsłuch lektora",
            "function syncVoiceBar()", "function applyVoiceChoice(", "$(\"voiceBarVoice\").onchange",
            "$(\"voiceId\").onchange", "applyVoiceChoice($(\"voiceBarVoice\").value, null, { persist: true })",
        ):
            self.assertIn(marker, self.html)
        script = compact_script(self.html)
        # The bar is outside the subtitle-only voiceover block, so it stays visible in subtitle mode.
        self.assertNotIn('id="voiceBar" class="hidden"', self.html)
        self.assertIn("persistProjectSettings()", script)

    def test_default_voice_falls_back_to_bodi_then_first_never_previous_project(self):
        script = compact_script(self.html)
        self.assertIn('VOICE_PREFERRED_ID="bodi"', script)
        self.assertIn("ids.includes(creatorDefaults.voiceId)", script)
        self.assertIn("ids.includes(VOICE_PREFERRED_ID)", script)
        self.assertIn('constwanted=selectedId&&ids.includes(selectedId)?selectedId:fallbackVoiceId(ids);', script)
        self.assertNotIn("selectedId||select.value", script)

    def test_audition_button_names_the_voice_and_shows_clip_length(self):
        self.assertIn("▶ Odsłuchaj (${", self.html)
        self.assertIn("voice-audition-listen", self.html)
        self.assertIn("Lektor: ${audio.duration.toFixed(1)", self.html)

    def test_min_reading_hint_follows_narration_mode_without_rebuilding_cards(self):
        script = compact_script(self.html)
        self.assertIn("functionrefreshMinReadingHints()", script)
        self.assertIn('$("narrationMode").onchange=refreshNarrationControls', script)
        self.assertIn("hint.classList.toggle(\"hidden\",!subtitleMode||!hint.dataset.minReading)", script)
        audition = script[script.index("functionbuildVoiceAuditionRow("):script.index("functionhumanError(e)")]
        self.assertNotIn("renderEditor", audition)
        self.assertNotIn("scene-min-hint", audition)

    def test_step_three_offers_quick_voiceover_swap(self):
        self.assertIn('id="remuxVoiceoverBtn"', self.html)
        self.assertIn("⚡ Podmień tylko lektora (bez renderu wideo)", self.html)
        self.assertIn('id="remuxVoiceoverHint"', self.html)
        self.assertIn("/render-remux-voiceover", self.html)
        self.assertIn("voiceover_remux_ready", self.html)
        self.assertIn("voiceover_remux_reason", self.html)

    def test_remux_hint_explains_when_the_length_is_checked(self):
        self.assertIn("Przed kliknięciem sprawdzana jest zgodność obrazu", self.html)
        self.assertIn("długość nowego lektora — w momencie podmiany", self.html)

    def test_scene_cards_offer_listen_and_rerecord(self):
        self.assertIn("▶ Odsłuchaj (", self.html)
        self.assertIn("↻ Nagraj ponownie", self.html)
        self.assertIn("/scene-tts-preview", self.html)
        self.assertIn("force_refresh: forceRefresh", self.html)
        self.assertIn("buildVoiceAuditionRow", self.html)

    def test_remux_refreshes_download_link_with_cache_busting(self):
        self.assertIn("videoVersion = Date.now()", self.html)
        self.assertIn('"&v=" + videoVersion', self.html)

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_inline_script_is_valid_javascript(self):
        import re
        script = max(re.findall(r"<script>(.*?)</script>", self.html, re.S), key=len)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ui.js"
            path.write_text(script, encoding="utf-8")
            result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class RenderTimelineWriteTests(unittest.TestCase):
    """The timeline written by a full render must be exactly what the fast remux accepts."""

    def build_plan(self, storyboard):
        from photo_inventory.render import RenderScene, TimelineSegment

        scenes = [
            RenderScene(
                scene_order=index, photo_id=scene["photo_id"], caption=scene["caption"], duration_s=3.0,
                image_path=None, relative_path=f"{index}.jpg", image_width=1600, image_height=900,
            )
            for index, scene in enumerate(storyboard, start=1)
        ]
        segments = tuple(
            TimelineSegment(
                label=f"scene-{scene.scene_order}", kind="scene", start_frame=(index - 1) * 90,
                duration_frames=90, input_frames=90, scene=scene,
            )
            for index, scene in enumerate(scenes, start=1)
        )
        plan = SimpleNamespace(profile=SimpleNamespace(fps=30), segments=segments, total_frames=270, duration_s=9.0)
        return plan, scenes

    def write(self, output, *, config, storyboard, windows, limit=None):
        from photo_inventory.render import _write_render_timeline

        plan, scenes = self.build_plan(storyboard)
        clips = {window.scene_order: SimpleNamespace(duration_s=1.5, path=Path("unused.wav")) for window in windows}
        _write_render_timeline(
            output_file=output, profile="draft", config=config, tts_config=TTSConfig(), plan=plan,
            scenes=scenes, storyboard_scenes=storyboard, voice_windows=windows, speech_clips=clips,
            music_path=None, title="Oman", subtitle=None, year=None, limit=limit, output_stream=io.StringIO(),
        )

    def test_voiceover_render_timeline_round_trips_through_remux_checks(self):
        from photo_inventory.render_voiceover import SpeechWindow

        storyboard = [photo(1, "Pierwsza", "000000000001"), photo(2, "", "000000000002"), photo(3, "Trzecia", "000000000003")]
        windows = [
            SpeechWindow(1, 0.5, 2.0, Path("a.wav"), max_end_s=2.8),
            SpeechWindow(3, 6.5, 8.0, Path("c.wav"), max_end_s=8.6),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "oman_draft.mp4"
            output.write_bytes(b"fake-mp4")
            self.write(output, config=RenderConfig(narration_mode="voiceover"), storyboard=storyboard, windows=windows)
            timeline = read_timeline(output)
            self.assertEqual(timeline["narration_mode"], "voiceover")
            self.assertEqual(timeline["scenes"][1]["speech_max_s"], None)
            from photo_inventory.voiceover_remux import visual_fingerprint
            visual = visual_fingerprint(RenderConfig(narration_mode="voiceover"), title="Oman", subtitle=None, year=None)
            spoken = check_structure(timeline, storyboard, visual, is_spoken=is_spoken_scene)
            self.assertEqual([item["index"] for item in spoken], [1, 3])
            self.assertAlmostEqual(spoken[0]["speech_max_s"], 2.3)
            self.assertAlmostEqual(spoken[1]["speech_max_s"], 2.1)

    def test_partial_render_removes_an_old_timeline(self):
        storyboard = [photo(1, "Pierwsza", "000000000001")]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "oman_draft.mp4"
            output.write_bytes(b"fake-mp4")
            self.write(output, config=RenderConfig(narration_mode="voiceover"), storyboard=storyboard, windows=[])
            self.assertTrue(timeline_path_for(output).is_file())
            self.write(output, config=RenderConfig(narration_mode="voiceover"), storyboard=storyboard, windows=[], limit=1)
            self.assertFalse(timeline_path_for(output).exists())

    def test_subtitle_render_records_a_marker_that_blocks_remux(self):
        storyboard = [photo(1, "Pierwsza", "000000000001")]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "oman_draft.mp4"
            output.write_bytes(b"fake-mp4")
            self.write(output, config=RenderConfig(narration_mode="subtitles"), storyboard=storyboard, windows=[])
            with self.assertRaisesRegex(VoiceoverRemuxError, "napisy wypalone"):
                read_timeline(output)


if __name__ == "__main__":
    unittest.main()
