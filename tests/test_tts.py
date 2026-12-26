from __future__ import annotations

import io
import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from photo_inventory.ai.client import AiError
from photo_inventory.tts import (
    VOICE_PRESETS,
    EdgeTTSBackend,
    GeminiTTSBackend,
    RequestRateLimiter,
    TTSError,
    TTSConfig,
    _cache_paths,
    _tts_contents,
    _valid_wav,
    _write_wav_atomic,
    cache_key,
    canonical_factor,
    decode_audio,
    default_voice_id,
    is_spoken_scene,
    load_tts_config,
    normalize_text,
    preflight_tts_clip,
    prepare_tts_clip,
    trim_and_normalize,
    voice_cache_key,
    voice_provider,
)


def wav_bytes(samples: list[int], *, rate: int = 24000, channels: int = 1, width: int = 2) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        if width == 2:
            values = samples
            if channels == 2 and len(values) % 2:
                values = values[:-1]
            handle.writeframes(b"".join(int(v).to_bytes(2, "little", signed=True) for v in values))
        else:
            handle.writeframes(bytes(samples))
    return buffer.getvalue()


class FakeBackend:
    def __init__(self, samples: list[int] | None = None):
        self.calls = []
        self.samples = samples or [0] * 1200 + [500] * 4800 + [0] * 1200

    def generate_audio(self, *, model: str, gemini_voice: str, text: str, style_prompt: str = ""):
        self.calls.append((model, gemini_voice, text, style_prompt))
        payload = b"".join(int(value).to_bytes(2, "little", signed=True) for value in self.samples)
        return payload, "audio/L16;rate=24000"


class TtsTests(unittest.TestCase):
    def test_title_cards_are_never_selected_for_speech(self):
        self.assertFalse(is_spoken_scene({"scene_type": "title_card", "caption": "Czytaj mnie"}))
        self.assertFalse(is_spoken_scene({"scene_type": "title_card", "caption": ""}))
        self.assertFalse(is_spoken_scene({"caption": "  \n\t"}))
        self.assertTrue(is_spoken_scene({"scene_type": "photo", "caption": "Czytany podpis"}))
        self.assertTrue(is_spoken_scene(SimpleNamespace(caption="legacy photo")))
        with self.assertRaisesRegex(TTSError, "Nie ma tekstu"):
            normalize_text(" \n\t ")

    def test_gemini_backend_forces_v1beta_http_api_version(self):
        with patch("google.genai.types.HttpOptions") as http_options, patch("google.genai.Client") as client:
            backend = GeminiTTSBackend("offline-test-key", timeout_ms=1234)
        self.assertIsNotNone(backend.client)
        client.assert_called_once()
        kwargs = http_options.call_args.kwargs
        self.assertEqual(kwargs["api_version"], "v1beta")
        self.assertEqual(kwargs["timeout"], 1234)
        self.assertEqual(kwargs["retry_options"].attempts, 1)

    def test_429_retry_reports_wait_in_progress_callback_and_retries(self):
        class HttpFailure(Exception):
            code = 429
            response = SimpleNamespace(headers={})
        class FakeModels:
            calls = 0
            requests = []
            def generate_content(self, **kwargs):
                self.calls += 1
                self.requests.append(kwargs)
                if self.calls == 1:
                    raise HttpFailure("rate limited")
                part = SimpleNamespace(inline_data=SimpleNamespace(data=bytes((1, 0)), mime_type="audio/L16;rate=24000"))
                return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
        reports = []
        backend = object.__new__(GeminiTTSBackend)
        backend.client = SimpleNamespace(models=FakeModels())
        backend.max_retries = 5
        backend.retry_initial_delay_s = 0.01
        backend.retry_max_delay_s = 0.1
        backend.progress_callback = reports.append
        backend.rate_limiter = RequestRateLimiter(clock=lambda: 0.0, sleep=lambda _delay: None)
        backend.max_requests_per_minute = 0
        def retry_without_wait(operation, **kwargs):
            try:
                operation()
            except HttpFailure:
                kwargs["on_retry"](429, 1, 0.01)
            return operation()
        with patch("photo_inventory.tts.call_with_retry", side_effect=retry_without_wait):
            audio, mime = backend.generate_audio(model="tts-test", gemini_voice="Charon", text="  Próbka \n ")
        self.assertEqual((audio, mime), (bytes((1, 0)), "audio/L16;rate=24000"))
        self.assertEqual(backend.client.models.calls, 2)
        self.assertEqual(backend.client.models.requests[-1]["contents"], "Próbka")
        self.assertNotIn("Przeczytaj", backend.client.models.requests[-1]["contents"])
        self.assertIn("Limit zapytań API", reports[0])

    def test_tts_four_xx_error_includes_scrubbed_api_message(self):
        class HttpResponse:
            text = ""
            def json(self):
                return {"error": {"message": 'Unknown name "speechConfig" at generation_config; api_key=secret-test'}}
        class HttpFailure(Exception):
            code = 400
            response = HttpResponse()
        class FailingBackend:
            def generate_audio(self, **_kwargs):
                try:
                    raise HttpFailure("HTTP 400")
                except HttpFailure as original:
                    raise AiError("Gemini odrzucił żądanie (HTTP 400).") from original
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(TTSError) as raised:
                prepare_tts_clip("Cześć", cache_dir=temporary, backend=FailingBackend(), config=TTSConfig())
        self.assertIn('Unknown name "speechConfig"', str(raised.exception))
        self.assertIn("Szczegóły odpowiedzi API", str(raised.exception))
        self.assertNotIn("secret-test", str(raised.exception))

    def test_rate_limiter_spaces_api_calls_at_configured_rpm(self):
        class FakeClock:
            now = 0.0
            sleeps = []
            def clock(self):
                return self.now
            def sleep(self, delay):
                self.sleeps.append(delay)
                self.now += delay
        fake_clock = FakeClock()
        limiter = RequestRateLimiter(clock=fake_clock.clock, sleep=fake_clock.sleep)
        backend = FakeBackend()
        config = TTSConfig(max_requests_per_minute=9.0)
        with tempfile.TemporaryDirectory() as temporary:
            prepare_tts_clip("Pierwszy klip", cache_dir=temporary, backend=backend, config=config, rate_limiter=limiter)
            prepare_tts_clip("Drugi klip", cache_dir=temporary, backend=backend, config=config, rate_limiter=limiter)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(fake_clock.sleeps, [60.0 / 9.0])

    def test_rate_limiter_does_not_delay_cache_hits_or_disabled_rpm(self):
        class FakeClock:
            now = 0.0
            sleeps = []
            def clock(self):
                return self.now
            def sleep(self, delay):
                self.sleeps.append(delay)
                self.now += delay
        fake_clock = FakeClock()
        limiter = RequestRateLimiter(clock=fake_clock.clock, sleep=fake_clock.sleep)
        backend = FakeBackend()
        with tempfile.TemporaryDirectory() as temporary:
            prepare_tts_clip("Zapisany klip", cache_dir=temporary, backend=backend, rate_limiter=limiter)
            fake_clock.now = 1.0
            cached = prepare_tts_clip("Zapisany klip", cache_dir=temporary, backend=backend, rate_limiter=limiter)
            uncapped = prepare_tts_clip(
                "Nowy klip bez limitu", cache_dir=temporary, backend=backend,
                config=TTSConfig(max_requests_per_minute=0), rate_limiter=limiter,
            )
        self.assertTrue(cached.cached)
        self.assertTrue(uncapped.generated)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(fake_clock.sleeps, [])

    def test_tts_config_defaults_and_duck_validation(self):
        config = load_tts_config("/does/not/exist/config.yaml")
        self.assertEqual(config.model, "gemini-2.5-flash-preview-tts")
        self.assertEqual(
            list(config.voices), ["bodi", "cruz", "neno", "mako", "marek", "zofia", "iapetus", "daw_czyta"],
            "the bundled default set is loaded dynamically from tts.voices, plus built-in cloud voices",
        )
        self.assertEqual(config.voices["bodi"]["gemini_voice"], "Bodi")
        self.assertEqual(config.voices["cruz"]["gemini_voice"], "Cruz")
        self.assertEqual(config.voices["neno"]["gemini_voice"], "Neno")
        self.assertEqual(config.voices["mako"]["gemini_voice"], "Mako")
        for voice_id in ("bodi", "cruz", "neno", "mako"):
            self.assertEqual(config.voices[voice_id]["style_prompt"], "", f"{voice_id} defaults to no style instruction")
        self.assertEqual(config.default_voice_id(), "bodi")
        self.assertEqual(config.speeds["slow"]["factor"], 0.9)
        self.assertEqual(config.speeds["normal"]["factor"], 1.0)
        self.assertEqual(config.speeds["fast"]["factor"], 1.12)
        self.assertEqual(config.tail_margin_s, 1.5)
        self.assertIsNone(config.duck_merge_gap_s)
        self.assertEqual(config.duck_level, 0.28)
        self.assertEqual(config.max_requests_per_minute, 9.0)
        self.assertEqual(config.max_retries, 5)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "override.yaml"
            path.write_text("tts:\n  tail_margin_s: 2.25\n  duck_merge_gap_s: 2.75\n", encoding="utf-8")
            overridden = load_tts_config(path)
            self.assertEqual(overridden.tail_margin_s, 2.25)
            self.assertEqual(overridden.duck_merge_gap_s, 2.75)
            path = Path(temporary) / "bad.yaml"
            path.write_text("tts:\n  duck_level: 0\n", encoding="utf-8")
            with self.assertRaisesRegex(TTSError, "duck_level"):
                load_tts_config(path)
            path.write_text("tts:\n  duck_fade_down_s: 0\n", encoding="utf-8")
            with self.assertRaisesRegex(TTSError, "duck_fade_down_s"):
                load_tts_config(path)
            path.write_text("tts:\n  max_requests_per_minute: -1\n", encoding="utf-8")
            with self.assertRaisesRegex(TTSError, "max_requests_per_minute"):
                load_tts_config(path)
            path.write_text("tts:\n  max_requests_per_minute: 0\n", encoding="utf-8")
            self.assertEqual(load_tts_config(path).max_requests_per_minute, 0.0)

    def test_decodes_raw_pcm_wav_mono_and_stereo_average(self):
        pcm = struct.pack("<hhhh", -400, 0, 700, 120)
        self.assertEqual(decode_audio(pcm, "audio/L16;rate=24000"), ([-400, 0, 700, 120], 24000))
        mono, rate = decode_audio(wav_bytes([-100, 100, 321], rate=16000), "audio/wav")
        self.assertEqual((mono, rate), ([-100, 100, 321], 16000))
        stereo, stereo_rate = decode_audio(wav_bytes([1000, -1000, 100, 300], channels=2), "audio/wav")
        self.assertEqual((stereo, stereo_rate), ([0, 200], 24000))

    def test_rejects_corrupt_pcm_and_unsupported_wav_encodings(self):
        with self.assertRaisesRegex(TTSError, "nieparzystą"):
            decode_audio(b"abc", "audio/L16;rate=24000")
        with self.assertRaises(TTSError):
            decode_audio(b"", "audio/L16")
        with self.assertRaisesRegex(TTSError, "Nieobsługiwany"):
            decode_audio(b"RIFF\x00\x00\x00\x00WAVE", "audio/ogg")
        with self.assertRaisesRegex(TTSError, "16-bit"):
            decode_audio(wav_bytes([1, 2], width=1), "audio/wav")
        with self.assertRaisesRegex(TTSError, "uszkodzona"):
            decode_audio(b"RIFFbroken", "audio/wav")

    def test_silence_trim_keeps_threshold_crossing_consonant_margin(self):
        config = TTSConfig(silence_trim_threshold=120, silence_trim_margin_s=0.05, target_rms_dbfs=-18, max_gain_db=0)
        samples = [0] * 2400 + [100] * 400 + [121, -130, 150] + [0] * 2400
        trimmed = trim_and_normalize(samples, 24000, config=config)
        self.assertEqual(len(trimmed), 2403)
        self.assertEqual(trimmed[:2], [0, 0])
        self.assertIn(121, trimmed)
        self.assertEqual(trimmed[-1], 0)

    def test_rms_normalization_obeys_gain_and_peak_limits_and_does_not_amplify_noise(self):
        target = TTSConfig(silence_trim_threshold=0, silence_trim_margin_s=0, target_rms_dbfs=-18, max_gain_db=12, peak_ceiling_dbfs=-1.5, min_active_rms_dbfs=-50)
        low = [500] * 2400
        normalized = trim_and_normalize(low, 24000, config=target)
        expected_max_gain_sample = round(500 * 10 ** (12 / 20))
        self.assertEqual(max(normalized), expected_max_gain_sample)
        loud = [30000, -30000] * 100
        peak_limited = trim_and_normalize(loud, 24000, config=target)
        self.assertLessEqual(max(abs(value) for value in peak_limited), round(32768 * 10 ** (-1.5 / 20)))
        quiet_config = TTSConfig(silence_trim_threshold=0, silence_trim_margin_s=0, min_active_rms_dbfs=-50)
        whisper = [20] * 300
        self.assertEqual(trim_and_normalize(whisper, 24000, config=quiet_config), whisper)
        self.assertEqual(trim_and_normalize([0] * 100, 24000, config=quiet_config), [0] * 100)

    def test_canonical_cache_key_and_atempo_suffix(self):
        first = cache_key("tts-model", "Charon", "  Cześć\n  podróżniku! ")
        second = cache_key("tts-model", "Charon", "Cześć podróżniku!")
        self.assertEqual(first, second)
        self.assertNotEqual(first, cache_key("tts-model", "Charon", "Cześć podróżniku!", prompt_version="v1"))
        self.assertNotEqual(first, cache_key("tts-model", "Orus", "Cześć podróżniku!"))
        self.assertEqual(canonical_factor(0.9), "0.9")
        base, slow = _cache_paths(Path("cache"), first, 0.9)
        self.assertEqual(base.name, f"{first}.wav")
        self.assertEqual(slow.name, f"{first}_atempo_0.9.wav")

    def test_split_preflight_final_cache_requires_no_key_or_ffmpeg(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            key = cache_key("gemini-2.5-flash-preview-tts", "Cruz", "Cześć.")
            base, _ = _cache_paths(folder, key, 1.0)
            _write_wav_atomic(base, [500] * 240, 24000)
            with patch("photo_inventory.tts.shutil.which", return_value=None):
                check = preflight_tts_clip(
                    "Cześć.", cache_dir=folder, voice_id="cruz", config=TTSConfig(),
                    api_key_loader=lambda: (_ for _ in ()).throw(AssertionError("should not request key")),
                )
            self.assertTrue(check.final_cached)
            self.assertFalse(check.requires_api)
            self.assertFalse(check.requires_ffmpeg)

    def test_split_preflight_base_cache_tempo_needs_ffmpeg_but_not_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            key = cache_key("gemini-2.5-flash-preview-tts", "Cruz", "Cześć.")
            base, final = _cache_paths(folder, key, 0.9)
            _write_wav_atomic(base, [500] * 240, 24000)
            check = preflight_tts_clip(
                "Cześć.", cache_dir=folder, voice_id="cruz", speed="slow", ffmpeg_path="/mock/ffmpeg",
                config=TTSConfig(),
                api_key_loader=lambda: (_ for _ in ()).throw(AssertionError("API key must not be checked")),
            )
            self.assertTrue(check.base_cached)
            self.assertFalse(check.final_cached)
            self.assertFalse(check.requires_api)
            self.assertTrue(check.requires_ffmpeg)
            self.assertEqual(check.ffmpeg_path, "/mock/ffmpeg")
            self.assertFalse(final.exists())

    def test_missing_base_cache_without_api_key_fails_preflight_clearly(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(TTSError, "Brak klucza Gemini"):
                preflight_tts_clip(
                    "Nowy klip", cache_dir=temporary, config=TTSConfig(),
                    api_key_loader=lambda: (_ for _ in ()).throw(TTSError("dodaj klucz w Ustawieniach")),
                )

    def test_atomic_generation_cache_recovery_and_local_speed_conversion(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            backend = FakeBackend()
            first = prepare_tts_clip("Cześć.  Podróż!", cache_dir=folder, backend=backend, config=TTSConfig())
            self.assertTrue(first.generated)
            self.assertFalse(first.cached)
            self.assertTrue(_valid_wav(first.path))
            self.assertEqual(len(backend.calls), 1)
            self.assertFalse(list(folder.glob("*.tmp")))
            cached = prepare_tts_clip(" Cześć.\nPodróż! ", cache_dir=folder, backend=backend, config=TTSConfig())
            self.assertTrue(cached.cached)
            self.assertEqual(len(backend.calls), 1)
            first.path.write_bytes(b"damaged")
            recovered = prepare_tts_clip("Cześć. Podróż!", cache_dir=folder, backend=backend, config=TTSConfig())
            self.assertTrue(recovered.generated)
            self.assertEqual(len(backend.calls), 2)

            # A tempo variant reuses the valid 1x base and never consults the TTS backend.
            _write_wav_atomic(first.path, [500] * 2400, 24000)
            def mock_ffmpeg(command, **_kwargs):
                _write_wav_atomic(Path(command[-1]), [400] * 2000, 24000)
                return Mock(returncode=0, stdout="", stderr="")
            with patch("photo_inventory.tts.subprocess.run", side_effect=mock_ffmpeg) as runner:
                slowed = prepare_tts_clip(
                    "Cześć. Podróż!", cache_dir=folder, speed="slow", backend=backend, ffmpeg_path="/mock/ffmpeg",
                    config=TTSConfig(),
                )
            self.assertFalse(slowed.generated)
            self.assertEqual(len(backend.calls), 2)
            self.assertIn("atempo=0.9", runner.call_args.args[0])
            self.assertTrue(_valid_wav(slowed.path))
            self.assertIn("_atempo_0.9.wav", slowed.path.name)

    def test_load_tts_config_accepts_dynamic_voice_ids_and_optional_style_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "custom.yaml"
            path.write_text(
                "tts:\n"
                "  voices:\n"
                "    moj_lektor:\n"
                "      label: \"Mój Lektor (ciepły)\"\n"
                "      gemini_voice: Kore\n"
                "      style_prompt: \"  Czytaj bardzo   spokojnie.  \"\n"
                "    raw-2:\n"
                "      label: \"Surowy\"\n"
                "      gemini_voice: Fenrir\n",
                encoding="utf-8",
            )
            config = load_tts_config(path)
        self.assertEqual(list(config.voices)[:2], ["moj_lektor", "raw-2"])
        self.assertEqual(list(config.voices)[2:], ["iapetus", "daw_czyta"], "built-in cloud voices are always appended")
        self.assertEqual(config.voices["moj_lektor"]["gemini_voice"], "Kore")
        self.assertEqual(config.voices["moj_lektor"]["style_prompt"], "Czytaj bardzo spokojnie.")
        self.assertEqual(config.voices["raw-2"]["style_prompt"], "")
        self.assertEqual(config.default_voice_id(), "moj_lektor", "fallback is the first configured voice")

    def test_load_tts_config_rejects_invalid_voice_entries(self):
        cases = {
            "empty voices": "tts:\n  voices: {}\n",
            "bad key": "tts:\n  voices:\n    Marek!:\n      label: \"Marek\"\n      gemini_voice: Charon\n",
            "missing label": "tts:\n  voices:\n    bodi:\n      gemini_voice: Bodi\n",
            "blank label": "tts:\n  voices:\n    bodi:\n      label: \"  \"\n      gemini_voice: Bodi\n",
            "bad gemini voice": "tts:\n  voices:\n    bodi:\n      label: \"Bodi\"\n      gemini_voice: \"Bodi Voice!\"\n",
            "non-string style prompt": "tts:\n  voices:\n    bodi:\n      label: \"Bodi\"\n      gemini_voice: Bodi\n      style_prompt: 7\n",
            "too long style prompt": (
                "tts:\n  voices:\n    bodi:\n      label: \"Bodi\"\n      gemini_voice: Bodi\n"
                f"      style_prompt: \"{'x' * 601}\"\n"
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "broken.yaml"
            for name, body in cases.items():
                with self.subTest(name=name):
                    path.write_text(body, encoding="utf-8")
                    with self.assertRaises(TTSError):
                        load_tts_config(path)

    def test_default_voice_id_prefers_bodi_then_first_configured_voice(self):
        self.assertEqual(default_voice_id(None), "bodi")
        self.assertEqual(default_voice_id({"mako": {}, "bodi": {}}), "bodi")
        self.assertEqual(default_voice_id({"cruz": {}, "neno": {}}), "cruz")
        self.assertEqual(TTSConfig(voices={"mako": {"label": "M", "gemini_voice": "Mako", "style_prompt": ""}}).default_voice_id(), "mako")

    def test_gemini_contents_prefix_style_prompt_only_when_present(self):
        class RecordingModels:
            def __init__(self):
                self.requests = []
            def generate_content(self, **kwargs):
                self.requests.append(kwargs)
                part = SimpleNamespace(
                    inline_data=SimpleNamespace(data=bytes((1, 0)), mime_type="audio/L16;rate=24000")
                )
                return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
        models = RecordingModels()
        backend = object.__new__(GeminiTTSBackend)
        backend.client = SimpleNamespace(models=models)
        backend.max_retries = 0
        backend.retry_initial_delay_s = 0.01
        backend.retry_max_delay_s = 0.1
        backend.progress_callback = None
        backend.rate_limiter = RequestRateLimiter(clock=lambda: 0.0, sleep=lambda _delay: None)
        backend.max_requests_per_minute = 0
        with patch("photo_inventory.tts.call_with_retry", side_effect=lambda operation, **_kwargs: operation()):
            backend.generate_audio(
                model="tts-test", gemini_voice="Bodi", text="  Cześć \n w drodze! ",
                style_prompt="  Czytaj  spokojnie.  ",
            )
            backend.generate_audio(model="tts-test", gemini_voice="Cruz", text="  Cześć \n w drodze! ")
        self.assertEqual(
            models.requests[0]["contents"], "Czytaj spokojnie.\n\nCześć w drodze!",
            "style_prompt is prepended before the normalized narration",
        )
        self.assertEqual(
            models.requests[1]["contents"], "Cześć w drodze!",
            "raw voices send exactly the normalized text",
        )

    def test_default_voices_send_only_clean_narration_to_gemini(self):
        class RecordingModels:
            def __init__(self):
                self.requests = []
            def generate_content(self, **kwargs):
                self.requests.append(kwargs)
                part = SimpleNamespace(inline_data=SimpleNamespace(data=bytes((1, 0)), mime_type="audio/L16;rate=24000"))
                return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])
        models = RecordingModels()
        backend = object.__new__(GeminiTTSBackend)
        backend.client = SimpleNamespace(models=models)
        backend.max_retries = 0
        backend.retry_initial_delay_s = 0.01
        backend.retry_max_delay_s = 0.1
        backend.progress_callback = None
        backend.rate_limiter = RequestRateLimiter(clock=lambda: 0.0, sleep=lambda _delay: None)
        backend.max_requests_per_minute = 0
        defaults = load_tts_config("/does/not/exist/config.yaml")
        with patch("photo_inventory.tts.call_with_retry", side_effect=lambda operation, **_kwargs: operation()):
            for voice_id in ("bodi", "mako"):
                voice = defaults.voices[voice_id]
                backend.generate_audio(
                    model="tts-test", gemini_voice=voice["gemini_voice"],
                    text="  Ruszamy   \n dalej. ", style_prompt=voice["style_prompt"],
                )
        self.assertEqual(
            [request["contents"] for request in models.requests],
            ["Ruszamy dalej.", "Ruszamy dalej."],
            "an empty default style adds no prefix, separator or blank line",
        )

    def test_explicit_user_style_prompt_still_prefixes_the_narration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(
                'tts:\n  voices:\n    bodi:\n      label: "Bodi"\n      gemini_voice: Bodi\n'
                '      style_prompt: "Czytaj spokojnie:"\n',
                encoding="utf-8",
            )
            config = load_tts_config(path)
        style = config.voices["bodi"]["style_prompt"]
        self.assertEqual(style, "Czytaj spokojnie:")
        self.assertEqual(
            _tts_contents("  Ruszamy   dalej. ", style), "Czytaj spokojnie:\n\nRuszamy dalej.",
            "a style the user configured is still sent before the narration",
        )

    def test_cache_key_changes_with_style_prompt_and_keeps_legacy_payload(self):
        legacy = cache_key("tts-model", "Bodi", "Cześć podróżniku!")
        self.assertEqual(legacy, cache_key("tts-model", "Bodi", "Cześć podróżniku!", style_prompt=""))
        self.assertEqual(legacy, cache_key("tts-model", "Bodi", "Cześć podróżniku!", style_prompt="   "))
        styled = cache_key("tts-model", "Bodi", "Cześć podróżniku!", style_prompt="Czytaj spokojnie:")
        self.assertNotEqual(legacy, styled)
        self.assertEqual(
            styled,
            cache_key("tts-model", "Bodi", " Cześć  podróżniku! ", style_prompt="  Czytaj   spokojnie:  "),
        )
        self.assertNotEqual(styled, cache_key("tts-model", "Bodi", "Cześć podróżniku!", style_prompt="Czytaj wesoło:"))

    def test_prepare_tts_clip_forwards_style_prompt_and_regenerates_on_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            backend = FakeBackend()
            config = TTSConfig(voices={
                "bodi": {"label": "Bodi", "gemini_voice": "Bodi", "style_prompt": "Czytaj spokojnie:"},
                "cruz": {"label": "Cruz", "gemini_voice": "Cruz", "style_prompt": ""},
            })
            first = prepare_tts_clip("Cześć.", cache_dir=folder, voice_id="bodi", backend=backend, config=config)
            self.assertEqual(backend.calls[0][3], "Czytaj spokojnie:")
            raw = prepare_tts_clip("Cześć.", cache_dir=folder, voice_id="cruz", backend=backend, config=config)
            self.assertEqual(backend.calls[1][3], "")
            self.assertTrue(raw.generated)
            # The same voice id with a new instruction must not reuse the old WAV.
            restyled = prepare_tts_clip(
                "Cześć.", cache_dir=folder, voice_id="bodi", backend=backend,
                config=TTSConfig(voices={
                    "bodi": {"label": "Bodi", "gemini_voice": "Bodi", "style_prompt": "Czytaj wesoło:"},
                }),
            )
            self.assertTrue(restyled.generated)
            self.assertNotEqual(restyled.cache_key, first.cache_key)
            self.assertNotEqual(restyled.path, first.path)



class TtsParallelLimiterTests(unittest.TestCase):
    """Shared pacing, shared 429 cooldown, and max_workers validation for parallel voiceover."""

    class FakeClock:
        def __init__(self):
            self.now = 0.0
            self.sleeps = []

        def clock(self):
            return self.now

        def sleep(self, delay):
            self.sleeps.append(delay)
            self.now += delay

    def test_max_workers_defaults_to_one_and_accepts_one_to_eight(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text("tts:\n  voices:\n    bodi: {label: Bodi, gemini_voice: Bodi}\n", encoding="utf-8")
            self.assertEqual(load_tts_config(path).max_workers, 1)
            self.assertEqual(TTSConfig().max_workers, 1)
            for value in (1, 4, 8):
                path.write_text(f"tts:\n  max_workers: {value}\n", encoding="utf-8")
                self.assertEqual(load_tts_config(path).max_workers, value)

    def test_max_workers_rejects_out_of_range_bool_and_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            for raw in ("0", "9", "true", "'4'", "2.5"):
                path.write_text(f"tts:\n  max_workers: {raw}\n", encoding="utf-8")
                with self.assertRaisesRegex(TTSError, "max_workers"):
                    load_tts_config(path)

    def test_backoff_moves_the_shared_start_for_every_thread(self):
        fake = self.FakeClock()
        limiter = RequestRateLimiter(clock=fake.clock, sleep=fake.sleep)
        limiter.backoff(30.0)
        limiter.wait(9.0)  # another worker thread asks for a slot
        self.assertEqual(fake.sleeps, [30.0])

    def test_backoff_never_shortens_a_longer_pause(self):
        fake = self.FakeClock()
        limiter = RequestRateLimiter(clock=fake.clock, sleep=fake.sleep)
        limiter.backoff(30.0)
        limiter.backoff(5.0)
        limiter.wait(0)  # pacing disabled, but the 429 cooldown still applies
        self.assertEqual(fake.sleeps, [30.0])

    def test_backoff_rejects_invalid_delays(self):
        limiter = RequestRateLimiter(clock=lambda: 0.0, sleep=lambda _delay: None)
        for delay in (-1.0, float("nan"), True):
            with self.assertRaises(ValueError):
                limiter.backoff(delay)

    def test_429_retry_backs_off_the_shared_limiter_and_waits_for_it(self):
        class HttpFailure(Exception):
            code = 429
            response = SimpleNamespace(headers={})

        class FakeModels:
            calls = 0

            def generate_content(self, **_kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise HttpFailure("rate limited")
                part = SimpleNamespace(inline_data=SimpleNamespace(data=bytes((1, 0)), mime_type="audio/L16;rate=24000"))
                return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

        fake = self.FakeClock()
        limiter = RequestRateLimiter(clock=fake.clock, sleep=fake.sleep)
        backend = object.__new__(GeminiTTSBackend)
        backend.client = SimpleNamespace(models=FakeModels())
        backend.max_retries = 5
        backend.retry_initial_delay_s = 0.25
        backend.retry_max_delay_s = 4.0
        backend.progress_callback = None
        backend.rate_limiter = limiter
        backend.max_requests_per_minute = 9.0

        def retry_once(operation, **kwargs):
            try:
                return operation()
            except HttpFailure:
                kwargs["on_retry"](429, 1, 0.25)
                return operation()

        with patch("photo_inventory.tts.call_with_retry", side_effect=retry_once):
            audio, _mime = backend.generate_audio(model="tts-test", gemini_voice="Bodi", text="Próbka")
        self.assertEqual(audio, bytes((1, 0)))
        self.assertEqual(backend.client.models.calls, 2)
        # The retry waited exactly for the shared cooldown, not for a private 6.7 s pacing slot.
        self.assertEqual(fake.sleeps, [0.25])

    def test_cache_hit_does_not_call_the_rate_limiter(self):
        limiter = Mock(spec=RequestRateLimiter)
        backend = FakeBackend()
        config = TTSConfig(max_requests_per_minute=9.0)
        with tempfile.TemporaryDirectory() as temporary:
            first = prepare_tts_clip("Zapisany klip", cache_dir=temporary, backend=backend, config=config, rate_limiter=limiter)
            self.assertTrue(first.generated)
            self.assertEqual(limiter.wait.call_count, 1)
            cached = prepare_tts_clip("Zapisany klip", cache_dir=temporary, backend=backend, config=config, rate_limiter=limiter)
        self.assertTrue(cached.cached)
        self.assertEqual(limiter.wait.call_count, 1, "cache hits return without touching the shared schedule")
        self.assertEqual(len(backend.calls), 1)


class ConnectionClosedBeforeAudio(Exception):
    """Stands in for edge_tts.exceptions.ConnectionClosedBeforeAudio (matched by class name)."""


def fake_edge_module(outcomes: list):
    """Build a fake `edge_tts` module. Each Communicate attempt consumes one outcome:
    bytes -> one audio chunk, an exception instance -> raised from stream()."""
    calls: list[tuple[str, str]] = []

    class Communicate:
        def __init__(self, text: str, voice: str, **_kwargs):
            calls.append((text, voice))

        async def stream(self):
            outcome = outcomes[len(calls) - 1]
            if isinstance(outcome, BaseException):
                raise outcome
            yield {"type": "audio", "data": outcome}
            yield {"type": "SentenceBoundary", "data": {"text": "x"}}

    return SimpleNamespace(Communicate=Communicate), calls


def fake_ffmpeg(command, **kwargs):
    """Mock ffmpeg: writes a real 16-bit WAV to the output path (last argument)."""
    Path(command[-1]).write_bytes(wav_bytes([0] * 1200 + [500] * 4800 + [0] * 1200))
    return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")


class EdgeTtsTests(unittest.TestCase):
    def test_provider_defaults_to_gemini_and_rejects_unknown_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text(
                'tts:\n  voices:\n    old:\n      label: "Stary"\n      gemini_voice: Cruz\n', encoding="utf-8",
            )
            self.assertEqual(load_tts_config(path).voices["old"]["provider"], "gemini")
            path.write_text(
                'tts:\n  voices:\n    x:\n      label: "X"\n      provider: azure\n      voice_name: pl-PL-MarekNeural\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(TTSError, "provider"):
                load_tts_config(path)
            path.write_text(
                'tts:\n  voices:\n    x:\n      label: "X"\n      provider: edge\n', encoding="utf-8",
            )
            with self.assertRaisesRegex(TTSError, "voice_name"):
                load_tts_config(path)

    def test_builtin_catalog_contains_free_edge_voices_and_gemini_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text("tts: {}\n", encoding="utf-8")
            voices = load_tts_config(path).voices
        self.assertEqual(voices["marek"]["provider"], "edge")
        self.assertEqual(voices["marek"]["voice_name"], "pl-PL-MarekNeural")
        self.assertEqual(voices["zofia"]["voice_name"], "pl-PL-ZofiaNeural")
        self.assertIn("Edge", voices["marek"]["label"])
        self.assertEqual(voices["bodi"]["provider"], "gemini")
        self.assertEqual(default_voice_id(voices), "bodi")

    def test_cache_keys_keep_gemini_layout_and_separate_edge_voices(self):
        gemini = {"label": "B", "provider": "gemini", "gemini_voice": "Bodi", "voice_name": "", "style_prompt": ""}
        self.assertEqual(voice_cache_key("model-a", gemini, "Cześć."), cache_key("model-a", "Bodi", "Cześć."))
        marek = VOICE_PRESETS["marek"]
        zofia = VOICE_PRESETS["zofia"]
        edge_key = voice_cache_key("model-a", marek, "Cześć.")
        self.assertEqual(edge_key, voice_cache_key("model-b", marek, "Cześć."))  # Gemini model is irrelevant
        self.assertNotEqual(edge_key, voice_cache_key("model-a", zofia, "Cześć."))
        self.assertNotEqual(edge_key, cache_key("model-a", "Bodi", "Cześć."))
        self.assertEqual(voice_provider(marek), "edge")
        self.assertEqual(voice_provider({"gemini_voice": "Bodi"}), "gemini")

    def test_edge_backend_converts_mp3_to_wav_and_returns_audio_wav(self):
        module, calls = fake_edge_module([b"mp3-bytes"])
        ffmpeg_runs = []

        def run(command, **kwargs):
            ffmpeg_runs.append((command, kwargs))
            return fake_ffmpeg(command, **kwargs)

        with patch.dict(sys.modules, {"edge_tts": module}), \
                patch("photo_inventory.tts.subprocess.run", side_effect=run):
            payload, mime = EdgeTTSBackend(ffmpeg_path="/mock/ffmpeg", sleep=lambda _s: None).generate_audio(
                model="ignored", gemini_voice="pl-PL-MarekNeural", text="Cześć.", style_prompt="ignored",
            )
        self.assertEqual(mime, "audio/wav")
        self.assertTrue(payload.startswith(b"RIFF"))
        self.assertEqual(calls, [("Cześć.", "pl-PL-MarekNeural")])
        command, kwargs = ffmpeg_runs[0]
        self.assertEqual(command[0], "/mock/ffmpeg")
        self.assertIn("pipe:0", command)
        self.assertEqual(kwargs["input"], b"mp3-bytes")
        self.assertEqual(kwargs["timeout"], 60.0)
        self.assertFalse(Path(command[-1]).exists())  # temp WAV is always removed

    def test_edge_backend_retries_transient_drop_then_succeeds_on_second_attempt(self):
        module, calls = fake_edge_module([ConnectionClosedBeforeAudio("1006"), b"mp3"])
        sleeps: list[float] = []
        notices: list[str] = []
        backend = EdgeTTSBackend(
            ffmpeg_path="/mock/ffmpeg", sleep=sleeps.append, progress_callback=notices.append,
        )
        with patch.dict(sys.modules, {"edge_tts": module}), \
                patch("photo_inventory.tts.subprocess.run", side_effect=fake_ffmpeg):
            payload, _mime = backend.generate_audio(model="", gemini_voice="pl-PL-MarekNeural", text="Cześć.")
        self.assertTrue(payload.startswith(b"RIFF"))
        self.assertEqual(len(calls), 2)
        self.assertEqual(sleeps, [1.0])
        self.assertEqual(len(notices), 1)

    def test_edge_backend_gives_up_after_four_attempts_with_backoff(self):
        module, calls = fake_edge_module([ConnectionClosedBeforeAudio("1006")] * 4)
        sleeps: list[float] = []
        backend = EdgeTTSBackend(ffmpeg_path="/mock/ffmpeg", sleep=sleeps.append)
        with patch.dict(sys.modules, {"edge_tts": module}):
            with self.assertRaisesRegex(TTSError, "4 próbach"):
                backend.generate_audio(model="", gemini_voice="pl-PL-MarekNeural", text="Cześć.")
        self.assertEqual(len(calls), 4)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])

    def test_edge_backend_does_not_retry_unexpected_errors(self):
        module, calls = fake_edge_module([ValueError("boom")])
        sleeps: list[float] = []
        backend = EdgeTTSBackend(ffmpeg_path="/mock/ffmpeg", sleep=sleeps.append)
        with patch.dict(sys.modules, {"edge_tts": module}):
            with self.assertRaisesRegex(TTSError, "ValueError"):
                backend.generate_audio(model="", gemini_voice="pl-PL-MarekNeural", text="Cześć.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(sleeps, [])

    def test_edge_backend_reports_missing_package_with_install_hint(self):
        with patch.dict(sys.modules, {"edge_tts": None}):
            with self.assertRaisesRegex(TTSError, "pip install edge-tts"):
                EdgeTTSBackend(ffmpeg_path="/mock/ffmpeg").generate_audio(
                    model="", gemini_voice="pl-PL-MarekNeural", text="Cześć.",
                )

    def test_edge_backend_requires_ffmpeg_for_wav_conversion(self):
        module, _calls = fake_edge_module([b"mp3"])
        with patch.dict(sys.modules, {"edge_tts": module}), patch("photo_inventory.tts.shutil.which", return_value=None):
            with self.assertRaisesRegex(TTSError, "FFmpeg"):
                EdgeTTSBackend().generate_audio(model="", gemini_voice="pl-PL-MarekNeural", text="Cześć.")

    def test_prepare_edge_clip_needs_no_gemini_key_or_rate_limiter_and_caches(self):
        module, calls = fake_edge_module([b"mp3"])
        limiter = Mock()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = TTSConfig(voices={
                "marek": {
                    "label": "Marek", "provider": "edge", "gemini_voice": "", "voice_name": "pl-PL-MarekNeural",
                    "style_prompt": "Czytaj wesoło:",
                },
            })
            with patch.dict(sys.modules, {"edge_tts": module}), \
                    patch("photo_inventory.tts.subprocess.run", side_effect=fake_ffmpeg):
                first = prepare_tts_clip(
                    "Cześć.", cache_dir=folder, voice_id="marek", config=config,
                    api_key_loader=lambda: (_ for _ in ()).throw(AssertionError("no key for edge")),
                    ffmpeg_path="/mock/ffmpeg", rate_limiter=limiter,
                )
                second = prepare_tts_clip(
                    "Cześć.", cache_dir=folder, voice_id="marek", config=config,
                    api_key_loader=lambda: (_ for _ in ()).throw(AssertionError("no key for edge")),
                    ffmpeg_path="/mock/ffmpeg", rate_limiter=limiter,
                )
                self.assertTrue(_valid_wav(first.path))
                self.assertEqual(first.path, second.path)
        limiter.wait.assert_not_called()
        self.assertTrue(first.generated)
        self.assertEqual(calls, [("Cześć.", "pl-PL-MarekNeural")])  # style_prompt never reaches Edge
        self.assertEqual(first.cache_key, voice_cache_key("model", config.voices["marek"], "Cześć."))
        self.assertTrue(second.cached)
        self.assertFalse(second.generated)


if __name__ == "__main__":
    unittest.main()
