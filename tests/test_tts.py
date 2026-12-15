from __future__ import annotations

import io
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from photo_inventory.ai.client import AiError
from photo_inventory.tts import (
    GeminiTTSBackend,
    RequestRateLimiter,
    TTSError,
    TTSConfig,
    _cache_paths,
    _valid_wav,
    _write_wav_atomic,
    cache_key,
    canonical_factor,
    decode_audio,
    is_spoken_scene,
    load_tts_config,
    normalize_text,
    preflight_tts_clip,
    prepare_tts_clip,
    trim_and_normalize,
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

    def generate_audio(self, *, model: str, gemini_voice: str, text: str):
        self.calls.append((model, gemini_voice, text))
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
        self.assertEqual(config.voices["marek"]["gemini_voice"], "Charon")
        self.assertEqual(config.voices["piotr"]["gemini_voice"], "Orus")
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
            key = cache_key("gemini-2.5-flash-preview-tts", "Charon", "Cześć.")
            base, _ = _cache_paths(folder, key, 1.0)
            _write_wav_atomic(base, [500] * 240, 24000)
            with patch("photo_inventory.tts.shutil.which", return_value=None):
                check = preflight_tts_clip(
                    "Cześć.", cache_dir=folder, config=TTSConfig(),
                    api_key_loader=lambda: (_ for _ in ()).throw(AssertionError("should not request key")),
                )
            self.assertTrue(check.final_cached)
            self.assertFalse(check.requires_api)
            self.assertFalse(check.requires_ffmpeg)

    def test_split_preflight_base_cache_tempo_needs_ffmpeg_but_not_api(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            key = cache_key("gemini-2.5-flash-preview-tts", "Charon", "Cześć.")
            base, final = _cache_paths(folder, key, 0.9)
            _write_wav_atomic(base, [500] * 240, 24000)
            check = preflight_tts_clip(
                "Cześć.", cache_dir=folder, speed="slow", ffmpeg_path="/mock/ffmpeg",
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


if __name__ == "__main__":
    unittest.main()
