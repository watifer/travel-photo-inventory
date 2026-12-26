"""Google Cloud Chirp 3: HD and ElevenLabs TTS backends, tested with a mocked HTTP opener.

No real keys or network are used. Secrets are fake strings that must never appear in error messages.
"""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
import urllib.error
import wave
from pathlib import Path
from unittest.mock import patch

from photo_inventory import tts
from photo_inventory.creator_web import CreatorApp, _env_file_text
from photo_inventory.tts import (
    DEFAULT_ELEVENLABS_MODEL,
    ELEVENLABS_TTS_URL,
    GOOGLE_CLOUD_TTS_URL,
    ElevenLabsTtsBackend,
    GoogleCloudTtsBackend,
    TTSError,
    canonical_factor,
    cloud_api_key_status,
    load_cloud_api_key,
    load_tts_config,
    preflight_tts_clip,
    prepare_tts_clip,
    voice_cache_key,
)

GOOGLE_FAKE_KEY = "AIzaFAKEGOOGLEKEY0123456789"
ELEVEN_FAKE_KEY = "sk_fakeelevenlabskey0123456789"
TEXT = "Dzień dobry, to jest krótki test lektora."


def _wav_bytes(seconds: float = 0.4, rate: int = 24_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x10\x20" * int(rate * seconds))
    return buffer.getvalue()


class _Response:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> bool:
        return False


class FakeOpener:
    """Records requests and returns queued bodies; an Exception item is raised instead."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append((request, timeout))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Response(item)


def _http_error(status: int, body: bytes = b"{}") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid/tts", status, "error", None, io.BytesIO(body))


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate_audio(self, *, model, gemini_voice, text, style_prompt=""):
        self.calls.append({"model": model, "voice": gemini_voice, "text": text, "style": style_prompt})
        return _wav_bytes(), "audio/wav"


def _headers(request) -> dict[str, str]:
    return {key.casefold(): value for key, value in request.header_items()}


class GoogleCloudBackendTests(unittest.TestCase):
    def test_request_carries_key_in_header_and_chirp_voice_linear16(self):
        response = json.dumps({"audioContent": base64.b64encode(_wav_bytes()).decode("ascii")}).encode()
        opener = FakeOpener([response])
        backend = GoogleCloudTtsBackend(GOOGLE_FAKE_KEY, opener=opener, sleep=lambda _s: None)
        audio, mime = backend.generate_audio(model="ignored", gemini_voice="pl-PL-Chirp3-HD-Iapetus", text=TEXT)
        request, _timeout = opener.requests[0]
        self.assertEqual(request.full_url, GOOGLE_CLOUD_TTS_URL)
        self.assertNotIn(GOOGLE_FAKE_KEY, request.full_url, "the key must travel in the header, never in the URL")
        headers = _headers(request)
        self.assertEqual(headers["x-goog-api-key"], GOOGLE_FAKE_KEY)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["voice"], {"languageCode": "pl-PL", "name": "pl-PL-Chirp3-HD-Iapetus"})
        self.assertEqual(body["audioConfig"], {"audioEncoding": "LINEAR16", "sampleRateHertz": 24000})
        self.assertEqual(body["input"], {"text": TEXT})
        self.assertEqual(mime, "audio/wav")
        self.assertTrue(audio.startswith(b"RIFF"))

    def test_raw_pcm_response_is_labelled_as_l16_at_the_requested_rate(self):
        raw = b"\x01\x00" * 100
        opener = FakeOpener([json.dumps({"audioContent": base64.b64encode(raw).decode("ascii")}).encode()])
        backend = GoogleCloudTtsBackend(GOOGLE_FAKE_KEY, opener=opener, sleep=lambda _s: None)
        audio, mime = backend.generate_audio(model="x", gemini_voice="pl-PL-Chirp3-HD-Iapetus", text=TEXT)
        self.assertEqual(audio, raw)
        self.assertEqual(mime, "audio/L16;rate=24000")

    def test_403_message_is_polish_and_never_contains_the_key(self):
        leaked = f'{{"error": {{"message": "API key {GOOGLE_FAKE_KEY} is not allowed"}}}}'.encode()
        opener = FakeOpener([_http_error(403, leaked)])
        backend = GoogleCloudTtsBackend(GOOGLE_FAKE_KEY, opener=opener, sleep=lambda _s: None)
        with self.assertRaises(TTSError) as caught:
            backend.generate_audio(model="x", gemini_voice="pl-PL-Chirp3-HD-Iapetus", text=TEXT)
        message = str(caught.exception)
        self.assertIn("Cloud Text-to-Speech API", message)
        self.assertIn("⚙ Ustawieniach", message)
        self.assertIn("403", message)
        self.assertNotIn(GOOGLE_FAKE_KEY, message)
        self.assertEqual(len(opener.requests), 1, "403 is not retried")

    def test_429_is_retried_with_backoff_then_reported_without_secrets(self):
        opener = FakeOpener([_http_error(429), _http_error(429), _http_error(429), _http_error(429)])
        sleeps: list[float] = []
        backend = GoogleCloudTtsBackend(GOOGLE_FAKE_KEY, opener=opener, sleep=sleeps.append)
        with self.assertRaises(TTSError) as caught:
            backend.generate_audio(model="x", gemini_voice="pl-PL-Chirp3-HD-Iapetus", text=TEXT)
        self.assertEqual(len(opener.requests), tts.CLOUD_TTS_ATTEMPTS)
        self.assertEqual(sleeps, [1.0, 2.0, 4.0])
        self.assertIn("429", str(caught.exception))
        self.assertNotIn(GOOGLE_FAKE_KEY, str(caught.exception))


class ElevenLabsBackendTests(unittest.TestCase):
    def test_request_uses_voice_path_mp3_output_model_and_key_header(self):
        opener = FakeOpener([b"ID3-fake-mp3-bytes"])
        backend = ElevenLabsTtsBackend(
            ELEVEN_FAKE_KEY, ffmpeg_path="/usr/bin/ffmpeg", opener=opener, sleep=lambda _s: None,
        )
        with patch.object(tts, "_mp3_to_wav", return_value=_wav_bytes()) as convert:
            audio, mime = backend.generate_audio(
                model="eleven_v4", gemini_voice="JsPXBLhsaFq5U0w7v2XG", text=TEXT,
            )
        request, _timeout = opener.requests[0]
        self.assertEqual(
            request.full_url,
            ELEVENLABS_TTS_URL.format(voice_id="JsPXBLhsaFq5U0w7v2XG"),
        )
        self.assertIn("output_format=mp3_44100_128", request.full_url)
        self.assertNotIn(ELEVEN_FAKE_KEY, request.full_url)
        headers = _headers(request)
        self.assertEqual(headers["xi-api-key"], ELEVEN_FAKE_KEY)
        self.assertEqual(headers["accept"], "audio/mpeg")
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body, {"text": TEXT, "model_id": "eleven_v4"})
        self.assertEqual(convert.call_args.kwargs["sample_rate"], 24_000)
        self.assertEqual(mime, "audio/wav")
        self.assertTrue(audio.startswith(b"RIFF"))

    def test_401_and_402_messages_are_actionable_and_keyless(self):
        opener = FakeOpener([_http_error(401, f'{{"detail": "{ELEVEN_FAKE_KEY} invalid"}}'.encode())])
        backend = ElevenLabsTtsBackend(ELEVEN_FAKE_KEY, ffmpeg_path="/usr/bin/ffmpeg", opener=opener, sleep=lambda _s: None)
        with self.assertRaises(TTSError) as unauthorized:
            backend.generate_audio(model="eleven_v4", gemini_voice="JsPXBLhsaFq5U0w7v2XG", text=TEXT)
        self.assertIn("Text to Speech", str(unauthorized.exception))
        self.assertNotIn(ELEVEN_FAKE_KEY, str(unauthorized.exception))

        opener = FakeOpener([_http_error(402)])
        backend = ElevenLabsTtsBackend(ELEVEN_FAKE_KEY, ffmpeg_path="/usr/bin/ffmpeg", opener=opener, sleep=lambda _s: None)
        with self.assertRaises(TTSError) as quota:
            backend.generate_audio(model="eleven_v4", gemini_voice="JsPXBLhsaFq5U0w7v2XG", text=TEXT)
        self.assertIn("limit znaków", str(quota.exception))
        self.assertEqual(len(opener.requests), 1, "402 is not retried")


class CacheAndRoutingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_tts_config("/does/not/exist/config.yaml")
        self.temp = tempfile.TemporaryDirectory()
        self.cache = Path(self.temp.name) / "tts_cache"

    def tearDown(self):
        self.temp.cleanup()

    def test_cache_key_changes_with_elevenlabs_model_but_not_with_gemini_model(self):
        voice = self.config.voices["daw_czyta"]
        turbo = voice_cache_key("gemini-x", voice, TEXT, elevenlabs_model="eleven_v4_turbo")
        expressive = voice_cache_key("gemini-x", voice, TEXT, elevenlabs_model="eleven_v4")
        self.assertNotEqual(turbo, expressive)
        self.assertEqual(turbo, voice_cache_key("gemini-y", voice, TEXT, elevenlabs_model="eleven_v4_turbo"))
        chirp = self.config.voices["iapetus"]
        self.assertEqual(
            voice_cache_key("gemini-x", chirp, TEXT, elevenlabs_model="eleven_v4"),
            voice_cache_key("gemini-x", chirp, TEXT, elevenlabs_model="eleven_v4_turbo"),
            "the Google Cloud key does not depend on the ElevenLabs model",
        )
        self.assertNotEqual(turbo, voice_cache_key("gemini-x", chirp, TEXT))

    def test_base_clip_is_generated_once_and_then_read_from_cache(self):
        backend = FakeBackend()
        first = prepare_tts_clip(TEXT, cache_dir=self.cache, voice_id="iapetus", config=self.config, backend=backend)
        second = prepare_tts_clip(TEXT, cache_dir=self.cache, voice_id="iapetus", config=self.config, backend=backend)
        self.assertEqual(len(backend.calls), 1)
        self.assertTrue(first.generated)
        self.assertTrue(second.cached)
        self.assertEqual(backend.calls[0]["voice"], "pl-PL-Chirp3-HD-Iapetus")
        self.assertEqual(backend.calls[0]["style"], "", "cloud voices never receive a style prompt")

    def test_elevenlabs_clip_passes_the_configured_model_to_the_backend(self):
        backend = FakeBackend()
        prepare_tts_clip(TEXT, cache_dir=self.cache, voice_id="daw_czyta", config=self.config, backend=backend)
        self.assertEqual(backend.calls[0]["model"], DEFAULT_ELEVENLABS_MODEL)
        self.assertEqual(backend.calls[0]["voice"], "JsPXBLhsaFq5U0w7v2XG")

    def test_force_refresh_regenerates_base_and_drops_tempo_variants(self):
        backend = FakeBackend()
        prepare_tts_clip(TEXT, cache_dir=self.cache, voice_id="daw_czyta", config=self.config, backend=backend)
        key = voice_cache_key(
            self.config.model, self.config.voices["daw_czyta"], TEXT, elevenlabs_model=self.config.elevenlabs_model,
        )
        stale = self.cache / f"{key}_atempo_{canonical_factor(0.9)}.wav"
        stale.write_bytes(b"stale")
        prepare_tts_clip(
            TEXT, cache_dir=self.cache, voice_id="daw_czyta", config=self.config, backend=backend, force_refresh=True,
        )
        self.assertEqual(len(backend.calls), 2, "force refresh asks the provider for a new take")
        self.assertFalse(stale.exists(), "tempo variants of the previous take are removed")

    def test_preflight_without_key_points_to_settings_and_never_calls_the_provider(self):
        with patch.object(tts, "_secret_value", return_value=""):
            with self.assertRaises(TTSError) as caught:
                preflight_tts_clip(TEXT, cache_dir=self.cache, voice_id="daw_czyta", config=self.config)
        self.assertIn("⚙ Ustawieniach", str(caught.exception))
        with patch.object(tts, "_secret_value", return_value=""):
            with self.assertRaises(TTSError):
                load_cloud_api_key("google_cloud")

    def test_cached_clip_needs_no_key(self):
        backend = FakeBackend()
        prepare_tts_clip(TEXT, cache_dir=self.cache, voice_id="iapetus", config=self.config, backend=backend)
        with patch.object(tts, "_secret_value", return_value=""):
            preflight = preflight_tts_clip(TEXT, cache_dir=self.cache, voice_id="iapetus", config=self.config)
        self.assertTrue(preflight.base_cached)
        self.assertFalse(preflight.requires_api)

    def test_key_status_is_masked(self):
        with patch.object(tts, "_secret_value", return_value=GOOGLE_FAKE_KEY):
            status = cloud_api_key_status("google_cloud")
        self.assertEqual(status, {"set": True, "masked": "••••6789"})
        self.assertNotIn(GOOGLE_FAKE_KEY, json.dumps(status))
        with patch.object(tts, "_secret_value", return_value=""):
            self.assertEqual(cloud_api_key_status("elevenlabs"), {"set": False, "masked": None})


class VoiceCatalogTests(unittest.TestCase):
    def test_built_in_cloud_voices_are_in_the_default_catalog(self):
        config = load_tts_config("/does/not/exist/config.yaml")
        self.assertEqual(config.voices["iapetus"]["provider"], "google_cloud")
        self.assertEqual(config.voices["iapetus"]["remote_voice"], "pl-PL-Chirp3-HD-Iapetus")
        self.assertEqual(config.voices["iapetus"]["language_code"], "pl-PL")
        self.assertEqual(config.voices["iapetus"]["label"], "Iapetus (Google Cloud Chirp 3 HD)")
        self.assertEqual(config.voices["daw_czyta"]["provider"], "elevenlabs")
        self.assertEqual(config.voices["daw_czyta"]["remote_voice"], "JsPXBLhsaFq5U0w7v2XG")
        self.assertEqual(config.voices["daw_czyta"]["label"], "Daw czyta (ElevenLabs)")
        self.assertEqual(config.elevenlabs_model, "eleven_v4_turbo")

    def test_config_with_own_voices_keeps_builtins_and_accepts_new_cloud_voices(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.yaml"
            path.write_text(
                "tts:\n"
                "  elevenlabs_model: eleven_multilingual_v2\n"
                "  voices:\n"
                "    moj:\n      label: \"Mój\"\n      gemini_voice: Kore\n"
                "    chirp_kore:\n      label: \"Kore Chirp\"\n      provider: google_cloud\n"
                "      remote_voice: pl-PL-Chirp3-HD-Kore\n"
                "    eleven_inny:\n      label: \"Inny\"\n      provider: elevenlabs\n"
                "      remote_voice: AbCdEf1234567890XyZ\n",
                encoding="utf-8",
            )
            config = load_tts_config(path)
        self.assertEqual(list(config.voices), ["moj", "chirp_kore", "eleven_inny", "iapetus", "daw_czyta"])
        self.assertEqual(config.voices["chirp_kore"]["remote_voice"], "pl-PL-Chirp3-HD-Kore")
        self.assertEqual(config.voices["eleven_inny"]["remote_voice"], "AbCdEf1234567890XyZ")
        self.assertEqual(config.elevenlabs_model, "eleven_multilingual_v2")

    def test_invalid_cloud_voice_entries_are_rejected(self):
        bad_entries = {
            "google bad": "tts:\n  voices:\n    x:\n      label: X\n      provider: google_cloud\n      remote_voice: 'pl PL bad'\n",
            "google lang": "tts:\n  voices:\n    x:\n      label: X\n      provider: google_cloud\n"
                           "      remote_voice: pl-PL-Chirp3-HD-Kore\n      language_code: en-US\n",
            "eleven short": "tts:\n  voices:\n    x:\n      label: X\n      provider: elevenlabs\n      remote_voice: abc\n",
            "bad model": "tts:\n  elevenlabs_model: 'Bad Model!'\n",
        }
        for name, document in bad_entries.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "config.yaml"
                path.write_text(document, encoding="utf-8")
                with self.assertRaises(TTSError):
                    load_tts_config(path)


class SettingsHelpersTests(unittest.TestCase):
    def test_env_writer_replaces_removes_and_appends_without_touching_other_lines(self):
        existing = "# moje klucze\nGEMINI_API_KEY=gemini-old-value\nOTHER=1\n"
        updated = _env_file_text(existing, {"ELEVENLABS_API_KEY": "el-new-value", "GEMINI_API_KEY": None})
        self.assertIn("# moje klucze", updated)
        self.assertIn("OTHER=1", updated)
        self.assertIn("ELEVENLABS_API_KEY=el-new-value", updated)
        self.assertNotIn("GEMINI_API_KEY", updated)
        replaced = _env_file_text(updated, {"ELEVENLABS_API_KEY": "el-second-value"})
        self.assertEqual(replaced.count("ELEVENLABS_API_KEY="), 1)
        self.assertIn("ELEVENLABS_API_KEY=el-second-value", replaced)


class CreatorSettingsCloudTests(unittest.TestCase):
    """Settings window API: keys go to .env, config.yaml gets only the model, the UI sees masked status."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.app = CreatorApp(self.root)
        self.env_path = self.app.repo_root / ".env"
        # The TTS key reader resolves the repository .env; point it at this test's root.
        self.patch = patch("photo_inventory.ai.config.repository_root", return_value=self.app.repo_root)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def test_keys_are_saved_to_env_masked_in_settings_and_cleared(self):
        settings = self.app.save_settings({
            "google_cloud_api_key": GOOGLE_FAKE_KEY,
            "elevenlabs_api_key": ELEVEN_FAKE_KEY,
            "elevenlabs_model": "eleven_v4",
        })
        self.assertEqual(settings["google_cloud_key"], {"set": True, "masked": "••••6789"})
        self.assertEqual(settings["elevenlabs_key"]["masked"], "••••6789")
        self.assertNotIn(GOOGLE_FAKE_KEY, json.dumps(settings))
        self.assertNotIn(ELEVEN_FAKE_KEY, json.dumps(settings))
        self.assertEqual(settings["elevenlabs_model"], "eleven_v4")
        self.assertEqual(settings["elevenlabs_models"], list(tts.ELEVENLABS_MODEL_CHOICES))
        env_text = self.env_path.read_text(encoding="utf-8")
        self.assertIn(f"GOOGLE_CLOUD_TTS_API_KEY={GOOGLE_FAKE_KEY}", env_text)
        self.assertIn(f"ELEVENLABS_API_KEY={ELEVEN_FAKE_KEY}", env_text)
        config_text = self.app.config_path.read_text(encoding="utf-8")
        self.assertNotIn(GOOGLE_FAKE_KEY, config_text, "keys never go to config.yaml")
        self.assertNotIn(ELEVEN_FAKE_KEY, config_text)
        self.assertIn("elevenlabs_model: eleven_v4", config_text)

        cleared = self.app.save_settings({"clear_provider_key": "elevenlabs"})
        self.assertEqual(cleared["elevenlabs_key"], {"set": False, "masked": None})
        self.assertNotIn("ELEVENLABS_API_KEY", self.env_path.read_text(encoding="utf-8"))
        self.assertEqual(cleared["google_cloud_key"]["masked"], "••••6789", "other keys are untouched")

    def test_invalid_model_and_key_format_are_refused(self):
        with self.assertRaises(ValueError):
            self.app.save_settings({"elevenlabs_model": "not-a-model"})
        with self.assertRaises(ValueError):
            self.app.save_settings({"google_cloud_api_key": "short"})
        with self.assertRaises(ValueError):
            self.app.save_settings({"clear_provider_key": "openai"})
        self.assertFalse(self.env_path.exists(), "a refused save writes nothing")


class TtsCloudUiTests(unittest.TestCase):
    def test_settings_window_has_cloud_key_fields_and_model_selector(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        for marker in (
            'id="googleTtsKey"', 'id="elevenlabsKey"', 'id="clearGoogleTtsKey"', 'id="clearElevenlabsKey"',
            'id="elevenlabsModel"', "eleven_v4_turbo", "eleven_flash_v2_5", "clear_provider_key",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, html)


if __name__ == "__main__":
    unittest.main()
