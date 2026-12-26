"""Offline-testable Gemini TTS, PCM normalization, and private atomic clip cache."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from .ai.client import AiError, call_with_retry, http_status_code
from .ai.config import load_api_key

PROMPT_VERSION = "v2"
CLOUD_PROVIDERS = ("google_cloud", "elevenlabs")
VOICE_PROVIDERS = ("gemini", "edge", *CLOUD_PROVIDERS)
GOOGLE_CLOUD_VOICE_RE = re.compile(r"^[a-z]{2,3}-[A-Z]{2}-[A-Za-z0-9-]{1,40}$", flags=re.ASCII)
ELEVENLABS_VOICE_RE = re.compile(r"^[A-Za-z0-9]{8,40}$", flags=re.ASCII)
ELEVENLABS_MODEL_RE = re.compile(r"^[a-z0-9_.-]{3,60}$", flags=re.ASCII)
DEFAULT_ELEVENLABS_MODEL = "eleven_v4_turbo"
ELEVENLABS_MODEL_CHOICES = ("eleven_v4_turbo", "eleven_v4", "eleven_multilingual_v2", "eleven_flash_v2_5")
GOOGLE_CLOUD_TTS_MODEL_TAG = "chirp3-hd"
GOOGLE_CLOUD_TTS_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128"
CLOUD_TTS_ATTEMPTS = 4
CLOUD_TTS_RETRY_DELAYS_S = (1.0, 2.0, 4.0)
CLOUD_TTS_TIMEOUT_S = 60.0
CLOUD_TTS_KEY_ENV = {"google_cloud": "GOOGLE_CLOUD_TTS_API_KEY", "elevenlabs": "ELEVENLABS_API_KEY"}
# Built-in cloud voices: they stay in every catalog, even when config.yaml lists its own voices.
BUILTIN_CLOUD_VOICE_IDS = ("iapetus", "daw_czyta")
EDGE_VOICE_RE = re.compile(r"^[a-z]{2,3}-[A-Za-z]{2,4}-[A-Za-z0-9]{1,40}$", flags=re.ASCII)
EDGE_TTS_ATTEMPTS = 4
EDGE_TTS_RETRY_DELAYS_S = (1.0, 2.0, 4.0)
EDGE_TTS_TIMEOUT_S = 60.0
# Class names from edge_tts.exceptions that mean "the service dropped the stream, try again".
EDGE_TTS_TRANSIENT_ERRORS = frozenset({"ConnectionClosedBeforeAudio", "NoAudioReceived", "IncompleteAudio", "WebSocketError"})
DEFAULT_SAMPLE_RATE = 24_000
DEFAULT_VOICE_ID = "bodi"
VOICE_ID_RE = re.compile(r"^[a-z0-9_-]{1,32}$", flags=re.ASCII)
GEMINI_VOICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$", flags=re.ASCII)
MAX_STYLE_PROMPT_CHARS = 600
# `style_prompt` is optional and empty by default: the TTS model can read a
# style instruction aloud when a caption is very short, so the built-in voices
# send only the clean narration. Users opt in with `tts.voices.<id>.style_prompt`.
VOICE_PRESETS = {
    "bodi": {"label": "Bodi (głęboki, dokumentalny)", "gemini_voice": "Bodi", "style_prompt": ""},
    "cruz": {"label": "Cruz (głęboki, naturalny)", "gemini_voice": "Cruz", "style_prompt": ""},
    "neno": {"label": "Neno (głęboki, aksamitny)", "gemini_voice": "Neno", "style_prompt": ""},
    "mako": {"label": "Mako (żartobliwy, lekki)", "gemini_voice": "Mako", "style_prompt": ""},
    # Free Microsoft Edge voices: no Gemini key, no 10 RPM / 100 RPD quota. Backup only.
    "marek": {"label": "Marek (Edge — backup bez limitu)", "provider": "edge", "voice_name": "pl-PL-MarekNeural", "style_prompt": ""},
    "zofia": {"label": "Zofia (Edge — backup bez limitu)", "provider": "edge", "voice_name": "pl-PL-ZofiaNeural", "style_prompt": ""},
    # Google Cloud Chirp 3: HD (REST, klucz GOOGLE_CLOUD_TTS_API_KEY w .env).
    "iapetus": {"label": "Iapetus (Google Cloud Chirp 3 HD)", "provider": "google_cloud",
                "remote_voice": "pl-PL-Chirp3-HD-Iapetus", "language_code": "pl-PL", "style_prompt": ""},
    # ElevenLabs (REST, klucz ELEVENLABS_API_KEY w .env).
    "daw_czyta": {"label": "Daw czyta (ElevenLabs)", "provider": "elevenlabs",
                  "remote_voice": "JsPXBLhsaFq5U0w7v2XG", "style_prompt": ""},
}
SPEED_PRESETS = {
    "slow": {"label": "Trochę wolniej", "factor": 0.90},
    "normal": {"label": "Normalna", "factor": 1.00},
    "fast": {"label": "Trochę szybciej", "factor": 1.12},
}


class TTSError(ValueError):
    """Safe, Polish-facing speech synthesis/cache error."""


class RequestRateLimiter:
    """Shared pacing for every worker thread, with a cooldown after HTTP 429.

    `wait()` reserves the next start slot under one lock, so threads queue up
    instead of bursting. `backoff()` moves every thread's next start later, so a
    429 slows the whole pool, not only the thread that received it.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed: float | None = None
        self._cooldown_until: float | None = None

    def wait(self, requests_per_minute: float) -> None:
        if (
            isinstance(requests_per_minute, bool)
            or not isinstance(requests_per_minute, (int, float))
            or not math.isfinite(float(requests_per_minute))
            or requests_per_minute < 0
        ):
            raise ValueError("requests_per_minute must be a finite number >= 0")
        with self._lock:
            now = self._clock()
            if requests_per_minute == 0:
                # Pacing is off, but a 429 cooldown still applies to every thread.
                allowed_at = now if self._cooldown_until is None else max(now, self._cooldown_until)
            else:
                interval = 60.0 / float(requests_per_minute)
                allowed_at = now if self._next_allowed is None else max(now, self._next_allowed)
                self._next_allowed = allowed_at + interval
        delay = allowed_at - now
        if delay > 0:
            self._sleep(delay)

    def backoff(self, delay_s: float) -> None:
        """Move the shared next start to at least now + delay_s; never shorten a longer pause."""
        if (
            isinstance(delay_s, bool)
            or not isinstance(delay_s, (int, float))
            or not math.isfinite(float(delay_s))
            or delay_s < 0
        ):
            raise ValueError("delay_s must be a finite number >= 0")
        with self._lock:
            until = self._clock() + float(delay_s)
            self._cooldown_until = until if self._cooldown_until is None else max(self._cooldown_until, until)
            self._next_allowed = until if self._next_allowed is None else max(self._next_allowed, until)


_DEFAULT_TTS_RATE_LIMITER = RequestRateLimiter()


def shared_rate_limiter() -> RequestRateLimiter:
    """Process-wide limiter: the API quota is per key, so all renders in this process share one pace."""
    return _DEFAULT_TTS_RATE_LIMITER
DEFAULT_TAIL_MARGIN_S = 1.50


@dataclass(frozen=True)
class TTSConfig:
    model: str = "gemini-2.5-flash-preview-tts"
    elevenlabs_model: str = DEFAULT_ELEVENLABS_MODEL
    voices: dict[str, dict[str, str]] | None = None
    speeds: dict[str, dict[str, Any]] | None = None
    lead_in_s: float = 0.35
    tail_margin_s: float = DEFAULT_TAIL_MARGIN_S
    duck_level: float = 0.28
    duck_fade_down_s: float = 0.35
    duck_fade_up_s: float = 0.50
    duck_merge_gap_s: float | None = None
    silence_trim_threshold: int = 120
    silence_trim_margin_s: float = 0.05
    target_rms_dbfs: float = -18.0
    max_gain_db: float = 12.0
    peak_ceiling_dbfs: float = -1.5
    min_active_rms_dbfs: float = -50.0
    sample_rate: int = DEFAULT_SAMPLE_RATE
    max_retries: int = 5
    max_requests_per_minute: float = 9.0
    max_workers: int = 1
    retry_initial_delay_s: float = 0.5
    retry_max_delay_s: float = 4.0

    def default_voice_id(self) -> str:
        """Voice preselected in the Creator UI: `bodi` when available, else the first voice."""
        return default_voice_id(self.voices)


def normalize_style_prompt(style_prompt: Any) -> str:
    """Collapse an optional Gemini intonation instruction to a single safe line."""
    if style_prompt is None:
        return ""
    if not isinstance(style_prompt, str):
        raise TTSError("Instrukcja intonacji lektora (`style_prompt`) musi być tekstem.")
    return " ".join(style_prompt.strip().split())


def default_voice_id(voices: Mapping[str, Any] | Iterable[str] | None = None) -> str:
    """Return the preferred voice id from an active `tts.voices` mapping."""
    keys = list(voices.keys()) if isinstance(voices, Mapping) else [key for key in (voices or ()) if isinstance(key, str)]
    if DEFAULT_VOICE_ID in keys:
        return DEFAULT_VOICE_ID
    return keys[0] if keys else DEFAULT_VOICE_ID


def _read_config_doc(config_path: str | os.PathLike[str] | None) -> dict[str, Any]:
    path = Path(config_path).expanduser() if config_path is not None else Path(__file__).resolve().parents[1] / "config.yaml"
    if not path.is_file():
        return {}
    try:
        import yaml
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError as exc:
        raise TTSError('Brakuje PyYAML. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
    except Exception as exc:
        raise TTSError(f"Nie można odczytać konfiguracji lektora ({type(exc).__name__}).") from exc
    return value if isinstance(value, dict) else {}


def _parse_cloud_voice(key: str, provider: str, entry: Mapping[str, Any]) -> tuple[str, str]:
    """Validate a Google Cloud or ElevenLabs voice; returns (remote_voice, language_code)."""
    remote_voice = entry.get("remote_voice")
    if provider == "google_cloud":
        if not isinstance(remote_voice, str) or not GOOGLE_CLOUD_VOICE_RE.fullmatch(remote_voice):
            raise TTSError(f"`tts.voices.{key}.remote_voice` musi być nazwą głosu Google Cloud, np. pl-PL-Chirp3-HD-Iapetus.")
        derived = "-".join(remote_voice.split("-")[:2])
        language_code = entry.get("language_code", derived)
        if language_code != derived:
            raise TTSError(f"`tts.voices.{key}.language_code` musi być zgodne z głosem ({derived}).")
        return remote_voice, derived
    if not isinstance(remote_voice, str) or not ELEVENLABS_VOICE_RE.fullmatch(remote_voice):
        raise TTSError(f"`tts.voices.{key}.remote_voice` musi być identyfikatorem głosu ElevenLabs.")
    return remote_voice, ""


def load_tts_config(config_path: str | os.PathLike[str] | None = None) -> TTSConfig:
    raw = _read_config_doc(config_path).get("tts", {})
    if not isinstance(raw, dict):
        raise TTSError("Sekcja `tts` w config.yaml musi być mapą ustawień.")
    voices: dict[str, dict[str, str]] = {}
    voice_raw = raw.get("voices", VOICE_PRESETS)
    if not isinstance(voice_raw, dict) or not voice_raw:
        raise TTSError("`tts.voices` musi być niepustym mapowaniem głosów.")
    if "voices" in raw:
        # Built-in cloud voices are appended unless config.yaml defines the same ID.
        voice_raw = {
            **voice_raw,
            **{key: VOICE_PRESETS[key] for key in BUILTIN_CLOUD_VOICE_IDS if key not in voice_raw},
        }
    for key, entry in voice_raw.items():
        if not isinstance(key, str) or not VOICE_ID_RE.fullmatch(key):
            raise TTSError(
                "Klucz głosu w `tts.voices` musi pasować do wzorca `[a-z0-9_-]` "
                "(maksymalnie 32 znaki)."
            )
        if not isinstance(entry, dict):
            raise TTSError(f"`tts.voices.{key}` musi zawierać etykietę i gemini_voice.")
        provider = entry.get("provider", "gemini")
        if not isinstance(provider, str) or provider not in VOICE_PROVIDERS:
            raise TTSError(f"`tts.voices.{key}.provider` musi mieć wartość gemini, edge, google_cloud albo elevenlabs.")
        label = entry.get("label")
        if not isinstance(label, str) or not label.strip():
            raise TTSError(f"Nieprawidłowa konfiguracja głosu `tts.voices.{key}`.")
        remote_voice = ""
        language_code = ""
        if provider == "edge":
            voice_name = entry.get("voice_name")
            if not isinstance(voice_name, str) or not EDGE_VOICE_RE.fullmatch(voice_name):
                raise TTSError(f"`tts.voices.{key}.voice_name` musi być nazwą głosu Edge, np. pl-PL-MarekNeural.")
            gemini_voice = ""
        elif provider in CLOUD_PROVIDERS:
            voice_name = ""
            gemini_voice = ""
            remote_voice, language_code = _parse_cloud_voice(key, provider, entry)
        else:
            voice_name = ""
            gemini_voice = entry.get("gemini_voice")
            if not isinstance(gemini_voice, str) or not GEMINI_VOICE_RE.fullmatch(gemini_voice):
                raise TTSError(f"Nieprawidłowa konfiguracja głosu `tts.voices.{key}`.")
        style_prompt = entry.get("style_prompt", "")
        if not isinstance(style_prompt, str):
            raise TTSError(f"`tts.voices.{key}.style_prompt` musi być tekstem (opcjonalna instrukcja intonacji).")
        style_prompt = normalize_style_prompt(style_prompt)
        if len(style_prompt) > MAX_STYLE_PROMPT_CHARS:
            raise TTSError(
                f"`tts.voices.{key}.style_prompt` jest zbyt długi "
                f"(maksymalnie {MAX_STYLE_PROMPT_CHARS} znaków)."
            )
        voices[key] = {
            "label": label.strip(),
            "provider": provider,
            "gemini_voice": gemini_voice,
            "voice_name": voice_name,
            "remote_voice": remote_voice,
            "language_code": language_code,
            "style_prompt": style_prompt,
        }
    speeds: dict[str, dict[str, Any]] = {}
    speed_raw = raw.get("speeds", SPEED_PRESETS)
    if not isinstance(speed_raw, dict):
        raise TTSError("`tts.speeds` musi być mapowaniem tempa.")
    for key in ("slow", "normal", "fast"):
        entry = speed_raw.get(key, SPEED_PRESETS[key])
        if not isinstance(entry, dict):
            raise TTSError(f"`tts.speeds.{key}` musi zawierać etykietę i factor.")
        label, factor = entry.get("label", SPEED_PRESETS[key]["label"]), entry.get("factor", SPEED_PRESETS[key]["factor"])
        if not isinstance(label, str) or not label.strip() or isinstance(factor, bool) or not isinstance(factor, (int, float)) or not 0.5 <= float(factor) <= 2.0:
            raise TTSError(f"Nieprawidłowa konfiguracja tempa `tts.speeds.{key}`.")
        speeds[key] = {"label": label.strip(), "factor": float(factor)}

    def number(name: str, default: float, low: float, high: float) -> float:
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not low <= float(value) <= high:
            raise TTSError(f"`tts.{name}` musi mieścić się w zakresie {low}–{high}.")
        return float(value)

    def integer(name: str, default: int, low: int, high: int) -> int:
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise TTSError(f"`tts.{name}` musi być liczbą całkowitą z zakresu {low}–{high}.")
        return value

    elevenlabs_model = raw.get("elevenlabs_model", DEFAULT_ELEVENLABS_MODEL)
    if not isinstance(elevenlabs_model, str) or not ELEVENLABS_MODEL_RE.fullmatch(elevenlabs_model.strip()):
        raise TTSError("`tts.elevenlabs_model` musi być nazwą modelu ElevenLabs, np. eleven_v4_turbo.")
    model = raw.get("model", "gemini-2.5-flash-preview-tts")
    if not isinstance(model, str) or not model.strip() or len(model) > 160:
        raise TTSError("`tts.model` musi być nazwą modelu Gemini TTS.")
    max_requests_per_minute = raw.get("max_requests_per_minute", 9.0)
    if (
        isinstance(max_requests_per_minute, bool)
        or not isinstance(max_requests_per_minute, (int, float))
        or not math.isfinite(float(max_requests_per_minute))
        or float(max_requests_per_minute) < 0
    ):
        raise TTSError("`tts.max_requests_per_minute` musi być liczbą większą lub równą 0.")
    duck_level = number("duck_level", 0.28, 0.000001, 1.0)
    down = number("duck_fade_down_s", 0.35, 0.000001, 60.0)
    up = number("duck_fade_up_s", 0.50, 0.000001, 60.0)
    duck_merge_gap = (
        None if raw.get("duck_merge_gap_s") is None
        else number("duck_merge_gap_s", 0.0, 0.0, 60.0)
    )
    return TTSConfig(
        model=model.strip(),
        elevenlabs_model=elevenlabs_model.strip(),
        voices=voices, speeds=speeds,
        lead_in_s=number("lead_in_s", 0.35, 0.0, 60.0),
        tail_margin_s=number("tail_margin_s", DEFAULT_TAIL_MARGIN_S, 0.0, 60.0),
        duck_level=duck_level, duck_fade_down_s=down, duck_fade_up_s=up,
        duck_merge_gap_s=duck_merge_gap,
        silence_trim_threshold=integer("silence_trim_threshold", 120, 0, 32767),
        silence_trim_margin_s=number("silence_trim_margin_s", 0.05, 0.0, 10.0),
        target_rms_dbfs=number("target_rms_dbfs", -18.0, -90.0, 0.0),
        max_gain_db=number("max_gain_db", 12.0, 0.0, 60.0),
        peak_ceiling_dbfs=number("peak_ceiling_dbfs", -1.5, -90.0, 0.0),
        min_active_rms_dbfs=number("min_active_rms_dbfs", -50.0, -100.0, 0.0),
        sample_rate=integer("sample_rate", DEFAULT_SAMPLE_RATE, 8000, 96000),
        max_retries=integer("max_retries", 5, 0, 10),
        max_requests_per_minute=float(max_requests_per_minute),
        max_workers=integer("max_workers", 1, 1, 8),
        retry_initial_delay_s=number("retry_initial_delay_s", 0.5, 0.01, 30.0),
        retry_max_delay_s=number("retry_max_delay_s", 4.0, 0.01, 120.0),
    )


def is_spoken_scene(scene: Any) -> bool:
    """Return whether a storyboard scene represents spoken photo narration."""
    if isinstance(scene, dict):
        scene_type = scene.get("scene_type", "photo")
        caption = scene.get("caption", "")
    else:
        scene_type = getattr(scene, "scene_type", "photo")
        caption = getattr(scene, "caption", "")
    return scene_type == "photo" and isinstance(caption, str) and bool(caption.strip())


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        raise TTSError("Tekst lektora musi być tekstem.")
    value = " ".join(text.strip().split())
    if not value:
        raise TTSError("Nie ma tekstu do przeczytania przez lektora.")
    if len(value) > 2000:
        raise TTSError("Tekst lektora jest zbyt długi (maksymalnie 2000 znaków na klip).")
    return value


def _tts_contents(text: str, style_prompt: str = "") -> str:
    """Build the Gemini `contents` payload, prefixing an optional intonation hint."""
    normalized = normalize_text(text)
    style = normalize_style_prompt(style_prompt)
    return f"{style}\n\n{normalized}" if style else normalized


def voice_provider(voice: Mapping[str, Any]) -> str:
    """Voices without a `provider` field are Gemini voices, so old config.yaml files keep working."""
    return str(voice.get("provider", "gemini"))


def voice_cache_key(
    model: str, voice: Mapping[str, Any], text: str, *, elevenlabs_model: str = DEFAULT_ELEVENLABS_MODEL,
) -> str:
    """Cache key per voice. Gemini keys are unchanged; Edge keys ignore the Gemini model and style.

    Cloud keys include the provider, remote voice and model (`chirp3-hd` or the ElevenLabs model), so
    switching ElevenLabs models never reuses an older take.
    """
    normalized = normalize_text(text)
    if voice_provider(voice) in CLOUD_PROVIDERS:
        provider = voice_provider(voice)
        payload = {
            "provider": provider,
            "remote_voice": voice["remote_voice"],
            "language_code": voice.get("language_code", ""),
            "model": elevenlabs_model if provider == "elevenlabs" else GOOGLE_CLOUD_TTS_MODEL_TAG,
            "text": normalized,
            "prompt_version": PROMPT_VERSION,
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if voice_provider(voice) == "edge":
        payload = {
            "provider": "edge",
            "voice_name": voice["voice_name"],
            "text": normalized,
            "prompt_version": PROMPT_VERSION,
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return cache_key(model, voice["gemini_voice"], normalized, style_prompt=voice.get("style_prompt", ""))


def cache_key(
    model: str,
    gemini_voice: str,
    text: str,
    prompt_version: str = PROMPT_VERSION,
    style_prompt: str = "",
) -> str:
    payload = {
        "model": model,
        "gemini_voice": gemini_voice,
        "text": normalize_text(text),
        "prompt_version": prompt_version,
    }
    style = normalize_style_prompt(style_prompt)
    if style:
        # Only non-empty instructions extend the payload so existing caches for
        # raw voices stay valid.
        payload["style_prompt"] = style
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def canonical_factor(factor: float) -> str:
    return f"{float(factor):.6g}"


def _cache_paths(cache_dir: Path, key: str, factor: float) -> tuple[Path, Path]:
    base = cache_dir / f"{key}.wav"
    final = base if math.isclose(factor, 1.0, abs_tol=1e-12) else cache_dir / f"{key}_atempo_{canonical_factor(factor)}.wav"
    return base, final


def _valid_wav(path: Path) -> bool:
    try:
        with wave.open(str(path), "rb") as handle:
            channels, frames = handle.getnchannels(), handle.getnframes()
            if (
                handle.getcomptype() != "NONE"
                or handle.getsampwidth() != 2
                or channels not in (1, 2)
                or frames < 1
                or handle.getframerate() < 1
            ):
                return False
            return len(handle.readframes(frames)) == frames * channels * 2
    except (OSError, EOFError, wave.Error, ValueError):
        return False


@dataclass(frozen=True)
class TTSPreflight:
    key: str
    base_path: Path
    final_path: Path
    final_cached: bool
    base_cached: bool
    requires_api: bool
    requires_ffmpeg: bool
    ffmpeg_path: str | None = None
    api_key: str | None = None


@dataclass(frozen=True)
class PreparedClip:
    path: Path
    cache_key: str
    cached: bool
    generated: bool
    duration_s: float
    sample_rate: int


class TTSBackend(Protocol):
    def generate_audio(
        self, *, model: str, gemini_voice: str, text: str, style_prompt: str = "",
    ) -> tuple[bytes, str]: ...


_locks_guard = threading.Lock()
_key_locks: dict[str, threading.Lock] = {}


def _key_lock(key: str) -> threading.Lock:
    with _locks_guard:
        return _key_locks.setdefault(key, threading.Lock())


def preflight_tts_clip(
    text: str,
    *,
    cache_dir: str | os.PathLike[str],
    voice_id: str = DEFAULT_VOICE_ID,
    speed: str = "normal",
    config: TTSConfig | None = None,
    config_path: str | os.PathLike[str] | None = None,
    backend: TTSBackend | None = None,
    api_key_loader: Callable[[], str] = load_api_key,
    ffmpeg_path: str | None = None,
) -> TTSPreflight:
    active = config or load_tts_config(config_path)
    voices, speeds = active.voices or VOICE_PRESETS, active.speeds or SPEED_PRESETS
    if voice_id not in voices:
        raise TTSError("Wybierz jeden z dostępnych głosów lektora.")
    if speed not in speeds:
        raise TTSError("Wybierz jedno z dostępnych temp lektora.")
    normalized = normalize_text(text)
    factor = float(speeds[speed]["factor"])
    style_prompt = voices[voice_id].get("style_prompt", "")
    key = voice_cache_key(active.model, voices[voice_id], normalized, elevenlabs_model=active.elevenlabs_model)
    cache = Path(cache_dir)
    base, final = _cache_paths(cache, key, factor)
    base_ok = _valid_wav(base)
    final_ok = _valid_wav(final)
    if final_ok:
        return TTSPreflight(key, base, final, True, base_ok, False, False)
    requires_ffmpeg = not math.isclose(factor, 1.0, abs_tol=1e-12)
    executable = ffmpeg_path or shutil.which("ffmpeg")
    if requires_ffmpeg and not executable:
        raise TTSError("Do przygotowania tempa lektora potrzebny jest FFmpeg (`ffmpeg` w PATH). Zainstaluj FFmpeg i spróbuj ponownie.")
    provider = voice_provider(voices[voice_id])
    requires_api = not base_ok and provider != "edge"
    api_key = None
    if requires_api and backend is None:
        if provider == "gemini":
            try:
                api_key = api_key_loader()
            except (AiError, OSError, ValueError) as exc:
                raise TTSError(f"Brak klucza Gemini do wygenerowania lektora: {exc}") from exc
        else:
            api_key = load_cloud_api_key(provider)
    return TTSPreflight(key, base, final, False, base_ok, requires_api, requires_ffmpeg, executable, api_key)


def decode_audio(payload: bytes, mime_type: str, *, config: TTSConfig | None = None) -> tuple[list[int], int]:
    active = config or TTSConfig()
    if not isinstance(payload, (bytes, bytearray)) or not payload:
        raise TTSError("Gemini nie zwrócił danych audio.")
    mime = (mime_type or "").split(";", 1)[0].strip().casefold()
    if mime in {"audio/l16", "audio/pcm", "audio/x-pcm", "pcm"}:
        rate = DEFAULT_SAMPLE_RATE
        match = re.search(r"(?:^|;)\s*rate\s*=\s*(\d+)", mime_type or "", re.IGNORECASE)
        if match:
            rate = int(match.group(1))
        if len(payload) % 2:
            raise TTSError("Odpowiedź PCM ma nieparzystą liczbę bajtów i jest uszkodzona.")
        samples = [int.from_bytes(payload[index:index + 2], "little", signed=True) for index in range(0, len(payload), 2)]
        if not samples or rate <= 0:
            raise TTSError("Odpowiedź PCM jest pusta lub ma nieprawidłową częstotliwość próbkowania.")
        return samples, rate
    if mime != "audio/wav":
        raise TTSError(f"Nieobsługiwany format audio Gemini: {mime_type or 'brak MIME type'}.")
    import io
    try:
        with wave.open(io.BytesIO(payload), "rb") as handle:
            if handle.getcomptype() != "NONE" or handle.getsampwidth() != 2:
                raise TTSError("WAV lektora musi być nieskompresowanym 16-bit PCM.")
            channels, rate, frames = handle.getnchannels(), handle.getframerate(), handle.getnframes()
            if channels not in {1, 2} or rate <= 0 or frames <= 0:
                raise TTSError("WAV lektora musi zawierać niepuste mono lub stereo PCM.")
            data = handle.readframes(frames)
    except TTSError:
        raise
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        raise TTSError("Odpowiedź WAV lektora jest uszkodzona albo nieobsługiwana.") from exc
    if len(data) != frames * channels * 2:
        raise TTSError("Odpowiedź WAV lektora jest ucięta.")
    raw = [int.from_bytes(data[index:index + 2], "little", signed=True) for index in range(0, len(data), 2)]
    if channels == 2:
        samples = [(raw[index] + raw[index + 1]) // 2 for index in range(0, len(raw), 2)]
    else:
        samples = raw
    return samples, rate


def trim_and_normalize(samples: list[int], sample_rate: int, *, config: TTSConfig | None = None) -> list[int]:
    active = config or TTSConfig()
    if sample_rate <= 0 or not samples:
        raise TTSError("Nie można przetworzyć pustego audio lektora.")
    threshold = active.silence_trim_threshold
    indexes = [index for index, sample in enumerate(samples) if abs(sample) > threshold]
    if indexes:
        margin = round(active.silence_trim_margin_s * sample_rate)
        start, end = max(0, indexes[0] - margin), min(len(samples), indexes[-1] + margin + 1)
        samples = samples[start:end]
    square_sum = sum(float(sample) * float(sample) for sample in samples)
    rms = math.sqrt(square_sum / max(1, len(samples)))
    if rms <= 0:
        return [0] * len(samples)
    rms_dbfs = 20.0 * math.log10(rms / 32768.0)
    if rms_dbfs < active.min_active_rms_dbfs:
        return samples
    target_gain_db = active.target_rms_dbfs - rms_dbfs
    gain_db = min(target_gain_db, active.max_gain_db)
    peak = max(abs(sample) for sample in samples)
    if peak:
        ceiling = 32768.0 * (10.0 ** (active.peak_ceiling_dbfs / 20.0))
        peak_gain_db = 20.0 * math.log10(ceiling / peak)
        gain_db = min(gain_db, peak_gain_db)
    gain = 10.0 ** (gain_db / 20.0)
    return [max(-32768, min(32767, int(round(sample * gain)))) for sample in samples]


def _write_wav_atomic(path: Path, samples: list[int], sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".wav", dir=path.parent)
    os.close(descriptor)
    try:
        with wave.open(temp_name, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            payload = bytearray()
            for sample in samples:
                payload.extend(int(sample).to_bytes(2, "little", signed=True))
            handle.writeframes(bytes(payload))
        # Windows rejects fsync() on a read-only descriptor (EBADF); flush and
        # sync through a read/write handle before the atomic replacement.
        with open(temp_name, "rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def _duration(path: Path) -> tuple[float, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            if handle.getnframes() <= 0 or handle.getframerate() <= 0:
                raise wave.Error("empty WAV")
            return handle.getnframes() / handle.getframerate(), handle.getframerate()
    except (OSError, EOFError, wave.Error) as exc:
        raise TTSError(f"Plik cache lektora {path.name} nie jest prawidłowym WAV.") from exc


_API_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(?:api[_ -]?key|access[_ -]?token|authorization)\b\s*[:=]\s*[^\s,;]+"
)
_API_QUERY_SECRET_RE = re.compile(r"(?i)([?&](?:key|api_key|access_token)=)[^&\s]+")
_GOOGLE_API_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")


def _safe_http_error_detail(error: BaseException, *, api_key: str | None = None) -> str:
    """Return a short API message, never the exception URL or unfiltered text."""
    response = getattr(error, "response", None)
    payload = getattr(error, "response_json", None)
    if payload is None:
        reader = getattr(response, "json", None)
        if callable(reader):
            try:
                payload = reader()
            except Exception:
                payload = None
    candidates: list[str] = []
    allowed = {"message", "detail", "description", "status", "reason"}

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                if str(key).casefold().replace("-", "_") in allowed and isinstance(nested, (str, int, float)):
                    candidates.append(str(nested))
                elif isinstance(nested, (dict, list)):
                    collect(nested)
        elif isinstance(value, list):
            for nested in value:
                collect(nested)

    collect(payload)
    message = getattr(error, "message", None)
    if isinstance(message, str) and message.strip():
        candidates.append(message.strip())
    if not candidates:
        body = getattr(response, "text", None)
        if isinstance(body, str) and body.strip():
            candidates.append(body.strip())
    detail = " ".join(dict.fromkeys(candidates))
    if api_key:
        detail = detail.replace(api_key, "[redacted]")
    detail = _API_QUERY_SECRET_RE.sub(r"\1[redacted]", detail)
    detail = _API_SECRET_ASSIGNMENT_RE.sub("[redacted]", detail)
    detail = _GOOGLE_API_KEY_RE.sub("[redacted]", detail)
    detail = " ".join(detail.split())
    if len(detail) > 200:
        detail = detail[:200] + "…"
    return detail


class GeminiTTSBackend:
    def __init__(
        self,
        api_key: str,
        *,
        timeout_ms: int = 60_000,
        max_retries: int = 3,
        retry_initial_delay_s: float = 0.5,
        retry_max_delay_s: float = 4.0,
        progress_callback: Callable[[str], None] | None = None,
        rate_limiter: RequestRateLimiter | None = None,
        max_requests_per_minute: float = 9.0,
    ):
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise TTSError('Brakuje google-genai. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
        self.max_retries = max_retries
        self.retry_initial_delay_s = retry_initial_delay_s
        self.retry_max_delay_s = retry_max_delay_s
        self.progress_callback = progress_callback
        self.rate_limiter = rate_limiter or _DEFAULT_TTS_RATE_LIMITER
        self.max_requests_per_minute = max_requests_per_minute
        try:
            retry = types.HttpRetryOptions(attempts=1)
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    api_version="v1beta", timeout=timeout_ms, retry_options=retry,
                ),
            )
        except Exception as exc:
            raise TTSError(f"Nie można utworzyć klienta Gemini TTS ({type(exc).__name__}).") from exc

    def generate_audio(
        self, *, model: str, gemini_voice: str, text: str, style_prompt: str = "",
    ) -> tuple[bytes, str]:
        try:
            from google.genai import types
        except ImportError as exc:
            raise TTSError("Brakuje pakietu google-genai.") from exc
        generation_config = {
            "response_modalities": ["AUDIO"],
            "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": gemini_voice}}},
        }
        attempts = 0

        def attempt() -> Any:
            nonlocal attempts
            if attempts:
                # Retries join the shared schedule, so they never burst past other threads' slots.
                self.rate_limiter.wait(self.max_requests_per_minute)
            attempts += 1
            return self.client.models.generate_content(
                model=model,
                contents=_tts_contents(text, style_prompt),
                config=generation_config,
            )

        def retry_notice(status: int, retry_number: int, delay_s: float) -> None:
            if status == 429:
                if self.progress_callback is not None:
                    self.progress_callback(
                        f"Limit zapytań API — krótkie oczekiwanie przed ponowieniem lektora "
                        f"({retry_number}/{self.max_retries})."
                    )
                # Shared cooldown: every worker thread pauses, not just this one.
                self.rate_limiter.backoff(delay_s)

        response = call_with_retry(
            attempt,
            max_retries=self.max_retries,
            initial_delay_s=self.retry_initial_delay_s,
            max_delay_s=self.retry_max_delay_s,
            model=model,
            on_retry=retry_notice,
        )
        parts: list[Any] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
        parts = parts or (getattr(response, "parts", None) or [])
        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline is None and isinstance(part, dict):
                inline = part.get("inline_data") or part.get("inlineData")
            if inline is None:
                continue
            data = getattr(inline, "data", None) if not isinstance(inline, dict) else inline.get("data")
            mime = getattr(inline, "mime_type", None) if not isinstance(inline, dict) else inline.get("mime_type") or inline.get("mimeType")
            if isinstance(data, bytes) and data:
                return data, str(mime or "audio/L16;rate=24000")
        raise TTSError("Gemini nie zwrócił prawidłowej ścieżki audio dla lektora.")


def _load_edge_tts() -> Any:
    try:
        import edge_tts
    except ImportError as exc:
        raise TTSError("Brakuje pakietu edge-tts (lektor Edge). Zainstaluj go poleceniem: pip install edge-tts") from exc
    return edge_tts


def _is_transient_edge_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(cls.__name__ in EDGE_TTS_TRANSIENT_ERRORS for cls in type(exc).__mro__)


async def _collect_edge_audio(edge_tts: Any, *, text: str, voice_name: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice_name)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if isinstance(chunk, dict) and chunk.get("type") == "audio" and isinstance(chunk.get("data"), (bytes, bytearray)):
            chunks.append(bytes(chunk["data"]))
    data = b"".join(chunks)
    if not data:
        raise TTSError("Edge TTS nie zwrócił dźwięku dla tego tekstu.")
    return data


def _mp3_to_wav(mp3: bytes, *, ffmpeg: str, sample_rate: int, timeout_s: float = 60.0) -> bytes:
    """Convert Edge's MP3 to 16-bit mono WAV via a temp file that is always removed."""
    descriptor, temp_name = tempfile.mkstemp(prefix=".edge-tts-", suffix=".wav")
    os.close(descriptor)
    try:
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", "pipe:0", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", temp_name,
        ]
        try:
            result = subprocess.run(command, input=mp3, capture_output=True, check=False, timeout=timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TTSError("Nie udało się uruchomić FFmpeg do zamiany lektora Edge na WAV.") from exc
        if result.returncode != 0:
            raise TTSError("FFmpeg nie zamienił lektora Edge na plik WAV.")
        wav = Path(temp_name).read_bytes()
        if not wav.startswith(b"RIFF"):
            raise TTSError("FFmpeg nie zamienił lektora Edge na prawidłowy plik WAV.")
        return wav
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


class EdgeTTSBackend:
    """Free Microsoft Edge read-aloud voices: no API key and no Gemini quota. Returns WAV bytes."""

    def __init__(
        self,
        *,
        ffmpeg_path: str | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        progress_callback: Callable[[str], None] | None = None,
        timeout_s: float = EDGE_TTS_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.ffmpeg_path = ffmpeg_path
        self.sample_rate = sample_rate
        self.progress_callback = progress_callback
        self.timeout_s = timeout_s
        self._sleep = sleep

    def generate_audio(
        self, *, model: str, gemini_voice: str, text: str, style_prompt: str = "",
    ) -> tuple[bytes, str]:
        """Same signature as the Gemini backend. `gemini_voice` carries the Edge voice name;
        `model` and `style_prompt` are ignored because Edge has neither."""
        edge_tts = _load_edge_tts()
        ffmpeg = self.ffmpeg_path or shutil.which("ffmpeg")
        if not ffmpeg:
            raise TTSError("Lektor Edge wymaga FFmpeg (`ffmpeg` w PATH) do zamiany dźwięku na WAV. Zainstaluj FFmpeg i spróbuj ponownie.")
        mp3 = self._synthesize_with_retries(edge_tts, voice_name=gemini_voice, text=text)
        return _mp3_to_wav(mp3, ffmpeg=ffmpeg, sample_rate=self.sample_rate), "audio/wav"

    def _synthesize_with_retries(self, edge_tts: Any, *, voice_name: str, text: str) -> bytes:
        for attempt in range(1, EDGE_TTS_ATTEMPTS + 1):
            try:
                return asyncio.run(asyncio.wait_for(
                    _collect_edge_audio(edge_tts, text=text, voice_name=voice_name), timeout=self.timeout_s,
                ))
            except TTSError:
                raise
            except Exception as exc:
                if not _is_transient_edge_error(exc):
                    raise TTSError(f"Edge TTS nie wygenerował lektora ({type(exc).__name__}).") from exc
                if attempt == EDGE_TTS_ATTEMPTS:
                    break
                if self.progress_callback is not None:
                    self.progress_callback(
                        f"Usługa Edge TTS chwilowo przerwała połączenie — ponawiam ({attempt}/{EDGE_TTS_ATTEMPTS - 1})…"
                    )
                self._sleep(EDGE_TTS_RETRY_DELAYS_S[attempt - 1])
        raise TTSError(
            f"Edge TTS nie odpowiedział poprawnie po {EDGE_TTS_ATTEMPTS} próbach. "
            "Spróbuj ponownie za chwilę albo wybierz głos Gemini."
        )


def _secret_value(name: str) -> str:
    """Read a secret from the repository .env, falling back to the process environment."""
    from .ai.config import repository_root
    value = ""
    dotenv_path = repository_root() / ".env"
    if dotenv_path.is_file():
        try:
            from dotenv import dotenv_values
        except ImportError as exc:
            raise TTSError('Brakuje python-dotenv. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
        try:
            value = str(dotenv_values(dotenv_path).get(name) or "").strip()
        except (OSError, UnicodeError) as exc:
            raise TTSError(f"Nie można odczytać pliku .env ({type(exc).__name__}).") from exc
    return value or os.environ.get(name, "").strip()


def load_cloud_api_key(provider: str) -> str:
    """Return the cloud TTS key or a Polish message that points to the Settings window."""
    name = CLOUD_TTS_KEY_ENV[provider]
    value = _secret_value(name)
    if not value:
        label = "Google Cloud TTS" if provider == "google_cloud" else "ElevenLabs"
        raise TTSError(
            f"Brak klucza {label} do wygenerowania lektora. Wpisz klucz w ⚙ Ustawieniach i spróbuj ponownie."
        )
    return value


def cloud_api_key_status(provider: str) -> dict[str, Any]:
    """Masked status for the Settings window; the full key never leaves this function."""
    try:
        value = _secret_value(CLOUD_TTS_KEY_ENV[provider])
    except TTSError:
        return {"set": False, "masked": None}
    if not value:
        return {"set": False, "masked": None}
    return {"set": True, "masked": "••••" + value[-4:]}


def _cloud_http_message(provider: str, status: int) -> str:
    if provider == "google_cloud":
        if status in (401, 403):
            return (f"Google Cloud TTS odrzucił klucz albo brak uprawnień (HTTP {status}). Sprawdź klucz w ⚙ Ustawieniach "
                    "i czy w projekcie włączono Cloud Text-to-Speech API.")
        if status == 429:
            return "Google Cloud TTS chwilowo ogranicza zapytania (HTTP 429). Odczekaj chwilę i spróbuj ponownie."
        if status == 400:
            return "Google Cloud TTS odrzucił żądanie (HTTP 400). Sprawdź nazwę głosu i tekst lektora."
        return f"Google Cloud TTS nie wygenerował lektora (HTTP {status})."
    if status in (401, 403):
        return (f"ElevenLabs odrzucił klucz albo brak uprawnienia Text to Speech (HTTP {status}). "
                "Sprawdź klucz w ⚙ Ustawieniach.")
    if status == 402:
        return "Wyczerpano limit znaków ElevenLabs (HTTP 402). Sprawdź plan albo poczekaj na odnowienie limitu."
    if status == 429:
        return ("ElevenLabs chwilowo ogranicza zapytania (HTTP 429). Zmniejsz liczbę równoległych wątków "
                "lektora albo spróbuj ponownie za chwilę.")
    return f"ElevenLabs nie wygenerował lektora (HTTP {status})."


def _post_for_audio(
    url: str, *, headers: dict[str, str], payload: dict[str, Any], provider: str,
    opener: Callable[..., Any], sleep: Callable[[float], None], timeout_s: float,
    progress_callback: Callable[[str], None] | None,
) -> bytes:
    """POST JSON and return the response body. Retries 429/5xx and network errors with backoff.

    Errors never include the URL, headers or response body, so the API key cannot leak into messages.
    """
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    name = "Google Cloud TTS" if provider == "google_cloud" else "ElevenLabs"
    for attempt in range(1, CLOUD_TTS_ATTEMPTS + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        retry_reason = ""
        try:
            with opener(request, timeout=timeout_s) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if status not in (429, 500, 502, 503, 504) or attempt == CLOUD_TTS_ATTEMPTS:
                raise TTSError(_cloud_http_message(provider, status)) from None
            retry_reason = f"HTTP {status}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == CLOUD_TTS_ATTEMPTS:
                raise TTSError(f"{name} nie odpowiedział po {CLOUD_TTS_ATTEMPTS} próbach. Spróbuj ponownie za chwilę.") from None
            retry_reason = "błąd połączenia"
        delay = CLOUD_TTS_RETRY_DELAYS_S[min(attempt - 1, len(CLOUD_TTS_RETRY_DELAYS_S) - 1)]
        if progress_callback is not None:
            progress_callback(f"{name}: {retry_reason} — ponawiam ({attempt}/{CLOUD_TTS_ATTEMPTS - 1})…")
        sleep(delay)
    raise TTSError(f"{name} nie wygenerował lektora.")


class GoogleCloudTtsBackend:
    """Google Cloud Text-to-Speech REST API with Chirp 3: HD voices. Returns WAV bytes.

    `gemini_voice` carries the Google voice name (like the Edge backend does); `model` and
    `style_prompt` are ignored because Chirp 3 has neither.
    """

    def __init__(
        self, api_key: str, *, sample_rate: int = DEFAULT_SAMPLE_RATE, timeout_s: float = CLOUD_TTS_TIMEOUT_S,
        sleep: Callable[[float], None] = time.sleep, opener: Callable[..., Any] | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ):
        if not api_key:
            raise TTSError("Brak klucza Google Cloud TTS do wygenerowania lektora.")
        self._api_key = api_key
        self.sample_rate = sample_rate
        self.timeout_s = timeout_s
        self._sleep = sleep
        self._opener = opener or urllib.request.urlopen
        self.progress_callback = progress_callback

    def generate_audio(
        self, *, model: str, gemini_voice: str, text: str, style_prompt: str = "",
    ) -> tuple[bytes, str]:
        voice = gemini_voice
        if not isinstance(voice, str) or not GOOGLE_CLOUD_VOICE_RE.fullmatch(voice):
            raise TTSError("Nieprawidłowa nazwa głosu Google Cloud TTS.")
        payload = {
            "input": {"text": text},
            "voice": {"languageCode": "-".join(voice.split("-")[:2]), "name": voice},
            "audioConfig": {"audioEncoding": "LINEAR16", "sampleRateHertz": self.sample_rate},
        }
        raw = _post_for_audio(
            GOOGLE_CLOUD_TTS_URL,
            headers={"X-Goog-Api-Key": self._api_key, "Content-Type": "application/json; charset=utf-8"},
            payload=payload, provider="google_cloud", opener=self._opener, sleep=self._sleep,
            timeout_s=self.timeout_s, progress_callback=self.progress_callback,
        )
        try:
            document = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            raise TTSError("Google Cloud TTS zwrócił nieczytelną odpowiedź.") from None
        content = document.get("audioContent") if isinstance(document, dict) else None
        if not isinstance(content, str) or not content:
            raise TTSError("Google Cloud TTS nie zwrócił dźwięku dla tego tekstu.")
        try:
            audio = base64.b64decode(content, validate=True)
        except ValueError:
            raise TTSError("Google Cloud TTS zwrócił uszkodzone dane audio.") from None
        if audio[:4] == b"RIFF":
            return audio, "audio/wav"
        return audio, f"audio/L16;rate={self.sample_rate}"


class ElevenLabsTtsBackend:
    """ElevenLabs text-to-speech REST API. Requests mp3_44100_128 (works on Free and Starter plans)
    and converts it to WAV with FFmpeg. `model` is the ElevenLabs model id; `gemini_voice` is the voice id."""

    def __init__(
        self, api_key: str, *, ffmpeg_path: str | None = None, sample_rate: int = DEFAULT_SAMPLE_RATE,
        timeout_s: float = CLOUD_TTS_TIMEOUT_S, sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., Any] | None = None, progress_callback: Callable[[str], None] | None = None,
    ):
        if not api_key:
            raise TTSError("Brak klucza ElevenLabs do wygenerowania lektora.")
        self._api_key = api_key
        self.ffmpeg_path = ffmpeg_path
        self.sample_rate = sample_rate
        self.timeout_s = timeout_s
        self._sleep = sleep
        self._opener = opener or urllib.request.urlopen
        self.progress_callback = progress_callback

    def generate_audio(
        self, *, model: str, gemini_voice: str, text: str, style_prompt: str = "",
    ) -> tuple[bytes, str]:
        voice_id = gemini_voice
        if not isinstance(voice_id, str) or not ELEVENLABS_VOICE_RE.fullmatch(voice_id):
            raise TTSError("Nieprawidłowy identyfikator głosu ElevenLabs.")
        model_id = model if isinstance(model, str) and ELEVENLABS_MODEL_RE.fullmatch(model) else DEFAULT_ELEVENLABS_MODEL
        ffmpeg = self.ffmpeg_path or shutil.which("ffmpeg")
        if not ffmpeg:
            raise TTSError("Lektor ElevenLabs wymaga FFmpeg (`ffmpeg` w PATH) do zamiany dźwięku na WAV. Zainstaluj FFmpeg i spróbuj ponownie.")
        mp3 = _post_for_audio(
            ELEVENLABS_TTS_URL.format(voice_id=voice_id),
            headers={"xi-api-key": self._api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
            payload={"text": text, "model_id": model_id}, provider="elevenlabs", opener=self._opener,
            sleep=self._sleep, timeout_s=self.timeout_s, progress_callback=self.progress_callback,
        )
        if not mp3:
            raise TTSError("ElevenLabs nie zwrócił dźwięku dla tego tekstu.")
        return _mp3_to_wav(mp3, ffmpeg=ffmpeg, sample_rate=self.sample_rate), "audio/wav"


def cloud_tts_backend(
    provider: str, api_key: str, *, ffmpeg_path: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> Any:
    if provider == "google_cloud":
        return GoogleCloudTtsBackend(api_key, progress_callback=progress_callback)
    return ElevenLabsTtsBackend(api_key, ffmpeg_path=ffmpeg_path, progress_callback=progress_callback)


def prepare_tts_clip(
    text: str,
    *,
    cache_dir: str | os.PathLike[str],
    voice_id: str = DEFAULT_VOICE_ID,
    speed: str = "normal",
    config: TTSConfig | None = None,
    config_path: str | os.PathLike[str] | None = None,
    backend: TTSBackend | None = None,
    api_key_loader: Callable[[], str] = load_api_key,
    ffmpeg_path: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
    rate_limiter: RequestRateLimiter | None = None,
    force_refresh: bool = False,
) -> PreparedClip:
    """Return the cached clip for this text and voice, generating it when needed.

    `force_refresh=True` asks the TTS provider for a new take even when the base clip is
    cached. The new base clip replaces the cached one atomically and every derived tempo
    variant of the same text is dropped, so later renders and remuxes use the new take.
    """
    active = config or load_tts_config(config_path)
    normalized = normalize_text(text)
    voices, speeds = active.voices or VOICE_PRESETS, active.speeds or SPEED_PRESETS
    if voice_id not in voices or speed not in speeds:
        raise TTSError("Nieprawidłowy wybór głosu lub tempa lektora.")
    factor = float(speeds[speed]["factor"])
    style_prompt = voices[voice_id].get("style_prompt", "")
    key = voice_cache_key(active.model, voices[voice_id], normalized, elevenlabs_model=active.elevenlabs_model)
    cache = Path(cache_dir)
    base, final = _cache_paths(cache, key, factor)
    with _key_lock(f"{cache.resolve()}:{key}"):
        preflight = preflight_tts_clip(
            normalized, cache_dir=cache, voice_id=voice_id, speed=speed, config=active,
            backend=backend, api_key_loader=api_key_loader, ffmpeg_path=ffmpeg_path,
        )
        if preflight.final_cached and not force_refresh:
            duration, rate = _duration(final)
            return PreparedClip(final, key, True, False, duration, rate)
        cache.mkdir(parents=True, exist_ok=True)
        generated = False
        if force_refresh or not preflight.base_cached:
            if progress_callback:
                progress_callback("Generuję nowy klip lektora…")
            api_key = preflight.api_key
            active_backend = backend
            provider = voice_provider(voices[voice_id])
            is_edge = provider == "edge"
            is_cloud = provider in CLOUD_PROVIDERS
            if is_edge:
                backend_voice = voices[voice_id]["voice_name"]
            elif is_cloud:
                backend_voice = voices[voice_id]["remote_voice"]
            else:
                backend_voice = voices[voice_id]["gemini_voice"]
            # ElevenLabs takes its own model id; Gemini and Google Cloud keep their model tag.
            backend_model = active.elevenlabs_model if provider == "elevenlabs" else active.model
            if active_backend is None and is_edge:
                active_backend = EdgeTTSBackend(
                    ffmpeg_path=ffmpeg_path or preflight.ffmpeg_path,
                    progress_callback=progress_callback,
                )
            if active_backend is None and is_cloud:
                if not api_key:
                    api_key = load_cloud_api_key(provider)
                active_backend = cloud_tts_backend(
                    provider, api_key, ffmpeg_path=ffmpeg_path or preflight.ffmpeg_path,
                    progress_callback=progress_callback,
                )
            if active_backend is None:
                if not api_key:
                    try:
                        api_key = api_key_loader()
                    except Exception as exc:
                        raise TTSError(f"Brak klucza Gemini do wygenerowania lektora: {exc}") from exc
                active_backend = GeminiTTSBackend(
                    api_key,
                    max_retries=active.max_retries,
                    retry_initial_delay_s=active.retry_initial_delay_s,
                    retry_max_delay_s=active.retry_max_delay_s,
                    progress_callback=progress_callback,
                    rate_limiter=rate_limiter or _DEFAULT_TTS_RATE_LIMITER,
                    max_requests_per_minute=active.max_requests_per_minute,
                )
            # The shared RPM limit is a Gemini quota; Edge and cloud providers have their own limits.
            if provider == "gemini" and (backend is None or rate_limiter is not None):
                (rate_limiter or _DEFAULT_TTS_RATE_LIMITER).wait(active.max_requests_per_minute)
            try:
                audio_bytes, mime_type = active_backend.generate_audio(
                    model=backend_model, gemini_voice=backend_voice,
                    text=normalized, style_prompt=style_prompt if provider == "gemini" else "",
                )
            except TTSError:
                raise
            except AiError as exc:
                cause = exc.__cause__
                status = http_status_code(cause) if cause is not None else None
                detail = (
                    _safe_http_error_detail(cause, api_key=api_key)
                    if cause is not None and status is not None and 400 <= status < 500
                    else ""
                )
                message = str(exc)
                if detail:
                    message += f" Szczegóły odpowiedzi API: {detail}"
                raise TTSError(message) from exc
            except Exception as exc:
                raise TTSError(f"Nie udało się wygenerować głosu lektora ({type(exc).__name__}).") from exc
            samples, sample_rate = decode_audio(audio_bytes, mime_type, config=active)
            samples = trim_and_normalize(samples, sample_rate, config=active)
            _write_wav_atomic(base, samples, sample_rate)
            generated = True
            if force_refresh:
                # Tempo variants were cut from the previous take; remove them so they are rebuilt.
                for stale in cache.glob(f"{key}_atempo_*.wav"):
                    try:
                        stale.unlink()
                    except FileNotFoundError:
                        pass
        if final != base:
            executable = preflight.ffmpeg_path or ffmpeg_path or shutil.which("ffmpeg")
            if not executable:
                raise TTSError("Do przygotowania tempa lektora potrzebny jest FFmpeg (`ffmpeg` w PATH). Zainstaluj FFmpeg i spróbuj ponownie.")
            descriptor, temp_name = tempfile.mkstemp(prefix=f".{final.stem}.", suffix=".wav", dir=cache)
            os.close(descriptor)
            try:
                command = [
                    executable, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-i", str(base), "-filter:a", f"atempo={canonical_factor(factor)}",
                    "-ac", "1", "-ar", str(active.sample_rate), "-c:a", "pcm_s16le", temp_name,
                ]
                try:
                    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=120)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    raise TTSError("Nie udało się uruchomić FFmpeg do zmiany tempa lektora.") from exc
                if result.returncode != 0 or not _valid_wav(Path(temp_name)):
                    raise TTSError("FFmpeg nie utworzył prawidłowego pliku lektora w wybranym tempie.")
                os.replace(temp_name, final)
            finally:
                try:
                    os.unlink(temp_name)
                except FileNotFoundError:
                    pass
        duration, rate = _duration(final)
        return PreparedClip(final, key, False, generated, duration, rate)


def project_cache_dir(project_dir: str | os.PathLike[str]) -> Path:
    return Path(project_dir) / "tts_cache"


def preview_cache_dir(repository_root: str | os.PathLike[str]) -> Path:
    return Path(repository_root) / "data" / "tts_previews"
