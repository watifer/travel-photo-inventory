"""Thin Gemini SDK adapter with explicit, bounded retry handling."""
from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any


class AiError(RuntimeError):
    """A user-facing, privacy-conscious AI pipeline error."""


def create_client(api_key: str) -> Any:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise AiError('Brakuje google-genai. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
    # The SDK's automatic retry layer is disabled so the pipeline has one
    # explicit, testable exponential-backoff policy for only 429 and 5xx.
    retry_options = types.HttpRetryOptions(attempts=1)
    http_options = types.HttpOptions(retry_options=retry_options)
    try:
        return genai.Client(api_key=api_key, http_options=http_options)
    except Exception as exc:
        raise AiError(f"Nie można utworzyć klienta Gemini ({type(exc).__name__}). Sprawdź konfigurację klucza API.") from exc


def http_status_code(error: BaseException) -> int | None:
    for candidate in (
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        try:
            if candidate is not None:
                code = int(candidate)
                if 100 <= code <= 599:
                    return code
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def _response_header(error: BaseException, name: str) -> str | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None) or getattr(error, "headers", None)
    if not headers:
        return None
    try:
        value = headers.get(name)
        if value is None:
            value = headers.get(name.lower())
        if value is None:
            for key, candidate in headers.items():
                if str(key).casefold() == name.casefold():
                    value = candidate
                    break
    except (AttributeError, TypeError):
        return None
    return str(value).strip() if value is not None else None


def _retry_after_seconds(error: BaseException) -> float | None:
    value = _response_header(error, "Retry-After")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(seconds):
        return None
    if seconds < 0:
        seconds = 0
    return min(seconds, 65.0)


_SECRET_VALUE_RE = re.compile(r"(?i)\b(?:api[_ -]?key|access[_ -]?token|authorization)\b\s*[:=]\s*[^\s,;]+")
_QUERY_SECRET_RE = re.compile(r"(?i)([?&](?:key|api_key|access_token)=)[^&\s]+")
_GOOGLE_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")


def _safe_429_reason(error: BaseException) -> str:
    """Extract a short, scrubbed reason without stringifying a possibly secret URL."""
    candidates: list[str] = []
    response = getattr(error, "response", None)
    payload: Any = None
    json_reader = getattr(response, "json", None)
    if callable(json_reader):
        try:
            payload = json_reader()
        except Exception:
            payload = None

    allowed_keys = {
        "message", "reason", "description", "quota_metric", "quotametric",
        "quota_id", "quotaid", "quota_value", "quotavalue", "limit", "status",
    }

    def collect(value: Any, parent_key: str = "") -> None:
        if isinstance(value, dict):
            for key, nested in value.items():
                key_text = str(key).casefold().replace("-", "_")
                if key_text in allowed_keys and isinstance(nested, (str, int, float)):
                    candidates.append(str(nested))
                elif isinstance(nested, (dict, list)):
                    collect(nested, key_text)
        elif isinstance(value, list):
            for nested in value:
                collect(nested, parent_key)

    collect(payload)
    for attribute in ("message", "reason"):
        value = getattr(error, attribute, None)
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())
    if not candidates:
        body = getattr(response, "text", None)
        if isinstance(body, str) and body.strip():
            candidates.append(body.strip())
    if not candidates:
        return "Gemini nie podał szczegółowego powodu."

    reason = " — ".join(dict.fromkeys(candidates))
    reason = _QUERY_SECRET_RE.sub(r"\1[ukryto]", reason)
    reason = _SECRET_VALUE_RE.sub("[ukryto]", reason)
    reason = _GOOGLE_KEY_RE.sub("[ukryto]", reason)
    reason = " ".join(reason.split())
    return reason[:240] + ("…" if len(reason) > 240 else "")


def _quota_hint(reason: str) -> str:
    normalized = reason.casefold().replace("_", " ").replace("-", " ")
    daily = any(token in normalized for token in ("per day", "daily", "requests per day", "rpd"))
    minute = any(token in normalized for token in ("per minute", "minute", "requests per minute", "rpm"))
    if daily and minute:
        return "Odpowiedź wskazuje na limity dzienne (RPD) i minutowe (RPM)."
    if daily:
        return "Odpowiedź wskazuje na dzienny limit RPD."
    if minute:
        return "Odpowiedź wskazuje na minutowy limit RPM."
    return "Sprawdź, czy wyczerpał się limit minutowy (RPM) czy dzienny (RPD)."


def call_with_retry(
    operation: Callable[[], Any],
    *,
    max_retries: int,
    initial_delay_s: float,
    max_delay_s: float,
    sleep: Callable[[float], None] = time.sleep,
    model: str,
    on_retry: Callable[[int, int, float], None] | None = None,
) -> Any:
    retries = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            status = http_status_code(exc)
            retryable = status == 429 or (status is not None and 500 <= status <= 599)
            if retryable and retries < max_retries:
                delay = _retry_after_seconds(exc) if status == 429 else None
                if delay is None:
                    delay = min(initial_delay_s * (2**retries), max_delay_s)
                retries += 1
                if on_retry is not None:
                    on_retry(status, retries, delay)
                sleep(delay)
                continue
            if status == 404 or status == 400:
                if model == "<model-list>":
                    raise AiError(f"Gemini odrzucił żądanie listy modeli (HTTP {status}); sprawdź dostęp API.") from exc
                raise AiError(
                    f"Gemini odrzucił model {model!r} lub żądanie (HTTP {status}). Sprawdź model w config.yaml; "
                    "dostępne modele sprawdzisz przez `python -m photo_inventory ai --list-models`."
                ) from exc
            if status in {401, 403}:
                raise AiError(
                    f"Gemini odrzucił klucz lub dostęp (HTTP {status}). Sprawdź GEMINI_API_KEY i dostęp modelu na koncie."
                ) from exc
            if status == 429:
                reason = _safe_429_reason(exc)
                raise AiError(
                    f"Gemini zwraca HTTP 429 po {retries + 1} próbach. Powód: {reason}. "
                    f"{_quota_hint(reason)} Możesz przełączyć model główny lub `vision_model` w config.yaml; "
                    "dla Etapu A ustaw lżejszy model w `vision_model`. Zapisane wcześniej partie vision_notes.json zachowano."
                ) from exc
            if retryable:
                raise AiError(
                    f"Gemini jest chwilowo niedostępny (HTTP {status}) po {retries + 1} próbach; "
                    "zapisane wcześniej partie vision_notes.json zachowano. Uruchom polecenie ponownie, aby wznowić."
                ) from exc
            label = f"HTTP {status}" if status is not None else type(exc).__name__
            raise AiError(f"Wywołanie Gemini nie powiodło się ({label}); szczegóły żądania nie zostały wypisane.") from exc


def list_generate_content_models(
    client: Any,
    *,
    max_retries: int = 5,
    initial_delay_s: float = 1.0,
    max_delay_s: float = 16.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[tuple[str, str | None, int | None, int | None]]:
    try:
        from google.genai import types
    except ImportError as exc:
        raise AiError('Brakuje google-genai. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc

    models = call_with_retry(
        lambda: list(client.models.list(config=types.ListModelsConfig(page_size=1000))),
        max_retries=max_retries,
        initial_delay_s=initial_delay_s,
        max_delay_s=max_delay_s,
        sleep=sleep,
        model="<model-list>",
    )
    results: list[tuple[str, str | None, int | None, int | None]] = []
    for model in models:
        capabilities = []
        for field in ("supported_actions", "supported_generation_methods"):
            value = getattr(model, field, None)
            if isinstance(value, (list, tuple, set)) and value:
                capabilities.append({str(item).casefold() for item in value})
        if capabilities and not any(
            "generatecontent" in values or "generate_content" in values
            for values in capabilities
        ):
            continue
        name = getattr(model, "name", None)
        if not isinstance(name, str) or not name:
            continue
        results.append((
            name,
            getattr(model, "display_name", None),
            getattr(model, "input_token_limit", None),
            getattr(model, "output_token_limit", None),
        ))
    return sorted(results, key=lambda item: item[0].casefold())
