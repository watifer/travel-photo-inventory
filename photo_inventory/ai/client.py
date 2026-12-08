"""Thin Gemini SDK adapter with explicit, bounded retry handling."""
from __future__ import annotations

import time
from collections.abc import Callable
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


def call_with_retry(
    operation: Callable[[], Any],
    *,
    max_retries: int,
    initial_delay_s: float,
    max_delay_s: float,
    sleep: Callable[[float], None] = time.sleep,
    model: str,
) -> Any:
    retries = 0
    while True:
        try:
            return operation()
        except Exception as exc:
            status = http_status_code(exc)
            retryable = status == 429 or (status is not None and 500 <= status <= 599)
            if retryable and retries < max_retries:
                delay = min(initial_delay_s * (2**retries), max_delay_s)
                retries += 1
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
        actions = getattr(model, "supported_actions", None) or []
        if actions and "generateContent" not in actions:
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
