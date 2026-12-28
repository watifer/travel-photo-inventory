"""Rewrite ONE scene caption around a GPS place name (or without it), with a single text request.

Text only: no images are sent and no other scenes are involved. The key and the model come from
the same configuration as the rest of the AI pipeline (`load_api_key`, `load_ai_config`).
Errors are Polish and never include the API key or raw exception text.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from . import usage_log
from .client import AiError, create_client, http_status_code

MAX_CAPTION_CHARS = 500
REWRITE_MAX_OUTPUT_TOKENS = 1024
REWRITE_TEMPERATURE = 0.4
# A short Polish sentence needs little thinking; the default budget made a rewrite take about 15 s.
REWRITE_THINKING_BUDGET = 128

SYSTEM_INSTRUCTION = """Jesteś redaktorem polskich podpisów do pokazu zdjęć z podróży.
Dostajesz jeden podpis jednej sceny oraz dane miejsca z GPS. Zwróć wyłącznie JSON {"caption": "..."}.

Zasady wspólne:
- Pisz poprawną polszczyzną. Zachowaj styl, ton, osobę gramatyczną i mniej więcej tę samą długość podpisu,
  bo scena trwa około 4–5 sekund i tekst musi się zmieścić w tym rytmie. Nie rozwlekaj.
- Po wpleceniu nazwy miejsca zachowaj zwięzłość zbliżoną do oryginału: w razie potrzeby skróć zbędny
  przymiotnik opisowy, zamiast wydłużać czas czytania ponad 5–6 sekund.
- Nie wymyślaj przeżyć, odczuć z pierwszej ręki, posiłków, cen, godzin otwarcia, ocen ani faktów
  encyklopedycznych. Nie dopisuj wykładu o historii miejsca. Używaj tylko tego, co jest w podpisie
  albo w danych miejsca.
- Zwróć tylko tekst podpisu w polu "caption": bez cudzysłowów wokół całości, bez komentarzy i znaczników.
- Gdy w danych jest zweryfikowana ciekawostka, wpleć ją naturalnie w podpis, a poza nią nie dodawaj żadnych faktów.

Tryb „nazwa” (w danych jest nazwa miejsca):
- Wpleć nazwę miejsca w poprawnej formie gramatycznej. Odmieniaj polskie nazwy przez przypadki
  (np. „w Muzeum Narodowym”, „nad Jeziorem Rożnowskim”), zamiast wstawiać mianownik w niewłaściwym miejscu.
- Obcojęzyczne lub nieodmienne nazwy poprzedź polskim określeniem rodzajowym, np. „w muzeum X”,
  „na plaży X”, „w parku X”, „w kawiarni X”. Nie wstawiaj gołej obcej nazwy jako podmiotu zdania.
- Jeśli podpis już zawiera nazwę miejsca, która nie zgadza się z danymi, zamień ją na podaną nazwę.
- Nie zmieniaj reszty treści bez potrzeby.

Tryb „brak” (nazwy miejsca nie wolno użyć):
- Usuń nazwę miejsca z podpisu i przebuduj całe zdanie po polsku tak, by było gramatyczne,
  bez wiszących przyimków (np. „w”, „na”, „z”, „do”, „nad”) i bez dziur po usuniętym słowie.
- Zachowaj sens i styl podpisu, ale nie dopisuj nowych faktów."""

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"caption": {"type": "string"}},
    "required": ["caption"],
}
_NO_KEY_MESSAGE = "Brak klucza Gemini. Ustaw klucz w ⚙ Ustawieniach albo w lokalnym .env i spróbuj ponownie."
_KEY_REJECTED_MESSAGE = "Gemini odrzuciło klucz API. Sprawdź klucz w ⚙ Ustawieniach."
_RATE_LIMIT_MESSAGE = "Gemini chwilowo ogranicza liczbę zapytań. Spróbuj ponownie za chwilę. Stary podpis został bez zmian."
_API_MESSAGE = "Nie udało się przepisać opisu przez Gemini. Stary podpis został bez zmian."
_BAD_RESPONSE_MESSAGE = "Gemini zwróciło odpowiedź, której nie dało się użyć. Stary podpis został bez zmian."


def build_user_prompt(
    caption: str,
    *,
    place_label: str,
    disabled: bool,
    category: str = "",
    region: str = "",
    altitude_m: float | None = None,
    fact: str = "",
) -> str:
    lines = [f"Tryb: {'brak' if disabled else 'nazwa'}"]
    if not disabled:
        lines.append(f"Nazwa miejsca: {place_label}")
        if category:
            lines.append(f"Rodzaj miejsca: {category}")
    if region:
        lines.append(f"Region: {region}")
    if altitude_m is not None and altitude_m >= 250:
        lines.append(f"Wysokość: {round(altitude_m)} m n.p.m.")
    if fact and not disabled:
        lines.append(f"Zweryfikowana ciekawostka do wplecenia: {fact}")
    lines.append(f"Podpis do przepisania: {caption}")
    return "\n".join(lines)


def clean_caption(value: Any) -> str:
    if not isinstance(value, str):
        raise AiError(_BAD_RESPONSE_MESSAGE)
    text = _CONTROL_RE.sub("", value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'„”":
        text = text[1:-1].strip()
    if not text or len(text) > MAX_CAPTION_CHARS:
        raise AiError(_BAD_RESPONSE_MESSAGE)
    return text


def _parse_caption(raw_text: Any) -> str:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise AiError(_BAD_RESPONSE_MESSAGE)
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AiError(_BAD_RESPONSE_MESSAGE) from exc
    if not isinstance(data, dict):
        raise AiError(_BAD_RESPONSE_MESSAGE)
    return clean_caption(data.get("caption"))


def _generate(client: Any, model: str, prompt: str, config: dict[str, Any]) -> Any:
    """One text call. A 400 that complains about thinking is retried once without thinking_config."""
    started = time.monotonic()
    try:
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
        except Exception as exc:
            if http_status_code(exc) == 400 and "thinking" in str(exc).lower() and "thinking_config" in config:
                retry_config = {key: value for key, value in config.items() if key != "thinking_config"}
                response = client.models.generate_content(model=model, contents=prompt, config=retry_config)
            else:
                raise
    except Exception:
        usage_log.record_call("location_rewrite", model, time.monotonic() - started, None, failed=True)
        raise
    usage_log.record_call("location_rewrite", model, time.monotonic() - started, response)
    return response


def rewrite_caption(
    caption: str,
    *,
    place_label: str,
    disabled: bool,
    category: str = "",
    region: str = "",
    altitude_m: float | None = None,
    fact: str = "",
    api_key: str | None = None,
    model: str | None = None,
    client: Any = None,
) -> str:
    """Return the new caption text. Raises AiError with a safe Polish message on any failure."""
    if client is None:
        if not api_key:
            raise AiError(_NO_KEY_MESSAGE)
        client = create_client(api_key)
    if not model:
        raise AiError("Nie ustawiono modelu tekstowego Gemini w config.yaml.")
    prompt = build_user_prompt(
        caption, place_label=place_label, disabled=disabled,
        category=category, region=region, altitude_m=altitude_m, fact=fact,
    )
    config = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "response_mime_type": "application/json",
        "response_json_schema": _RESPONSE_SCHEMA,
        "max_output_tokens": REWRITE_MAX_OUTPUT_TOKENS,
        "temperature": REWRITE_TEMPERATURE,
        "thinking_config": {"thinking_budget": REWRITE_THINKING_BUDGET},
    }
    try:
        response = _generate(client, model, prompt, config)
    except Exception as exc:  # the SDK message may echo request data: never show or log it
        status = http_status_code(exc)
        if status in (401, 403):
            raise AiError(_KEY_REJECTED_MESSAGE) from None
        if status == 429:
            raise AiError(_RATE_LIMIT_MESSAGE) from None
        raise AiError(_API_MESSAGE) from None
    return _parse_caption(getattr(response, "text", None))
