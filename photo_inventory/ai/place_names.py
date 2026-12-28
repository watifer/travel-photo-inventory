"""Latin-script names for non-Latin Google place names: one fast text request per batch.

Text only: no Google Search, no images. `thinking_budget=0` keeps it quick. Errors are never raised to the
caller and never include the API key; a failed batch simply leaves the names untranslated (they stay hidden).
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Sequence

from . import usage_log
from .client import create_client

NAME_BATCH_MAX = 20
NAME_MAX_OUTPUT_TOKENS = 1024
NAME_TEMPERATURE = 0.1

SYSTEM_INSTRUCTION = (
    "Dostajesz numerowaną listę nazw miejsc zapisanych w alfabecie innym niż łaciński (arabskim, CJK, cyrylicą, "
    "tajskim itd.). Zwróć wyłącznie JSON {\"names\": [...]} z jedną pozycją na każdą nazwę, w tej samej kolejności. "
    "Każda pozycja to nazwa miejsca w alfabecie łacińskim (transliteracja lub angielskie tłumaczenie, np. "
    "„عين حشير وأشجار التبلدي” -> „Ayn Hashir and Tblidi Trees”). Bez opisów, bez cudzysłowów, bez numeracji. "
    "Jeśli nie wiesz, zwróć pusty ciąg."
)
_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"names": {"type": "array", "items": {"type": "string"}}},
    "required": ["names"],
}


def translate_place_names(names: Sequence[str], *, client: Any, model: str) -> list[str]:
    """Translations aligned with `names` ('' where unknown). Never raises."""
    items = [str(name or "")[:200] for name in names][:NAME_BATCH_MAX]
    if not items:
        return []
    prompt = "Nazwy:\n" + "\n".join(f"{index}. {name}" for index, name in enumerate(items, start=1))
    config = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "response_mime_type": "application/json",
        "response_json_schema": _RESPONSE_SCHEMA,
        "max_output_tokens": NAME_MAX_OUTPUT_TOKENS,
        "temperature": NAME_TEMPERATURE,
        "thinking_config": {"thinking_budget": 0},
    }
    label = f"place_names_translate ({len(items)} nazw)"
    started = time.monotonic()
    try:
        response = client.models.generate_content(model=model, contents=prompt, config=config)
    except Exception:  # network, quota: the names stay untranslated (and hidden)
        usage_log.record_call(label, model, time.monotonic() - started, None, failed=True)
        return [""] * len(items)
    usage_log.record_call(label, model, time.monotonic() - started, response)
    try:
        data = json.loads(getattr(response, "text", None) or "{}")
    except Exception:  # bad JSON: the names stay untranslated (and hidden)
        return [""] * len(items)
    answers = data.get("names") if isinstance(data, dict) else None
    if not isinstance(answers, list):
        return [""] * len(items)
    cleaned = [str(answer).strip() if isinstance(answer, str) else "" for answer in answers[:len(items)]]
    return cleaned + [""] * (len(items) - len(cleaned))


def make_name_translator(api_key: str | None, model: str | None) -> Callable[[list[str]], list[str]] | None:
    """A batch translator for locations.translate_stop_names, or None without a key (nothing is sent then)."""
    if not api_key or not model:
        return None
    client = create_client(api_key)

    def translate(names: list[str]) -> list[str]:
        out: list[str] = []
        for start in range(0, len(names), NAME_BATCH_MAX):
            out.extend(translate_place_names(names[start:start + NAME_BATCH_MAX], client=client, model=model))
        return out

    return translate


__all__ = ["translate_place_names", "make_name_translator", "NAME_BATCH_MAX"]
