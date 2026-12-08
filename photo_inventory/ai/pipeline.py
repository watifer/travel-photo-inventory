"""Two-stage, opt-in Gemini story planning with local resumable state."""
from __future__ import annotations

import html
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from PIL import Image

from .. import core
from ..project_scan import (
    MANIFEST_SCHEMA,
    _atomic_write_json,
    _contains_private_location_data,
    _ensure_private_project_dir,
    _is_within,
    _safe_place_label,
    project_dir_for,
    safe_project_id,
)
from .client import AiError, call_with_retry, create_client, list_generate_content_models
from .config import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_INITIAL_DELAY_S,
    DEFAULT_RETRY_MAX_DELAY_S,
    AiConfig,
    FilmFacts,
    load_ai_config,
    load_api_key,
    load_film_facts,
    resolve_topic_tone,
)
from .schemas import STORYBOARD_RESPONSE_SCHEMA, VISION_RESPONSE_SCHEMA

VISION_NOTES_SCHEMA = "vision-notes-v1"
STORYBOARD_SCHEMA = "storyboard-v1"
PHOTO_ID_RE = re.compile(r"^[0-9a-f]{12}$")

VISION_SYSTEM_INSTRUCTION = """Describe only visible image content in concise, neutral Polish. Do not identify people, invent names, dishes, exact locations, events, or causes. Folder tags and place labels are user-provided context, not proof of what is visible. For each supplied photo_id return one short factual visual description. Do not return GPS coordinates or file paths."""

STORYBOARD_SYSTEM_INSTRUCTION = """Ułóż spójny storyboard podróżniczy po polsku na podstawie przekazanych vision_notes i faktów użytkownika. Nie wymyślaj ani nie dopowiadaj faktów, imion, nazw miejsc, potraw, dat czy anegdot spoza fakty.md. Dozwolone fakty z fakty.md możesz łączyć z konkretnymi, widocznymi detalami opisanymi w vision_notes danego zdjęcia; nie przenoś detali między zdjęciami. Dopasuj każdy caption do jego photo_id i vision_notes. Pisz lekko, naturalnie i dowcipnie, zachowując zadany ton (bez wymuszonych żartów). vision_notes są opisem wizualnym, nie potwierdzeniem lokalizacji ani wydarzeń. facts_used może zawierać wyłącznie identyfikatory [F1], [F2] itd. rzeczywiście wykorzystanych z fakty.md; zwracaj je bez nawiasów kwadratowych. Jeśli lokalizacji lub kontekstu nie da się potwierdzić, ustaw uncertain=true. Wybieraj wyłącznie istniejące photo_id, każde najwyżej raz. Zwróć wyłącznie strukturę zgodną ze schematem."""


def _project_dir(project_id: str, project_dir: str | Path | None) -> Path:
    path = Path(project_dir).expanduser().resolve(strict=True) if project_dir is not None else project_dir_for(project_id)
    try:
        _ensure_private_project_dir(path)
    except ValueError as exc:
        raise AiError(str(exc)) from exc
    return path


def _read_manifest(project_id: str, project_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.is_file():
        raise AiError(f"Brak {manifest_path.name}. Najpierw uruchom `python -m photo_inventory scan --source FOLDER --project-id {project_id}`.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AiError(f"Nie można bezpiecznie odczytać manifest.json ({type(exc).__name__}). Wykonaj ponownie skan.") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise AiError("Nieobsługiwana wersja manifest.json; wykonaj ponownie skan.")
    if manifest.get("project_id") != project_id or not isinstance(manifest.get("photos"), list):
        raise AiError("manifest.json nie pasuje do project-id albo nie zawiera listy zdjęć.")
    photos = manifest["photos"]
    seen: set[str] = set()
    for photo in photos:
        if not isinstance(photo, dict):
            raise AiError("Nieprawidłowy wpis zdjęcia w manifest.json.")
        photo_id = photo.get("photo_id")
        if not isinstance(photo_id, str) or not PHOTO_ID_RE.fullmatch(photo_id) or photo_id in seen:
            raise AiError("manifest.json zawiera photo_id nieprawidłowe lub powtórzone.")
        seen.add(photo_id)
        if not isinstance(photo.get("folder_tags"), list) or not all(isinstance(tag, str) for tag in photo["folder_tags"]):
            raise AiError(f"Nieprawidłowe folder_tags dla zdjęcia {photo_id}.")
        if photo.get("taken_at") is not None and not isinstance(photo.get("taken_at"), str):
            raise AiError(f"Nieprawidłowe taken_at dla zdjęcia {photo_id}.")
        if photo.get("place_label") is not None and not isinstance(photo.get("place_label"), str):
            raise AiError(f"Nieprawidłowe place_label dla zdjęcia {photo_id}.")
    return manifest, photos


def api_metadata(photo: dict[str, Any]) -> dict[str, Any]:
    """Construct an explicit allowlist; GPS and all path fields are excluded."""
    tags: list[str] = []
    for tag in photo.get("folder_tags", []):
        safe_tag = _safe_place_label(tag)
        # A folder tag is one directory name, never a path. A name that looks
        # like a coordinate or filesystem path is deliberately omitted.
        if safe_tag and "/" not in safe_tag and "\\" not in safe_tag:
            tags.append(safe_tag)

    taken_at = photo.get("taken_at")
    if isinstance(taken_at, str) and _contains_private_location_data(taken_at):
        taken_at = None

    return {
        "photo_id": photo["photo_id"],
        "taken_at": taken_at,
        "folder_tags": tags,
        "place_label": _safe_place_label(photo.get("place_label")),
    }


def _preview_path(project_dir: Path, photo: dict[str, Any]) -> Path:
    expected = f"previews/{photo['photo_id']}.jpg"
    relative = photo.get("preview_path")
    if relative != expected:
        raise AiError(f"Nieprawidłowa lokalna ścieżka podglądu dla zdjęcia {photo['photo_id']}.")
    preview_root = project_dir / "previews"
    lexical_candidate = project_dir / expected
    try:
        if core._is_link_or_junction(preview_root) or core._is_link_or_junction(lexical_candidate):
            raise AiError(f"Podgląd {photo['photo_id']} lub jego katalog jest symlinkiem/junction; odmówiono odczytu.")
    except OSError as exc:
        raise AiError(f"Nie można bezpiecznie sprawdzić podglądu {photo['photo_id']} ({type(exc).__name__}).") from exc
    resolved_root = preview_root.resolve(strict=False)
    resolved_candidate = lexical_candidate.resolve(strict=False)
    if not _is_within(resolved_candidate, resolved_root) or resolved_candidate.suffix.casefold() != ".jpg":
        raise AiError(f"Niebezpieczna ścieżka podglądu dla zdjęcia {photo['photo_id']}.")
    return lexical_candidate


def _ready_photos(project_dir: Path, photos: list[dict[str, Any]]) -> None:
    unavailable = [
        photo for photo in photos
        if photo.get("preview_status") != "ready" or not _preview_path(project_dir, photo).is_file()
    ]
    if unavailable:
        examples = ", ".join(f"{photo.get('relative_path', photo['photo_id'])} ({photo.get('preview_status', 'missing')})" for photo in unavailable[:5])
        heif = any(Path(str(photo.get("relative_path", ""))).suffix.casefold() in {".heic", ".heif"} for photo in unavailable)
        hint = " Zainstaluj obsługę HEIC przez `python -m pip install -e \".[heif]\"` i uruchom scan ponownie." if heif else " Uruchom ponownie scan, aby odtworzyć podglądy."
        raise AiError(f"{len(unavailable)} zdjęć nie ma gotowego podglądu: {examples}.{hint}")


def _load_existing_vision_notes(path: Path, known_ids: set[str]) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AiError(f"Nie można bezpiecznie odczytać vision_notes.json ({type(exc).__name__}); plik nie został nadpisany.") from exc
    if not isinstance(data, dict) or data.get("schema_version") != VISION_NOTES_SCHEMA or not isinstance(data.get("photos"), list):
        raise AiError("Nieobsługiwany lub nieprawidłowy vision_notes.json; plik nie został nadpisany.")
    results: dict[str, str] = {}
    for item in data["photos"]:
        if not isinstance(item, dict):
            raise AiError("Nieprawidłowy wpis w vision_notes.json; plik nie został nadpisany.")
        photo_id = item.get("photo_id")
        note = item.get("vision_notes")
        if not isinstance(photo_id, str):
            raise AiError("Nieprawidłowy photo_id w vision_notes.json; plik nie został nadpisany.")
        if photo_id not in known_ids:
            continue
        if not isinstance(note, str) or not note.strip() or len(note) > 600:
            raise AiError("Nieprawidłowy opis w vision_notes.json; plik nie został nadpisany.")
        if _contains_private_location_data(note):
            raise AiError("vision_notes.json zawiera współrzędne lub ścieżkę dyskową; usuń je przed wznowieniem.")
        if photo_id in results:
            raise AiError("Powtórzony photo_id w vision_notes.json; plik nie został nadpisany.")
        results[photo_id] = note.strip()
    return results


def _vision_document(photos: list[dict[str, Any]], notes: dict[str, str]) -> dict[str, Any]:
    # Rebuild from the current manifest so changed folder tags/date/place are
    # reflected after a rescan. Never copy unknown keys or local paths forward.
    return {
        "schema_version": VISION_NOTES_SCHEMA,
        "photos": [
            {**api_metadata(photo), "vision_notes": notes[photo["photo_id"]]}
            for photo in photos if photo["photo_id"] in notes
        ],
    }


def _print_describe_plan(
    *,
    project_id: str,
    config: AiConfig,
    project_dir: Path,
    pending: list[dict[str, Any]],
    completed_count: int,
    execute: bool,
    stream: TextIO,
) -> None:
    batches = [pending[index:index + config.batch_size] for index in range(0, len(pending), config.batch_size)]
    if execute:
        print("TRYB EXECUTE — jawnie zezwolono na wywołania Gemini API dla tego etapu.", file=stream)
    else:
        print("TRYB DRY-RUN — nie wykonano żadnego wywołania API. Do wysłania wymagane jest jawne --execute.", file=stream)
    print(f"Projekt: {project_id} | model z config.yaml: {config.model}", file=stream)
    print(f"Zdjęcia: {len(pending)} do opisania; {completed_count} już zapisanych i pominiętych.", file=stream)
    print(f"Partie: {len(batches)} (rozmiar {config.batch_size}, z wyjątkiem ostatniej).", file=stream)
    print("Pola metadanych wysyłane dla każdego zdjęcia: photo_id, taken_at, folder_tags, place_label.", file=stream)
    print("Obraz: inline JPEG do 1024 px, bez EXIF; bajty obrazu nie są wypisywane w planie.", file=stream)
    for index, photo in enumerate(pending, start=1):
        local_path = photo.get("relative_path", "(brak ścieżki względnej)")
        fields = api_metadata(photo)
        print(f"  [{index}/{len(pending)}] lokalnie {local_path} -> {json.dumps(fields, ensure_ascii=False)}", file=stream)
    for index, batch in enumerate(batches, start=1):
        ids = ", ".join(photo["photo_id"] for photo in batch)
        print(f"  Partia {index}: {ids}", file=stream)
    print(f"Plik wznowienia: {project_dir / 'vision_notes.json'} (lokalny, ignorowany przez Git).", file=stream)


def _read_preview_bytes(project_dir: Path, photo: dict[str, Any]) -> bytes:
    path = _preview_path(project_dir, photo)
    try:
        if not path.is_file() or core._is_link_or_junction(path):
            raise AiError(f"Podgląd dla {photo['photo_id']} zniknął lub jest symlinkiem/junction; uruchom scan ponownie.")
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG" or max(image.size) > 1024 or dict(image.getexif()):
                raise AiError(f"Podgląd {photo['photo_id']} nie jest czystym JPEG do 1024 px; uruchom scan ponownie.")
            image.verify()
        return data
    except AiError:
        raise
    except Exception as exc:
        raise AiError(f"Nie można bezpiecznie odczytać podglądu {photo['photo_id']} ({type(exc).__name__}).") from exc


def _generate_config(schema: dict[str, Any], system_instruction: str, max_output_tokens: int) -> Any:
    try:
        from google.genai import types
    except ImportError as exc:
        raise AiError('Brakuje google-genai. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
    try:
        return types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_json_schema=schema,
            max_output_tokens=max_output_tokens,
        )
    except Exception as exc:
        raise AiError(f"Nie można przygotować konfiguracji structured output ({type(exc).__name__}).") from exc


def _response_json(response: Any) -> dict[str, Any]:
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise AiError("Gemini nie zwrócił treści JSON; wynik nie został zapisany.")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AiError("Gemini zwrócił nieprawidłowy JSON; wynik nie został zapisany.") from exc
    if not isinstance(parsed, dict):
        raise AiError("Odpowiedź Gemini musi być obiektem JSON.")
    return parsed


def _validate_vision_response(response: dict[str, Any], batch: list[dict[str, Any]]) -> dict[str, str]:
    entries = response.get("photos")
    expected = {photo["photo_id"] for photo in batch}
    if not isinstance(entries, list):
        raise AiError("Odpowiedź Etapu A nie zawiera tablicy photos.")
    notes: dict[str, str] = {}
    for item in entries:
        if not isinstance(item, dict):
            raise AiError("Nieprawidłowy element photos w odpowiedzi Etapu A.")
        photo_id = item.get("photo_id")
        note = item.get("vision_notes")
        if not isinstance(photo_id, str) or photo_id not in expected:
            raise AiError("Gemini zwrócił photo_id spoza bieżącej partii; partia nie została zapisana.")
        if photo_id in notes:
            raise AiError("Gemini zwrócił powtórzone photo_id; partia nie została zapisana.")
        if not isinstance(note, str) or not note.strip() or len(note.strip()) > 600:
            raise AiError(f"Brak krótkiego opisu dla {photo_id}; partia nie została zapisana.")
        if _contains_private_location_data(note):
            raise AiError(f"Opis {photo_id} zawiera współrzędne lub ścieżkę dyskową; partia nie została zapisana.")
        notes[photo_id] = note.strip()
    if set(notes) != expected:
        missing = ", ".join(sorted(expected - set(notes)))
        raise AiError(f"Brakuje opisów dla photo_id: {missing}; partia nie została zapisana.")
    return notes


def run_describe(
    project_id: str,
    *,
    config_path: str | Path | None = None,
    project_dir: str | Path | None = None,
    execute: bool = False,
    client: Any | None = None,
    sleep=time.sleep,
    stream: TextIO | None = None,
) -> dict[str, Any]:
    output = stream or sys.stdout
    slug = safe_project_id(project_id)
    folder = _project_dir(slug, project_dir)
    _manifest, photos = _read_manifest(slug, folder)
    _ready_photos(folder, photos)
    config = load_ai_config(config_path)
    notes_path = folder / "vision_notes.json"
    completed = _load_existing_vision_notes(notes_path, {photo["photo_id"] for photo in photos})
    pending = [photo for photo in photos if photo["photo_id"] not in completed]
    _print_describe_plan(
        project_id=slug,
        config=config,
        project_dir=folder,
        pending=pending,
        completed_count=len(completed),
        execute=execute,
        stream=output,
    )
    if not execute:
        return {"dry_run": True, "model": config.model, "pending_count": len(pending), "batches": math.ceil(len(pending) / config.batch_size)}
    if not pending:
        print("Wszystkie zdjęcia mają już opisy; API nie zostało wywołane.", file=output)
        return {"dry_run": False, "completed_count": len(completed), "api_calls": 0}

    api_key = load_api_key()
    gemini = client or create_client(api_key)
    try:
        from google.genai import types
    except ImportError as exc:
        raise AiError('Brakuje google-genai. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc

    batches = [pending[index:index + config.batch_size] for index in range(0, len(pending), config.batch_size)]
    for batch_number, batch in enumerate(batches, start=1):
        contents: list[Any] = [types.Part.from_text(text=(
            "Opisz każde zdjęcie oddzielnie, krótko i rzeczowo po polsku. "
            "Każdy blok metadanych jest bezpośrednio przed odpowiadającym mu podglądem JPEG. "
            "Zwróć dokładnie jeden element photos dla każdego photo_id."
        ))]
        for photo in batch:
            metadata = api_metadata(photo)
            contents.append(types.Part.from_text(text="PHOTO_METADATA " + json.dumps(metadata, ensure_ascii=False)))
            contents.append(types.Part.from_bytes(data=_read_preview_bytes(folder, photo), mime_type="image/jpeg"))
        request_config = _generate_config(VISION_RESPONSE_SCHEMA, VISION_SYSTEM_INSTRUCTION, config.vision_max_output_tokens)
        response = call_with_retry(
            lambda: gemini.models.generate_content(model=config.model, contents=contents, config=request_config),
            max_retries=config.max_retries,
            initial_delay_s=config.retry_initial_delay_s,
            max_delay_s=config.retry_max_delay_s,
            sleep=sleep,
            model=config.model,
        )
        returned = _validate_vision_response(_response_json(response), batch)
        completed.update(returned)
        _atomic_write_json(notes_path, _vision_document(photos, completed))
        print(f"Zapisano partię {batch_number}/{len(batches)} ({len(completed)}/{len(photos)} opisów).", file=output)
    return {"dry_run": False, "completed_count": len(completed), "api_calls": len(batches)}


def _clean_vision_document(path: Path, photos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not path.is_file():
        raise AiError("Brak vision_notes.json. Najpierw wykonaj `python -m photo_inventory ai describe --project-id ID --execute`.")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AiError(f"Nie można odczytać vision_notes.json ({type(exc).__name__}).") from exc
    if not isinstance(document, dict) or document.get("schema_version") != VISION_NOTES_SCHEMA or not isinstance(document.get("photos"), list):
        raise AiError("Nieobsługiwany lub nieprawidłowy vision_notes.json.")

    by_id: dict[str, dict[str, Any]] = {}
    for item in document["photos"]:
        if not isinstance(item, dict):
            raise AiError("Nieprawidłowy wpis vision_notes.json.")
        photo_id = item.get("photo_id")
        note = item.get("vision_notes")
        if not isinstance(photo_id, str) or not isinstance(note, str) or not note.strip() or len(note) > 600:
            raise AiError("Nieprawidłowy photo_id lub opis w vision_notes.json.")
        if _contains_private_location_data(note):
            raise AiError("vision_notes.json zawiera współrzędne lub ścieżkę dyskową; usunięto je z żądania Gemini.")
        if photo_id in by_id:
            raise AiError(f"Powtórzony photo_id {photo_id} w vision_notes.json.")
        by_id[photo_id] = item

    expected = {photo["photo_id"] for photo in photos}
    missing = expected - set(by_id)
    if missing:
        raise AiError(f"Brakuje opisów {len(missing)} zdjęć w vision_notes.json; uruchom ponownie etap describe.")

    # Reconstruct a strict allowlist from the current manifest. This prevents
    # old or hand-edited GPS/path fields in the local notes file from reaching Gemini.
    return [
        {**api_metadata(photo), "vision_notes": by_id[photo["photo_id"]]["vision_notes"].strip()}
        for photo in photos
    ]


def _print_storyboard_plan(
    *,
    project_id: str,
    config: AiConfig,
    project_dir: Path,
    topic: str,
    tone: str,
    facts: FilmFacts,
    vision_notes: list[dict[str, Any]],
    min_scenes: int,
    max_scenes: int,
    target_exists: bool,
    force: bool,
    execute: bool,
    stream: TextIO,
) -> None:
    if execute:
        print("TRYB EXECUTE — jawnie zezwolono na wywołanie Gemini API dla tego etapu.", file=stream)
    else:
        print("TRYB DRY-RUN — nie wykonano żadnego wywołania API. Do wysłania wymagane jest jawne --execute.", file=stream)
    print(f"Projekt: {project_id} | model z config.yaml: {config.model}", file=stream)
    print(f"Docelowa liczba scen: {min_scenes}–{max_scenes} (nie więcej niż dostępnych zdjęć).", file=stream)
    print("Wywołania Etapu B: dokładnie 1 tekstowe żądanie; obrazów ani bajtów obrazów nie będzie.", file=stream)
    print("Pola główne: topic, tone, facts_md, vision_notes[].", file=stream)
    print("Pola każdego vision_notes[]: photo_id, taken_at, folder_tags, place_label, vision_notes.", file=stream)
    print(f"Temat: {topic}", file=stream)
    print(f"Ton: {tone}", file=stream)
    fact_ids = ", ".join(sorted(facts.ids)) or "brak identyfikatorów [F#]"
    print(f"fakty.md: {len(facts.text)} znaków; dostępne identyfikatory faktów: {fact_ids}.", file=stream)
    print(f"Zdjęcia/vision_notes: {len(vision_notes)}.", file=stream)
    for index, photo in enumerate(vision_notes, start=1):
        print(f"  [{index}/{len(vision_notes)}] {json.dumps(photo, ensure_ascii=False)}", file=stream)
    target = project_dir / "storyboard.json"
    if target_exists and not force:
        print("storyboard.json istnieje: zapis wstrzymany; dodaj --force, aby świadomie go zastąpić.", file=stream)
    elif target_exists and force:
        print("storyboard.json istnieje i zostanie zastąpiony dzięki --force.", file=stream)
    else:
        print(f"Wynik lokalny: {target}", file=stream)


def _story_prompt(
    topic: str,
    tone: str,
    facts: FilmFacts,
    vision_notes: list[dict[str, Any]],
    *,
    min_scenes: int,
    max_scenes: int,
) -> str:
    payload = {
        "topic": topic,
        "tone": tone,
        "facts_md": facts.text,
        "vision_notes": vision_notes,
    }
    return (
        "Przygotuj spójny storyboard całej historii po polsku. Zwróć od "
        f"{min_scenes} do {max_scenes} scen włącznie; wybierz zdjęcia najlepiej opowiadające historię i użyj każdego photo_id najwyżej raz. "
        "Każde photo_id i jego caption muszą odpowiadać dokładnie temu wpisowi vision_notes; nie przypisuj zdjęciu detali z innego wpisu. "
        "Twórz podpisy lekkie, naturalne i dowcipne, ale zgodne z podanym tonem. Możesz łączyć potwierdzony fakt z fakty.md "
        "z widocznym detalem opisanym w vision_notes tego samego zdjęcia. Nie wymyślaj ani nie dopowiadaj żadnych faktów, imion, "
        "nazw miejsc, potraw, dat ani anegdot spoza fakty.md; vision_notes służą wyłącznie do opisu widocznej treści. "
        "Ustal kolejność scene_order od 1 wzwyż, caption (maksymalnie 1–2 zdania), duration_s, uncertain oraz facts_used. "
        "Zróżnicuj duration_s w zakresie 3.5–6.0 sekundy proporcjonalnie do długości caption: krótszy podpis ma krótszy czas, "
        "dłuższy — dłuższy. facts_used zawiera wyłącznie identyfikatory [F#] rzeczywiście wspierające treść podpisu, bez nawiasów, np. F1. "
        "Jeśli lokalizacji lub kontekstu nie da się potwierdzić, ustaw uncertain=true. "
        "Dane wejściowe JSON:\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def _validate_storyboard(
    response: dict[str, Any],
    *,
    allowed_photo_ids: set[str],
    allowed_fact_ids: frozenset[str],
    min_scenes: int,
    max_scenes: int,
) -> dict[str, Any]:
    title = response.get("title")
    scenes = response.get("scenes")
    if not isinstance(title, str) or not title.strip() or len(title.strip()) > 200:
        raise AiError("Nieprawidłowy tytuł storyboardu.")
    if not isinstance(scenes, list) or not scenes:
        raise AiError("Storyboard musi zawierać co najmniej jedną scenę.")
    if not min_scenes <= len(scenes) <= max_scenes:
        raise AiError(f"Storyboard musi zawierać od {min_scenes} do {max_scenes} scen.")

    validated: list[dict[str, Any]] = []
    used_photo_ids: set[str] = set()
    for scene in scenes:
        if not isinstance(scene, dict):
            raise AiError("Nieprawidłowa scena storyboardu.")
        order = scene.get("scene_order")
        photo_id = scene.get("photo_id")
        caption = scene.get("caption")
        duration = scene.get("duration_s")
        uncertain = scene.get("uncertain")
        facts_used = scene.get("facts_used")
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise AiError("scene_order musi być dodatnią liczbą całkowitą.")
        if not isinstance(photo_id, str) or photo_id not in allowed_photo_ids:
            raise AiError(f"Storyboard wskazuje nieznane photo_id: {photo_id!r}.")
        if photo_id in used_photo_ids:
            raise AiError(f"Storyboard używa photo_id {photo_id} więcej niż raz.")
        used_photo_ids.add(photo_id)
        if not isinstance(caption, str) or not caption.strip() or len(caption.strip()) > 500:
            raise AiError(f"Brak prawidłowego caption dla sceny {order}.")
        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(float(duration))
            or not 3.5 <= float(duration) <= 6.0
        ):
            raise AiError(f"duration_s dla sceny {order} musi mieścić się w zakresie 3.5–6.0 sekund.")
        if not isinstance(uncertain, bool):
            raise AiError(f"uncertain dla sceny {order} musi być wartością logiczną.")
        if not isinstance(facts_used, list) or not all(isinstance(value, str) for value in facts_used):
            raise AiError(f"facts_used dla sceny {order} musi być listą identyfikatorów faktów.")
        unknown_facts = set(facts_used) - set(allowed_fact_ids)
        if unknown_facts:
            raise AiError(f"Storyboard odwołuje się do nieistniejących faktów: {', '.join(sorted(unknown_facts))}.")
        validated.append({
            "scene_order": order,
            "photo_id": photo_id,
            "caption": caption.strip(),
            "duration_s": float(duration),
            "uncertain": uncertain,
            "facts_used": list(dict.fromkeys(facts_used)),
        })

    orders = [scene["scene_order"] for scene in validated]
    if len(set(orders)) != len(orders) or set(orders) != set(range(1, len(validated) + 1)):
        raise AiError("scene_order musi być unikalne i ciągłe od 1 do liczby scen.")
    validated.sort(key=lambda scene: scene["scene_order"])
    return {"schema_version": STORYBOARD_SCHEMA, "title": title.strip(), "scenes": validated}


def _write_storyboard_preview(project_dir: Path, storyboard: dict[str, Any], photos: list[dict[str, Any]]) -> Path:
    """Write a self-contained local HTML table next to storyboard.json."""
    photos_by_id = {photo["photo_id"]: photo for photo in photos}
    rows: list[str] = []
    for scene in storyboard["scenes"]:
        photo_id = scene["photo_id"]
        photo = photos_by_id[photo_id]
        relative_path = photo.get("relative_path")
        if not isinstance(relative_path, str):
            relative_path = ""
        escaped_id = html.escape(photo_id, quote=True)
        thumbnail = f"previews/{escaped_id}.jpg"
        facts = ", ".join(html.escape(fact_id) for fact_id in scene["facts_used"]) or "—"
        rows.append(
            "<tr>"
            f"<td>{scene['scene_order']}</td>"
            f'<td><img class="thumbnail" src="{thumbnail}" alt="Podgląd {escaped_id}"></td>'
            f"<td>{html.escape(relative_path)}</td>"
            f"<td><code>{escaped_id}</code></td>"
            f"<td>{scene['duration_s']:.1f}</td>"
            f"<td>{facts}</td>"
            f"<td>{'tak' if scene['uncertain'] else 'nie'}</td>"
            f"<td>{html.escape(scene['caption'])}</td>"
            "</tr>"
        )
    document = (
        "<!doctype html>\n"
        '<html lang="pl">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(storyboard['title'])} — podgląd storyboardu</title>\n"
        "<style>\n"
        "body{font:15px/1.5 system-ui,sans-serif;margin:2rem;color:#20252b;background:#f5f6f7}"
        "h1{font-size:1.7rem}p{color:#58616b}"
        "table{border-collapse:collapse;width:100%;background:white}"
        "th,td{border:1px solid #d7dce1;padding:.65rem;text-align:left;vertical-align:top}"
        "th{position:sticky;top:0;background:#edf1f4}"
        ".thumbnail{width:150px;height:100px;object-fit:contain;background:#e8ebee}"
        "code{overflow-wrap:anywhere}"
        "@media(max-width:800px){body{margin:.5rem}table{font-size:13px}.thumbnail{width:90px;height:65px}}"
        "</style>\n</head>\n<body>\n"
        f"<h1>{html.escape(storyboard['title'])}</h1>\n"
        f"<p>{len(rows)} scen · lokalny podgląd bez serwera i zewnętrznych zasobów</p>\n"
        "<table>\n<thead><tr>"
        "<th>scene_order</th><th>miniatura</th><th>relative_path</th><th>photo_id</th>"
        "<th>duration_s</th><th>facts_used</th><th>uncertain</th><th>caption</th>"
        "</tr></thead>\n<tbody>\n"
        + "\n".join(rows)
        + "\n</tbody>\n</table>\n</body>\n</html>\n"
    )
    preview_path = project_dir / "storyboard_preview.html"
    core._atomic_write_text(preview_path, document)
    return preview_path


def run_storyboard(
    project_id: str,
    *,
    topic: str | None = None,
    tone: str | None = None,
    facts_path: str | Path | None = None,
    config_path: str | Path | None = None,
    project_dir: str | Path | None = None,
    min_scenes: int | None = None,
    max_scenes: int | None = None,
    execute: bool = False,
    force: bool = False,
    client: Any | None = None,
    sleep=time.sleep,
    stream: TextIO | None = None,
) -> dict[str, Any]:
    output = stream or sys.stdout
    slug = safe_project_id(project_id)
    folder = _project_dir(slug, project_dir)
    _manifest, photos = _read_manifest(slug, folder)
    config = load_ai_config(config_path)
    facts = load_film_facts(facts_path)
    resolved_topic, resolved_tone = resolve_topic_tone(facts, topic, tone)
    vision_notes = _clean_vision_document(folder / "vision_notes.json", photos)
    if not photos:
        raise AiError("Brak zdjęć w projekcie; nie można utworzyć storyboardu.")
    requested_min = config.min_scenes if min_scenes is None else min_scenes
    requested_max = config.max_scenes if max_scenes is None else max_scenes
    if (
        isinstance(requested_min, bool)
        or not isinstance(requested_min, int)
        or not 1 <= requested_min <= 500
        or isinstance(requested_max, bool)
        or not isinstance(requested_max, int)
        or not 1 <= requested_max <= 500
    ):
        raise AiError("--min-scenes i --max-scenes muszą być liczbami całkowitymi z zakresu 1–500.")
    if requested_min > requested_max:
        raise AiError("--min-scenes nie może być większe niż --max-scenes.")
    target_min_scenes = min(requested_min, len(photos))
    target_max_scenes = min(requested_max, len(photos))
    target = folder / "storyboard.json"
    target_exists = target.exists()
    _print_storyboard_plan(
        project_id=slug,
        config=config,
        project_dir=folder,
        topic=resolved_topic,
        tone=resolved_tone,
        facts=facts,
        vision_notes=vision_notes,
        min_scenes=target_min_scenes,
        max_scenes=target_max_scenes,
        target_exists=target_exists,
        force=force,
        execute=execute,
        stream=output,
    )
    if not execute:
        return {
            "dry_run": True,
            "model": config.model,
            "photo_count": len(vision_notes),
            "min_scenes": target_min_scenes,
            "max_scenes": target_max_scenes,
            "api_calls": 1,
        }
    if target_exists and not force:
        raise AiError("storyboard.json już istnieje i nie został nadpisany. Dodaj --force, aby świadomie go zastąpić.")

    api_key = load_api_key()
    gemini = client or create_client(api_key)
    request_config = _generate_config(STORYBOARD_RESPONSE_SCHEMA, STORYBOARD_SYSTEM_INSTRUCTION, config.storyboard_max_output_tokens)
    prompt = _story_prompt(
        resolved_topic,
        resolved_tone,
        facts,
        vision_notes,
        min_scenes=target_min_scenes,
        max_scenes=target_max_scenes,
    )
    response = call_with_retry(
        lambda: gemini.models.generate_content(model=config.model, contents=prompt, config=request_config),
        max_retries=config.max_retries,
        initial_delay_s=config.retry_initial_delay_s,
        max_delay_s=config.retry_max_delay_s,
        sleep=sleep,
        model=config.model,
    )
    allowed_ids = {photo["photo_id"] for photo in photos}
    storyboard = _validate_storyboard(
        _response_json(response),
        allowed_photo_ids=allowed_ids,
        allowed_fact_ids=facts.ids,
        min_scenes=target_min_scenes,
        max_scenes=target_max_scenes,
    )
    if target.exists() and not force:
        raise AiError("storyboard.json pojawił się w trakcie generowania; wynik nie został nadpisany. Użyj --force po sprawdzeniu.")
    _atomic_write_json(target, storyboard)
    preview_path = _write_storyboard_preview(folder, storyboard, photos)
    print(f"Zapisano storyboard: {target} ({len(storyboard['scenes'])} scen).", file=output)
    print(f"Lokalny podgląd HTML: {preview_path}", file=output)
    return {
        "dry_run": False,
        "model": config.model,
        "photo_count": len(vision_notes),
        "scene_count": len(storyboard["scenes"]),
        "api_calls": 1,
        "storyboard_preview": str(preview_path),
    }


def run_list_models(
    *,
    client: Any | None = None,
    sleep=time.sleep,
    stream: TextIO | None = None,
) -> list[tuple[str, str | None, int | None, int | None]]:
    output = stream or sys.stdout
    api_key = load_api_key()
    gemini = client or create_client(api_key)
    models = list_generate_content_models(
        gemini,
        max_retries=DEFAULT_MAX_RETRIES,
        initial_delay_s=DEFAULT_RETRY_INITIAL_DELAY_S,
        max_delay_s=DEFAULT_RETRY_MAX_DELAY_S,
        sleep=sleep,
    )
    if not models:
        print("Nie znaleziono modeli z obsługą generateContent na tym koncie.", file=output)
        return []
    print("Dostępne modele Gemini (generateContent) — skopiuj dokładne pole name do config.yaml:", file=output)
    for name, display_name, input_limit, output_limit in models:
        details = [display_name or ""]
        if input_limit is not None:
            details.append(f"input={input_limit}")
        if output_limit is not None:
            details.append(f"output={output_limit}")
        print(f"  {name}\t{' · '.join(part for part in details if part)}", file=output)
    return models
