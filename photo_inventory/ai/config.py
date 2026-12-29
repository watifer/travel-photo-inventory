"""Private Gemini configuration and facts-file helpers."""
from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from .client import AiError
from ..project_scan import _contains_private_location_data


DEFAULT_BATCH_SIZE = 12
# Describe runs batch 1 in the main thread, then 2 worker threads by default (no RPM limiter exists for describe).
DEFAULT_DESCRIBE_MAX_WORKERS = 2
DESCRIBE_MAX_WORKERS_LIMITS = (1, 6)
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_INITIAL_DELAY_S = 1.0
DEFAULT_RETRY_MAX_DELAY_S = 16.0
DEFAULT_VISION_MAX_OUTPUT_TOKENS = 8192
DEFAULT_STORYBOARD_MAX_OUTPUT_TOKENS = 16384
DEFAULT_MIN_SCENES = 15
DEFAULT_MAX_SCENES = 35
DEFAULT_MAX_VISION_PHOTOS = 150
DEFAULT_STORYBOARD_VISUAL_REVIEW = True
DEFAULT_STORYBOARD_VISUAL_MAX_CANDIDATES = 40
DEFAULT_STORYBOARD_VISUAL_THUMBNAIL_PX = 512
DEFAULT_STORYBOARD_OVERSAMPLE_EXTRA = 6
DEFAULT_PACE = "naturalne"
PACE_VALUES = ("spokojne", "naturalne", "dynamiczne")
MAX_STORY_SCENES = 1000
MODEL_PLACEHOLDER = "SET_MODEL_FROM_LIST_MODELS"
MODEL_NAME_RE = re.compile(r"^(?:(?:models|tunedModels)/)?[A-Za-z0-9][A-Za-z0-9._-]{0,159}$")


def normalize_model_name(name: str) -> str:
    """Return the canonical bare Gemini model name used by config and the UI."""
    value = name.strip()
    return value.removeprefix("models/")


@dataclass(frozen=True)
class AiConfig:
    model: str
    batch_size: int = DEFAULT_BATCH_SIZE
    describe_max_workers: int = DEFAULT_DESCRIBE_MAX_WORKERS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_initial_delay_s: float = DEFAULT_RETRY_INITIAL_DELAY_S
    retry_max_delay_s: float = DEFAULT_RETRY_MAX_DELAY_S
    vision_max_output_tokens: int = DEFAULT_VISION_MAX_OUTPUT_TOKENS
    storyboard_max_output_tokens: int = DEFAULT_STORYBOARD_MAX_OUTPUT_TOKENS
    min_scenes: int = DEFAULT_MIN_SCENES
    max_scenes: int = DEFAULT_MAX_SCENES
    max_vision_photos: int = DEFAULT_MAX_VISION_PHOTOS
    pace: str = DEFAULT_PACE
    vision_model: str | None = None
    use_folder_tags: bool = False
    storyboard_visual_review: bool = DEFAULT_STORYBOARD_VISUAL_REVIEW
    storyboard_visual_max_candidates: int = DEFAULT_STORYBOARD_VISUAL_MAX_CANDIDATES
    storyboard_visual_thumbnail_px: int = DEFAULT_STORYBOARD_VISUAL_THUMBNAIL_PX
    storyboard_oversample_extra: int = DEFAULT_STORYBOARD_OVERSAMPLE_EXTRA
    storyboard_style_examples_path: str | None = None


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_ai_config(path: str | os.PathLike[str] | None = None) -> AiConfig:
    config_path = Path(path).expanduser() if path is not None else repository_root() / "config.yaml"
    if not config_path.is_file():
        raise AiError(
            f"Nie znaleziono {config_path.name}. Skopiuj config.example.yaml do config.yaml "
            "i ustaw model wybrany przez `python -m photo_inventory ai --list-models`."
        )
    try:
        import yaml
    except ImportError as exc:
        raise AiError('Brakuje PyYAML. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise AiError(f"Nie można odczytać konfiguracji {config_path.name}: {type(exc).__name__}.") from exc
    if not isinstance(raw, dict):
        raise AiError(f"{config_path.name} musi zawierać obiekt YAML z polem `model`.")

    model = raw.get("model")
    if (
        not isinstance(model, str)
        or not model.strip()
        or model.strip() == MODEL_PLACEHOLDER
        or not MODEL_NAME_RE.fullmatch(model.strip())
    ):
        raise AiError(
            f"Ustaw prawidłową nazwę modelu (np. `models/gemini-...`) w {config_path.name}; "
            "sprawdź dostępne modele poleceniem `python -m photo_inventory ai --list-models`."
        )
    model = normalize_model_name(model)
    vision_model = raw.get("vision_model")
    if isinstance(vision_model, str) and not vision_model.strip():
        vision_model = None
    if vision_model is not None and (
        not isinstance(vision_model, str)
        or not MODEL_NAME_RE.fullmatch(vision_model.strip())
        or vision_model.strip() == MODEL_PLACEHOLDER
    ):
        raise AiError(f"Pole `vision_model` w {config_path.name} musi być pustym tekstem albo prawidłową nazwą modelu.")
    if isinstance(vision_model, str):
        vision_model = normalize_model_name(vision_model)

    def integer(name: str, default: int, low: int, high: int) -> int:
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise AiError(f"Pole `{name}` w {config_path.name} musi być liczbą całkowitą z zakresu {low}–{high}.")
        return value

    def clamped_integer(name: str, default: int, low: int, high: int) -> int:
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int):
            raise AiError(f"Pole `{name}` w {config_path.name} musi być liczbą całkowitą.")
        return min(high, max(low, value))

    def number(name: str, default: float, low: float, high: float) -> float:
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
            raise AiError(f"Pole `{name}` w {config_path.name} musi być liczbą z zakresu {low}–{high}.")
        return float(value)

    min_scenes = integer("min_scenes", DEFAULT_MIN_SCENES, 1, MAX_STORY_SCENES)
    max_scenes = integer("max_scenes", DEFAULT_MAX_SCENES, 1, MAX_STORY_SCENES)
    if min_scenes > max_scenes:
        raise AiError(f"Pole `min_scenes` w {config_path.name} nie może być większe niż `max_scenes`.")
    pace = raw.get("pace", DEFAULT_PACE)
    if not isinstance(pace, str) or pace not in PACE_VALUES:
        raise AiError(f"Pole `pace` w {config_path.name} musi mieć wartość: {', '.join(PACE_VALUES)}.")
    ai_options = raw.get("ai", {})
    if not isinstance(ai_options, dict):
        ai_options = {}
    use_folder_tags = ai_options.get("use_folder_tags", False)
    if not isinstance(use_folder_tags, bool):
        use_folder_tags = False

    storyboard_visual_review = raw.get("storyboard_visual_review", DEFAULT_STORYBOARD_VISUAL_REVIEW)
    if not isinstance(storyboard_visual_review, bool):
        raise AiError(f"Pole `storyboard_visual_review` w {config_path.name} musi mieć wartość true albo false.")

    style_examples_value = raw.get("storyboard_style_examples_path")
    style_examples_path: str | None = None
    if isinstance(style_examples_value, str) and style_examples_value.strip():
        configured_path = Path(style_examples_value.strip()).expanduser()
        if not configured_path.is_absolute():
            configured_path = config_path.parent / configured_path
        try:
            style_examples_path = str(configured_path.resolve(strict=False))
        except (OSError, RuntimeError, ValueError):
            warnings.warn(
                f"Nie można rozwiązać storyboard_style_examples_path z {config_path.name}; "
                "zostaną użyte wbudowane przykłady stylu.",
                RuntimeWarning,
                stacklevel=2,
            )
    elif style_examples_value is not None and not isinstance(style_examples_value, str):
        warnings.warn(
            f"storyboard_style_examples_path w {config_path.name} musi być ścieżką tekstową; "
            "zostaną użyte wbudowane przykłady stylu.",
            RuntimeWarning,
            stacklevel=2,
        )

    return AiConfig(
        model=model.strip(),
        vision_model=vision_model,
        batch_size=integer("batch_size", DEFAULT_BATCH_SIZE, 10, 15),
        describe_max_workers=clamped_integer(
            "describe_max_workers", DEFAULT_DESCRIBE_MAX_WORKERS, *DESCRIBE_MAX_WORKERS_LIMITS,
        ),
        max_retries=integer("max_retries", DEFAULT_MAX_RETRIES, 0, 10),
        retry_initial_delay_s=number("retry_initial_delay_s", DEFAULT_RETRY_INITIAL_DELAY_S, 0.1, 60.0),
        retry_max_delay_s=number("retry_max_delay_s", DEFAULT_RETRY_MAX_DELAY_S, 0.1, 300.0),
        vision_max_output_tokens=integer("vision_max_output_tokens", DEFAULT_VISION_MAX_OUTPUT_TOKENS, 512, 32768),
        storyboard_max_output_tokens=integer("storyboard_max_output_tokens", DEFAULT_STORYBOARD_MAX_OUTPUT_TOKENS, 1024, 32768),
        min_scenes=min_scenes,
        max_scenes=max_scenes,
        max_vision_photos=integer("max_vision_photos", DEFAULT_MAX_VISION_PHOTOS, 0, 5000),
        pace=pace,
        use_folder_tags=use_folder_tags,
        storyboard_visual_review=storyboard_visual_review,
        storyboard_visual_max_candidates=integer("storyboard_visual_max_candidates", DEFAULT_STORYBOARD_VISUAL_MAX_CANDIDATES, 1, 1000),
        storyboard_visual_thumbnail_px=integer("storyboard_visual_thumbnail_px", DEFAULT_STORYBOARD_VISUAL_THUMBNAIL_PX, 1, 512),
        storyboard_oversample_extra=integer("storyboard_oversample_extra", DEFAULT_STORYBOARD_OVERSAMPLE_EXTRA, 1, 1000),
        storyboard_style_examples_path=style_examples_path,
    )


def _validate_storyboard_style_examples(value: Any) -> list[dict[str, Any]]:
    if (
        not isinstance(value, dict)
        or isinstance(value.get("version"), bool)
        or not isinstance(value.get("version"), int)
        or value.get("version") != 1
        or set(value) != {"version", "examples"}
    ):
        raise ValueError("oczekiwano obiektu version: 1 i examples")
    examples = value.get("examples")
    if not isinstance(examples, list) or not 1 <= len(examples) <= 8:
        raise ValueError("examples musi zawierać od 1 do 8 sekwencji")
    cleaned_examples: list[dict[str, Any]] = []
    for example in examples:
        if not isinstance(example, dict) or set(example) - {"label", "user_note", "frames"}:
            raise ValueError("nieprawidłowe pola sekwencji przykładowej")
        label = example.get("label")
        frames = example.get("frames")
        if not isinstance(label, str) or not label.strip() or len(label.strip()) > 100:
            raise ValueError("label przykładu musi być krótkim tekstem")
        if not isinstance(frames, list) or not 2 <= len(frames) <= 4:
            raise ValueError("każda sekwencja przykładowa musi zawierać 2–4 frames")
        clean_example: dict[str, Any] = {"label": label.strip()}
        if "user_note" in example:
            note = example["user_note"]
            if not isinstance(note, str) or len(note.strip()) > 400:
                raise ValueError("user_note musi być tekstem do 400 znaków")
            if note.strip():
                clean_example["user_note"] = note.strip()
        clean_frames: list[dict[str, Any]] = []
        for frame in frames:
            if not isinstance(frame, dict) or set(frame) != {"visual_context", "silent", "caption"}:
                raise ValueError("każdy frame wymaga wyłącznie visual_context, silent i caption")
            visual_context, silent, caption = frame.get("visual_context"), frame.get("silent"), frame.get("caption")
            if not isinstance(visual_context, str) or not visual_context.strip() or len(visual_context.strip()) > 600:
                raise ValueError("visual_context musi być tekstem do 600 znaków")
            if not isinstance(silent, bool):
                raise ValueError("silent przykładu musi być wartością logiczną")
            if not isinstance(caption, str) or len(caption) > 500:
                raise ValueError("caption przykładu musi być tekstem do 500 znaków")
            # Keep the field order used for the Step 2 structured-output contract.
            clean_frames.append({
                "visual_context": visual_context.strip(),
                "silent": silent,
                "caption": caption.strip(),
            })
        clean_example["frames"] = clean_frames
        cleaned_examples.append(clean_example)
    return cleaned_examples


def load_storyboard_style_examples(path: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """Load bounded style examples, warning and falling back to the package copy."""
    default_path = Path(__file__).with_name("style_examples.yaml")
    try:
        requested_path = Path(path).expanduser() if path is not None else default_path
    except (TypeError, ValueError):
        warnings.warn(
            "Nieprawidłowa storyboard_style_examples_path; używam wbudowanych przykładów stylu.",
            RuntimeWarning,
            stacklevel=2,
        )
        requested_path = default_path

    def read_examples(source: Path) -> list[dict[str, Any]]:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is not installed") from exc
        try:
            raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ValueError(f"{type(exc).__name__}") from exc
        return _validate_storyboard_style_examples(raw)

    try:
        return read_examples(requested_path)
    except (OSError, UnicodeError, RuntimeError, ValueError, TypeError) as exc:
        try:
            same_as_default = requested_path.resolve(strict=False) == default_path.resolve(strict=False)
        except (OSError, RuntimeError, ValueError):
            same_as_default = False
        if same_as_default:
            warnings.warn(
                f"Nie można wczytać wbudowanych przykładów stylu ({type(exc).__name__}); pomijam przykłady.",
                RuntimeWarning,
                stacklevel=2,
            )
            return []
        warnings.warn(
            f"Nie można wczytać storyboard_style_examples_path ({type(exc).__name__}); używam wbudowanych przykładów stylu.",
            RuntimeWarning,
            stacklevel=2,
        )
        try:
            return read_examples(default_path)
        except (OSError, UnicodeError, RuntimeError, ValueError, TypeError) as fallback_exc:
            warnings.warn(
                f"Nie można wczytać wbudowanych przykładów stylu ({type(fallback_exc).__name__}); pomijam przykłady.",
                RuntimeWarning,
                stacklevel=2,
            )
            return []


def load_api_key(env_path: str | os.PathLike[str] | None = None) -> str:
    dotenv_path = Path(env_path).expanduser() if env_path is not None else repository_root() / ".env"
    if dotenv_path.is_file():
        try:
            from dotenv import dotenv_values
        except ImportError as exc:
            raise AiError('Brakuje python-dotenv. Zainstaluj dodatki AI: python -m pip install -e ".[ai]".') from exc
        try:
            from_file = dotenv_values(dotenv_path).get("GEMINI_API_KEY")
        except (OSError, UnicodeError) as exc:
            raise AiError(f"Nie można odczytać klucza z .env ({type(exc).__name__}).") from exc
        if isinstance(from_file, str) and from_file.strip():
            return from_file.strip()
    from_environment = os.environ.get("GEMINI_API_KEY", "").strip()
    if from_environment:
        return from_environment
    creator_secret_path = repository_root() / "data" / "creator_secrets.json"
    if creator_secret_path.is_file():
        try:
            secret_data = json.loads(creator_secret_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise AiError("Nie można odczytać lokalnego klucza Kreatora; zapisz go ponownie w Ustawieniach.") from exc
        local_key = secret_data.get("GEMINI_API_KEY") if isinstance(secret_data, dict) else None
        if isinstance(local_key, str) and local_key.strip():
            return local_key.strip()
    raise AiError(
        "Brak klucza Gemini. Dodaj GEMINI_API_KEY=... do lokalnego .env "
        "(plik jest ignorowany przez Git), ustaw zmienną środowiskową albo zapisz klucz w Ustawieniach Kreatora."
    )


# Fact IDs are explicit bullet markers. Heading parsing accepts every Markdown
# level and section-title suffix instead of requiring one exact heading string.
_FACT_ID_RE = re.compile(r"(?im)^\s*[-*+]\s*\[(F\d+)\]\s+")
_MARKDOWN_HEADING_RE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*#*\s*$")
_FACT_SECTION_TITLE_RE = re.compile(r"(?i)^potwierdzone fakty(?:$|[\s:—–(-])")


def _fact_ids(text: str) -> frozenset[str]:
    lines = text.splitlines()
    selected_lines: list[str] = []
    matched_section = False
    for index, line in enumerate(lines):
        heading = _MARKDOWN_HEADING_RE.match(line)
        if not heading or not _FACT_SECTION_TITLE_RE.match(heading.group(2).strip()):
            continue
        matched_section = True
        level = len(heading.group(1))
        for following_line in lines[index + 1:]:
            next_heading = _MARKDOWN_HEADING_RE.match(following_line)
            if next_heading and len(next_heading.group(1)) <= level:
                break
            selected_lines.append(following_line)
    if not matched_section:
        # Legacy and personal files need not have a dedicated facts heading.
        selected_lines = lines
    return frozenset(fact_id for line in selected_lines for fact_id in _FACT_ID_RE.findall(line))


@dataclass(frozen=True)
class FilmFacts:
    text: str
    ids: frozenset[str]
    topic: str | None
    tone: str | None


def load_film_facts(path: str | os.PathLike[str] | None = None) -> FilmFacts:
    if path is None:
        # Never inherit repository/CWD facts implicitly: those may belong to a
        # different trip. Notes are loaded only when explicitly selected.
        return FilmFacts(text="", ids=frozenset(), topic=None, tone=None)
    facts_path = Path(path).expanduser()
    if not facts_path.is_file():
        raise AiError(f"Nie znaleziono pliku notatek {facts_path.name}.")
    try:
        text = facts_path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError) as exc:
        raise AiError(f"Nie można odczytać {facts_path.name}: {type(exc).__name__}.") from exc
    if not text:
        return FilmFacts(text="", ids=frozenset(), topic=None, tone=None)
    if _contains_private_location_data(text):
        raise AiError(
            f"Plik {facts_path.name} zawiera surowe współrzędne GPS lub ścieżkę dyskową. "
            "Usuń je, aby nie trafiły do Gemini API."
        )

    topic = _context_value(text, "Temat")
    tone = _context_value(text, "Ton")
    return FilmFacts(text=text, ids=_fact_ids(text), topic=topic, tone=tone)


def _context_value(text: str, label: str) -> str | None:
    match = re.search(rf"(?im)^\s*[-*]\s*{re.escape(label)}\s*:\s*(.+?)\s*$", text)
    return match.group(1).strip() if match else None


def resolve_topic_tone(facts: FilmFacts, topic: str | None, tone: str | None) -> tuple[str, str]:
    resolved_topic = (topic or facts.topic or "").strip()
    resolved_tone = (tone or facts.tone or "").strip()
    if not resolved_topic:
        resolved_topic = "osobista opowieść z podróży"
    if not resolved_tone:
        resolved_tone = "naturalny, lekki i rzeczowy"
    if _contains_private_location_data(resolved_topic) or _contains_private_location_data(resolved_tone):
        raise AiError("Temat lub ton zawiera współrzędne GPS albo ścieżkę dyskową; usuń je, aby nie trafiły do Gemini API.")
    return resolved_topic, resolved_tone
