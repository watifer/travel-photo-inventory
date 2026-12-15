"""Dependency-free, read-only heuristics for storyboard caption style.

These metrics describe patterns; they are not a quality score and never edit a
storyboard.  They deliberately inspect only normalized scene captions and use
simple Polish-aware Unicode tokenization.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Mapping


METRIC_NAMES = (
    "media_scene_count",
    "empty_caption_count",
    "empty_caption_ratio",
    "caption_word_count_total",
    "caption_word_count_average",
    "captions_over_14_words",
    "empty_caption_run_count",
    "participle_tail_count",
    "see_say_opener_count",
    "fragile_opener_count",
    "evaluative_adjective_prefix_count",
    "repeated_two_word_opener_excess",
)

# Unicode letters/digits (including Polish diacritics) form words; underscore
# does not. NFC makes decomposed Polish accents count as one character/letter.
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_OPENING_PUNCTUATION = " \t\r\n\"'„“”«»()[]{}<>—–-.,;:!?…"

# High-confidence endings used only as a tail heuristic, not as a full Polish
# morphological parser. It covers adverbial participles and common inflected
# active/passive adjectival participles.
_PARTICIPLE_TAILS = (
    "ącego", "ącej", "ącym", "ących", "ący", "ąca", "ące", "ąc",
    "anego", "anej", "anym", "anych", "any", "ana", "ane",
    "onego", "onej", "onym", "onych", "ony", "ona", "one",
    "ętego", "ętej", "ętym", "ętych", "ęty", "ęta", "ęte",
    "wszy", "łszy",
)

# Anchored deliberately: occurrences later in a sentence do not count.
_SEE_SAY_OPENER_RE = re.compile(
    r"^(?:"
    r"na\s+(?:tym\s+)?(?:zdjęciu|fotografii|kadrze)"
    r"|widać|widzimy|widzę|widoczny|widoczna|widoczne|widoczni"
    r"|można\s+(?:zobaczyć|dostrzec|zauważyć)"
    r"|da\s+się\s+(?:zobaczyć|dostrzec|zauważyć)"
    r"|słychać|słyszymy|słyszę"
    r"|mówi|powiedział|powiedziała|opowiada"
    r")(?=$|[\s,;:—–.!?])",
    re.IGNORECASE,
)
_FRAGILE_OPENER_RE = re.compile(
    r"^(?:"
    r"może|chyba|być\s+może|prawdopodobnie|zapewne|pewnie|najpewniej"
    r"|wydaje\s+się|zdaje\s+się|jakby|jak\s+gdyby|wygląda\s+na\s+to"
    r"|tutaj|tam|oto|to|ten|ta|te|jest|są"
    r")(?=$|[\s,;:—–.!?])",
    re.IGNORECASE,
)
_EVALUATIVE_ADJECTIVE_PREFIX_RE = re.compile(
    r"^(?:"
    r"przepiękn|piękn|cudown|wspaniał|urocz|malownicz|zachwycając|"
    r"niesamowit|wyjątkow|fantastyczn|bajeczn|magiczn|olśniewając"
    r")(?:y|a|e|ego|ej|emu|ym|ymi|ych|ą|i)(?=$|[\s,;:—–.!?])",
    re.IGNORECASE,
)


def _is_media_scene(scene: Any) -> bool:
    if not isinstance(scene, Mapping):
        return False
    scene_type = scene.get("scene_type", "photo")
    photo_id = scene.get("photo_id")
    return scene_type in {"photo", "video"} and isinstance(photo_id, str) and bool(photo_id.strip())


def _caption(scene: Mapping[str, Any]) -> str:
    value = scene.get("caption", "")
    return value.strip() if isinstance(value, str) else ""


def _words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text)
    return _WORD_RE.findall(normalized)


def _opener_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return normalized.lstrip(_OPENING_PUNCTUATION)


def _has_participle_tail(text: str) -> bool:
    words = _words(text)
    if not words:
        return False
    tail = words[-1].casefold()
    return any(tail.endswith(suffix) and len(tail) > len(suffix) for suffix in _PARTICIPLE_TAILS)


def compute_style_metrics(storyboard: Mapping[str, Any]) -> dict[str, int | float]:
    """Recompute numeric style metrics from storyboard ``scenes`` only.

    Media scenes must be photo/video scenes with a nonempty ``photo_id``;
    title cards and malformed/non-media entries are excluded. The word average
    uses nonempty media captions. Empty runs are contiguous empty media scenes;
    a title card or any other non-media entry resets the run.
    """
    raw_scenes = storyboard.get("scenes", []) if isinstance(storyboard, Mapping) else []
    scenes = raw_scenes if isinstance(raw_scenes, list) else []
    media_scenes = [scene for scene in scenes if _is_media_scene(scene)]
    captions = [_caption(scene) for scene in media_scenes]
    empty_caption_count = sum(not caption for caption in captions)
    nonempty_captions = [caption for caption in captions if caption]
    word_counts = [_words(caption) for caption in nonempty_captions]
    word_count_total = sum(len(words) for words in word_counts)

    empty_caption_run_count = 0
    in_empty_run = False
    for scene in scenes:
        if not isinstance(scene, Mapping) or scene.get("scene_type", "photo") not in {"photo", "video"} or not isinstance(scene.get("photo_id"), str) or not scene.get("photo_id", "").strip():
            in_empty_run = False
            continue
        if not _caption(scene):
            if not in_empty_run:
                empty_caption_run_count += 1
            in_empty_run = True
        else:
            in_empty_run = False

    see_say_count = 0
    fragile_count = 0
    adjective_prefix_count = 0
    participle_tail_count = 0
    opener_counts: Counter[tuple[str, str]] = Counter()
    captions_over_14_words = 0
    for caption in nonempty_captions:
        normalized_opener = _opener_text(caption)
        if _SEE_SAY_OPENER_RE.match(normalized_opener):
            see_say_count += 1
        if _FRAGILE_OPENER_RE.match(normalized_opener):
            fragile_count += 1
        if _EVALUATIVE_ADJECTIVE_PREFIX_RE.match(normalized_opener):
            adjective_prefix_count += 1
        if _has_participle_tail(caption):
            participle_tail_count += 1
        words = _words(caption)
        if len(words) > 14:
            captions_over_14_words += 1
        if len(words) >= 2:
            opener = tuple(word.casefold() for word in words[:2])
            opener_counts[opener] += 1

    repeated_opener_excess = sum(count - 1 for count in opener_counts.values() if count > 1)
    media_count = len(media_scenes)
    return {
        "media_scene_count": media_count,
        "empty_caption_count": empty_caption_count,
        "empty_caption_ratio": empty_caption_count / media_count if media_count else 0.0,
        "caption_word_count_total": word_count_total,
        "caption_word_count_average": word_count_total / len(nonempty_captions) if nonempty_captions else 0.0,
        "captions_over_14_words": captions_over_14_words,
        "empty_caption_run_count": empty_caption_run_count,
        "participle_tail_count": participle_tail_count,
        "see_say_opener_count": see_say_count,
        "fragile_opener_count": fragile_count,
        "evaluative_adjective_prefix_count": adjective_prefix_count,
        "repeated_two_word_opener_excess": repeated_opener_excess,
    }


# Short alias for callers that use the module as a general evaluator.
evaluate_style = compute_style_metrics
