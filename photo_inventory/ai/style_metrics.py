"""Dependency-free, read-only heuristics for storyboard caption style.

These metrics describe patterns; they are not a quality score and never edit a
storyboard. They deliberately inspect normalized scene captions and use simple
Polish-aware Unicode tokenization.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Callable, Mapping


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
    "first_person_plural_opener_count",
    "first_person_plural_opener_ratio",
    "fragile_opener_count",
    "evaluative_adjective_prefix_count",
    "repeated_two_word_opener_excess",
    "catalog_phrase_count",
    "time_marker_opener_count",
    "photo_only_scene_count",
    "empty_photo_caption_count",
    "empty_photo_caption_ratio",
)

# Exported so prompt tests can assert that the literal phrases are not used as
# examples in the Step 2 instructions (which would invite Goodharting).
CATALOG_PHRASES = (
    "na tle",
    "w otoczeniu",
    "w scenerii",
    "w towarzystwie",
    "w ciepłym świetle",
    "w świetle zachodzącego",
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

# Anchored to the beginning of a caption and to Polish Unicode word boundaries.
# Phrases are kept explicit so the test set can distinguish genuine See-Say
# from words such as "Widok" and "Widzowie".
_SEE_SAY_OPENER_RE = re.compile(
    r"^(?:"
    r"spoglądamy|widzimy|obserwujemy|oglądamy"
    r"|zza\s+szyby(?:\s+(?:auta|samochodu))?\s+obserwujemy"
    r"|na\s+(?:tym\s+)?(?:zdjęciu|fotografii|kadrze)|w\s+kadrze"
    r"|widać|widzę|widoczny|widoczna|widoczne|widoczni"
    r"|można\s+(?:zobaczyć|dostrzec|zauważyć)"
    r"|da\s+się\s+(?:zobaczyć|dostrzec|zauważyć)"
    r"|słychać|słyszymy|słyszę|mówi|powiedział|powiedziała|opowiada"
    r")\b",
    re.IGNORECASE | re.UNICODE,
)
_SPATIAL_WIDAC_OPENER_RE = re.compile(
    r"^(?:(?:w\s+dole|pod\s+nami|przed\s+nami|w\s+oddali|w\s+tle|"
    r"na\s+horyzoncie|tu|tutaj)\s+){1,2}widać\b",
    re.IGNORECASE | re.UNICODE,
)
_FRAGILE_OPENER_RE = re.compile(
    r"^(?:"
    r"może|chyba|być\s+może|prawdopodobnie|zapewne|pewnie|najpewniej"
    r"|wydaje\s+się|zdaje\s+się|jakby|jak\s+gdyby|wygląda\s+na\s+to"
    r"|tutaj|tam|oto|to|ten|ta|te|jest|są"
    r")(?=$|[\s,;:—–.!?])",
    re.IGNORECASE | re.UNICODE,
)

_EVALUATIVE_ADJECTIVE_ROOTS = (
    "przepiękn", "piękn", "cudown", "wspaniał", "urocz", "malownicz",
    "zachwycając", "niesamowit", "wyjątkow", "fantastyczn", "bajeczn",
    "magiczn", "olśniewając", "idealn", "niezwykł", "monumentaln",
    "majestatyczn", "niezapomnian", "spektakularn", "wyśmienit",
)
_EVALUATIVE_ADJECTIVE_SUFFIXES = ("ego", "emu", "ymi", "ych", "ym", "ej", "ą", "i", "y", "a", "e")
_EVALUATIVE_ADJECTIVE_PREFIX_RE = re.compile(
    r"\b(?:" + "|".join(_EVALUATIVE_ADJECTIVE_ROOTS) + r")(?:"
    + "|".join(_EVALUATIVE_ADJECTIVE_SUFFIXES) + r")\b",
    re.IGNORECASE | re.UNICODE,
)
_CATALOG_PHRASE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase) for phrase in CATALOG_PHRASES) + r")\b",
    re.IGNORECASE | re.UNICODE,
)
# Approximate first-person plural opener heuristic; checked against a small
# working sample, not a full Polish grammar analysis. It can rarely flag a
# noun homonym such as "Damy w kapeluszach"; the explicit exceptions below
# cover common noun openers with these verb-like endings.
_FIRST_PERSON_PLURAL_OPENER_RE = re.compile(r"(?:amy|emy|imy|ymy|śmy)$", re.IGNORECASE | re.UNICODE)
_NON_VERB_FIRST_PERSON_PLURAL_OPENERS = frozenset({
    "bramy", "ramy", "plamy", "lamy", "gamy", "jamy", "tamy", "szramy",
    "programy", "panoramy", "reklamy", "kramy", "kremy", "systemy",
    "problemy", "zimy", "dymy", "rymy", "olbrzymy", "pielgrzymy",
})

_TIME_MARKER_OPENER_RE = re.compile(
    r"^(?:poran\w*|wieczor\w*|rano\b|z\s+rana\b|południow\w*|w\s+południe\b|"
    r"popołudni\w*|kolejn\w+\s+(?:ranka|dnia)\b|następn\w+\s+(?:ranka|dnia)\b|"
    r"(?:w|we)\s+(?:poniedziałek|wtorek|środę|czwartek|piątek|sobotę|niedzielę)\b|"
    r"(?:poniedziałkow|wtorkow|środow|czwartkow|piątkow|sobotni|niedzieln)\w*)",
    re.IGNORECASE | re.UNICODE,
)
_VIDEO_MARKER_KEYS = frozenset({"clip_start_s", "clip_end_s", "video_audio"})


def _scene_kind(scene: Any) -> str | None:
    """Return photo/video, excluding cards and malformed scene shapes.

    Older storyboards omit ``scene_type`` on still photos. Video clip bounds,
    ``video_audio``, or a video ``media_type`` still identify those scenes.
    """
    if not isinstance(scene, Mapping):
        return None
    scene_type = scene.get("scene_type")
    if scene_type == "title_card":
        return None
    if scene_type is not None and scene_type not in ("photo", "video"):
        return None
    media_type = scene.get("media_type")
    if media_type not in (None, "photo", "video"):
        return None
    has_video_shape = media_type == "video" or any(key in scene for key in _VIDEO_MARKER_KEYS)
    if scene_type == "video" or has_video_shape:
        return "video"
    if media_type not in (None, "photo"):
        return None
    return "photo"


def _is_media_scene(scene: Any) -> bool:
    return (
        _scene_kind(scene) in {"photo", "video"}
        and isinstance(scene.get("photo_id"), str)
        and bool(scene.get("photo_id", "").strip())
    )


def _is_photo_scene(scene: Any) -> bool:
    return (
        _scene_kind(scene) == "photo"
        and isinstance(scene.get("photo_id"), str)
        and bool(scene.get("photo_id", "").strip())
    )


def _caption(scene: Mapping[str, Any]) -> str:
    value = scene.get("caption", "")
    return value.strip() if isinstance(value, str) else ""


def _words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text)
    return _WORD_RE.findall(normalized)


def caption_stems(text: str) -> tuple[str, ...]:
    """Return distinct, first-seen lowercase five-character word stems.

    Only alphanumeric Unicode words of at least four characters participate.
    The stable tuple is shared by the local anti-paraphrase checks and the
    optional read-only overlap evaluation against ``vision_notes``.
    """
    if not isinstance(text, str):
        return ()
    return tuple(dict.fromkeys(
        word.lower()[:5]
        for word in _words(text)
        if len(word) >= 4 and word.isalnum()
    ))


def vision_notes_stem_overlap_average(
    storyboard: Mapping[str, Any],
    vision_notes_by_photo_id: Mapping[str, str],
    *,
    stemmer: Callable[[str], tuple[str, ...]] = caption_stems,
) -> float | None:
    """Average the share of caption stems found in the matching visual notes."""
    raw_scenes = storyboard.get("scenes", []) if isinstance(storyboard, Mapping) else []
    scenes = raw_scenes if isinstance(raw_scenes, list) else []
    overlaps: list[float] = []
    for scene in scenes:
        if not _is_media_scene(scene):
            continue
        caption = _caption(scene)
        photo_id = scene.get("photo_id")
        notes = vision_notes_by_photo_id.get(photo_id) if isinstance(photo_id, str) else None
        if not caption or not isinstance(notes, str):
            continue
        caption_tokens = stemmer(caption)
        note_tokens = set(stemmer(notes))
        if not caption_tokens:
            continue
        overlaps.append(len(set(caption_tokens) & note_tokens) / len(caption_tokens))
    return sum(overlaps) / len(overlaps) if overlaps else None


def _opener_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return normalized.lstrip(_OPENING_PUNCTUATION)


def _has_participle_tail(text: str) -> bool:
    words = _words(text)
    if not words:
        return False
    tail = words[-1].casefold()
    return any(tail.endswith(suffix) and len(tail) > len(suffix) for suffix in _PARTICIPLE_TAILS)


def _has_first_person_plural_opener(text: str) -> bool:
    """Approximate an opener from its first alphabetic token, not morphology."""
    first_word = next((word for word in _words(text) if word.isalpha()), "")
    normalized = first_word.casefold()
    return (
        bool(normalized)
        and normalized not in _NON_VERB_FIRST_PERSON_PLURAL_OPENERS
        and _FIRST_PERSON_PLURAL_OPENER_RE.search(normalized) is not None
    )


def compute_style_metrics(storyboard: Mapping[str, Any]) -> dict[str, int | float]:
    """Recompute numeric style metrics from storyboard ``scenes`` only.

    Media scenes must be photo/video scenes with a nonempty ``photo_id``;
    title cards and malformed/non-media entries are excluded. Photo-only
    silence metrics exclude videos even though videos have empty captions by
    contract. A title card or malformed entry resets an empty run.
    """
    raw_scenes = storyboard.get("scenes", []) if isinstance(storyboard, Mapping) else []
    scenes = raw_scenes if isinstance(raw_scenes, list) else []
    media_scenes = [scene for scene in scenes if _is_media_scene(scene)]
    photo_scenes = [scene for scene in scenes if _is_photo_scene(scene)]
    captions = [_caption(scene) for scene in media_scenes]
    photo_captions = [_caption(scene) for scene in photo_scenes]
    nonempty_photo_captions = [caption for caption in photo_captions if caption]
    first_person_plural_opener_count = sum(
        _has_first_person_plural_opener(caption) for caption in nonempty_photo_captions
    )
    empty_caption_count = sum(not caption for caption in captions)
    empty_photo_caption_count = sum(not _caption(scene) for scene in photo_scenes)
    nonempty_captions = [caption for caption in captions if caption]
    word_counts = [_words(caption) for caption in nonempty_captions]
    word_count_total = sum(len(words) for words in word_counts)

    empty_caption_run_count = 0
    in_empty_run = False
    for scene in scenes:
        if not _is_media_scene(scene):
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
    catalog_phrase_count = 0
    time_marker_opener_count = 0
    opener_counts: Counter[tuple[str, str]] = Counter()
    captions_over_14_words = 0
    for caption in nonempty_captions:
        normalized_opener = _opener_text(caption)
        if _SEE_SAY_OPENER_RE.match(normalized_opener) or _SPATIAL_WIDAC_OPENER_RE.match(normalized_opener):
            see_say_count += 1
        if _FRAGILE_OPENER_RE.match(normalized_opener):
            fragile_count += 1
        adjective_prefix_count += len(_EVALUATIVE_ADJECTIVE_PREFIX_RE.findall(normalized_opener))
        participle_tail_count += int(_has_participle_tail(caption))
        catalog_phrase_count += len(_CATALOG_PHRASE_RE.findall(normalized_opener))
        time_marker_opener_count += int(_TIME_MARKER_OPENER_RE.match(normalized_opener) is not None)
        words = _words(caption)
        if len(words) > 14:
            captions_over_14_words += 1
        if len(words) >= 2:
            opener = tuple(word.casefold() for word in words[:2])
            opener_counts[opener] += 1

    repeated_opener_excess = sum(count - 1 for count in opener_counts.values() if count > 1)
    media_count = len(media_scenes)
    photo_count = len(photo_scenes)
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
        "first_person_plural_opener_count": first_person_plural_opener_count,
        "first_person_plural_opener_ratio": (
            first_person_plural_opener_count / len(nonempty_photo_captions)
            if nonempty_photo_captions else 0.0
        ),
        "fragile_opener_count": fragile_count,
        "evaluative_adjective_prefix_count": adjective_prefix_count,
        "repeated_two_word_opener_excess": repeated_opener_excess,
        "catalog_phrase_count": catalog_phrase_count,
        "time_marker_opener_count": time_marker_opener_count,
        "photo_only_scene_count": photo_count,
        "empty_photo_caption_count": empty_photo_caption_count,
        "empty_photo_caption_ratio": empty_photo_caption_count / photo_count if photo_count else 0.0,
    }


# Short alias for callers that use the module as a general evaluator.
evaluate_style = compute_style_metrics
