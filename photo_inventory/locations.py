"""GPS-based location detection for creator projects: stops, places and `locations.json`.

Part 1 of the GPS location feature: backend only. Nothing here runs during a normal scan, and
no network call happens unless a caller explicitly asks for a live resolver.

Data flow:
  1. read GPS (and optional altitude) from photo EXIF and video containers (ffprobe, ISO 6709);
  2. give videos without GPS a position from geotagged neighbours, or mark them as in transit;
  3. group chronologically into stops (30 min gap or 150 m jump starts a new stop);
  4. resolve each stop to a place: Google Places (New) when GOOGLE_MAPS_API_KEY is set, with
     OpenStreetMap Nominatim as the default and as the fallback for the region;
  5. keep manual edits (custom_label, disabled) from the previous locations.json and save it.

Naming rules are global, not tied to one country: decorative emoji are stripped, travel-irrelevant
business types and technical building codes never become the main label, and when two sensible
candidates tie, a Latin-script name wins. Non-Latin names are kept when they are the only good option.

Secrets: the Google key is sent only in the X-Goog-Api-Key header. It never goes into URLs,
logs, warnings or exception messages.
"""

from __future__ import annotations

import bisect
import copy
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .core import IFD_GPS, _enable_heif, _rational_to_float, parse_gps

SCHEMA_VERSION = 1
CACHE_VERSION = 3  # bump when the shape of geocode entries changes; stale entries are refreshed when live
# v3: Google entries carry place_id, rating, user_rating_count and primary_type (older entries are refreshed).
LOCATIONS_FILENAME = "locations.json"
CACHE_FILENAME = "geocode_cache.json"
GOOGLE_API_KEY_ENV = "GOOGLE_MAPS_API_KEY"

NULL_ISLAND_RADIUS_DEG = 0.001
ALTITUDE_RANGE_M = (-500.0, 9000.0)
PHOTO_MAX_GAP_S = 300.0  # a video inherits GPS only from a photo this close in time
TRANSIT_WINDOW_S = 900.0  # photos on both sides within this window define a transit check
TRANSIT_MAX_DISTANCE_M = 500.0  # if the two sides are farther apart, the video is in transit
STOP_MAX_GAP_S = 1800.0
STOP_MAX_DISTANCE_M = 150.0
GOOGLE_RADIUS_M = 200.0
GOOGLE_MAX_RESULTS = 10
GOOGLE_LANGUAGE = "en"  # one language for all countries: consistent romanisation, local diacritics kept
GOOGLE_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
GOOGLE_FIELD_MASK = (
    "places.id,places.displayName,places.primaryType,places.primaryTypeDisplayName,places.types,"
    "places.rating,places.userRatingCount,"
    "places.formattedAddress,places.addressComponents,places.location"
)
# Soft ranking of the main place and candidates within GOOGLE_RADIUS_M (see _candidate_score).
POPULARITY_LOG_CAP = 6.0  # log1p(user_rating_count) is capped here (about 400 reviews)
POPULARITY_WEIGHT = 1.0  # v4: a well-reviewed place 200 m away beats a nearer one with few reviews
LOW_RATING_THRESHOLD = 3.8
LOW_RATING_PENALTY = 1.5
PLACE_META_KEYS = ("place_id", "rating", "user_rating_count", "primary_type")
MAX_CANDIDATES = 5
NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_USER_AGENT = "travel-photo-inventory/1.0 (local-desktop-app)"
NOMINATIM_MIN_INTERVAL_S = 1.1
NOMINATIM_MAX_LIVE_REQUESTS = 40
HTTP_TIMEOUT_S = 15
CACHE_DECIMALS = 4
EARTH_RADIUS_M = 6_371_008.8

Coordinate = tuple[float, float]


class LocationError(Exception):
    """A message that is safe to show: it never contains an API key."""


class LocationBudgetExceeded(LocationError):
    """The live Nominatim request budget for this run is used up."""


# ---------------------------------------------------------------- coordinates and time


def valid_coordinate(lat: Any, lon: Any) -> Coordinate | None:
    """Return (lat, lon) as floats, or None for NaN/inf, out-of-range, bool or Null Island values."""
    if isinstance(lat, bool) or isinstance(lon, bool):
        return None
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None
    if math.hypot(lat_f, lon_f) <= NULL_ISLAND_RADIUS_DEG:
        return None  # (0, 0) is a default value written by devices, not a place
    return (lat_f, lon_f)


def haversine_m(a: Coordinate, b: Coordinate) -> float:
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    d_lat = lat2 - lat1
    d_lon = lon2 - lon1
    h = math.sin(d_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(h)))


def timestamp_of(value: Any) -> float | None:
    """Epoch seconds for an ISO string. Naive values are read as local time (as project_scan does)."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.timestamp()


# ---------------------------------------------------------------- GPS readers


def photo_gps_from_exif_ifd(gps_ifd: Mapping[Any, Any] | None) -> Coordinate | None:
    """Decimal coordinates from an EXIF GPS IFD (N/S/E/W handled by core.parse_gps)."""
    parsed = parse_gps(dict(gps_ifd) if gps_ifd else None)
    lat = parsed.get("latitude_decimal_degrees")
    lon = parsed.get("longitude_decimal_degrees")
    if lat is None or lon is None:
        return None
    return valid_coordinate(lat, lon)


def photo_altitude_from_exif_ifd(gps_ifd: Mapping[Any, Any] | None) -> float | None:
    """Metres above sea level from GPSAltitude (tag 6) and GPSAltitudeRef (tag 5; 1 = below sea level)."""
    if not gps_ifd:
        return None
    magnitude = _rational_to_float(gps_ifd.get(6))
    if magnitude is None or not math.isfinite(magnitude):
        return None
    ref = gps_ifd.get(5, 0)
    below = ref == 1 or ref == b"\x01" or (isinstance(ref, str) and ref.strip() == "1")
    altitude = -magnitude if below else magnitude
    low, high = ALTITUDE_RANGE_M
    if not low <= altitude <= high:
        return None
    return altitude


def read_photo_location(path: Path) -> tuple[Coordinate | None, float | None]:
    """(coordinate, altitude) from a photo's EXIF. Broken or GPS-less files give (None, None)."""
    _enable_heif()  # no-op when pillow-heif is not installed
    try:
        from PIL import Image

        with Image.open(path) as image:
            exif = image.getexif()
            gps_ifd = exif.get_ifd(IFD_GPS) if exif else {}
    except Exception:  # noqa: BLE001 - any decoding problem means "no GPS for this file"
        return None, None
    return photo_gps_from_exif_ifd(gps_ifd), photo_altitude_from_exif_ifd(gps_ifd)


def read_photo_gps(path: Path) -> Coordinate | None:
    return read_photo_location(path)[0]


_ISO6709_RE = re.compile(r"^\s*([+-]\d{1,2}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)(?:[+-]\d+(?:\.\d+)?)?/?\s*$")
_VIDEO_LOCATION_KEYS = ("com.apple.quicktime.location.iso6709", "location")


def parse_iso6709(text: Any) -> Coordinate | None:
    """Parse '+17.0956+054.4421+012.3/' or '-33.8688+151.2093/' into (lat, lon)."""
    if not isinstance(text, str):
        return None
    match = _ISO6709_RE.match(text)
    if not match:
        return None
    return valid_coordinate(match.group(1), match.group(2))


def _tag_maps(metadata: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Lower-cased tag dictionaries from the container and from every stream."""
    maps: list[dict[str, Any]] = []
    fmt = metadata.get("format")
    if isinstance(fmt, dict) and isinstance(fmt.get("tags"), dict):
        maps.append({str(k).casefold(): v for k, v in fmt["tags"].items()})
    streams = metadata.get("streams")
    if isinstance(streams, list):
        for stream in streams:
            if isinstance(stream, dict) and isinstance(stream.get("tags"), dict):
                maps.append({str(k).casefold(): v for k, v in stream["tags"].items()})
    return maps


def video_gps_from_metadata(metadata: Mapping[str, Any]) -> Coordinate | None:
    """GPS from ffprobe JSON tags (QuickTime ISO 6709 first, then the generic `location` tag)."""
    for tags in _tag_maps(metadata):
        for key in _VIDEO_LOCATION_KEYS:
            coordinate = parse_iso6709(tags.get(key))
            if coordinate is not None:
                return coordinate
    return None


def video_taken_at_from_metadata(metadata: Mapping[str, Any]) -> str | None:
    """Creation time tag from ffprobe JSON, used only for the CLI when a manifest is missing."""
    for tags in _tag_maps(metadata):
        for key in ("com.apple.quicktime.creationdate", "creation_time"):
            value = tags.get(key)
            if isinstance(value, str) and timestamp_of(value) is not None:
                return value.strip()
    return None


def probe_metadata(path: Path, ffprobe: str | None = None) -> dict[str, Any]:
    """Run ffprobe and return its JSON. Raises LocationError with a safe Polish message."""
    binary = ffprobe or shutil.which("ffprobe")
    if not binary:
        raise LocationError("Nie znaleziono ffprobe w PATH — nie można odczytać GPS z wideo.")
    command = [binary, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LocationError(f"Nie udało się uruchomić ffprobe dla pliku {path.name}.") from exc
    if completed.returncode != 0:
        raise LocationError(f"ffprobe nie może odczytać pliku {path.name}.")
    try:
        data = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise LocationError(f"ffprobe zwrócił nieczytelne dane dla pliku {path.name}.") from exc
    return data if isinstance(data, dict) else {}


def read_video_gps(path: Path, ffprobe: str | None = None) -> Coordinate | None:
    return video_gps_from_metadata(probe_metadata(path, ffprobe))


# ---------------------------------------------------------------- media items


class MediaItem:
    """One photo or video. `name` is the stable file identifier shown in locations.json."""

    __slots__ = ("name", "media_type", "taken_at", "coordinate", "gps_source", "altitude_m", "timestamp")

    def __init__(
        self,
        name: str,
        media_type: str,
        taken_at: str | None,
        coordinate: Coordinate | None = None,
        gps_source: str | None = None,
        altitude_m: float | None = None,
    ) -> None:
        if media_type not in ("photo", "video"):
            raise ValueError(f"Nieznany typ elementu: {media_type!r}")
        self.name = name
        self.media_type = media_type
        self.taken_at = taken_at if isinstance(taken_at, str) and taken_at.strip() else None
        self.coordinate = valid_coordinate(*coordinate) if coordinate else None
        self.gps_source = gps_source if self.coordinate else None
        self.altitude_m = altitude_m if media_type == "photo" and self.coordinate and _finite(altitude_m) else None
        self.timestamp = timestamp_of(self.taken_at)

    def copy(self) -> "MediaItem":
        return MediaItem(self.name, self.media_type, self.taken_at, self.coordinate, self.gps_source, self.altitude_m)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"MediaItem({self.name!r}, {self.media_type}, {self.taken_at!r}, {self.coordinate!r})"


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def resolve_video_locations(items: Sequence[MediaItem]) -> list[tuple[MediaItem, Coordinate | None]]:
    """Give videos without own GPS a position from neighbouring geotagged photos.

    Returns the videos that are in transit as (item, point) pairs. A video inherits the nearest
    photo's coordinates only if that photo is within PHOTO_MAX_GAP_S, and only when photos on both
    sides (within TRANSIT_WINDOW_S) are no farther apart than TRANSIT_MAX_DISTANCE_M. Otherwise it
    is in transit and gets no POI. Mutates `item.coordinate` and `item.gps_source` for inherited ones.
    """
    anchors = sorted(
        (item for item in items if item.media_type == "photo" and item.coordinate and item.timestamp is not None),
        key=lambda item: (item.timestamp, item.name),
    )
    anchor_times = [item.timestamp for item in anchors]
    transit: list[tuple[MediaItem, Coordinate | None]] = []
    for video in items:
        if video.media_type != "video" or video.coordinate or video.timestamp is None or not anchors:
            continue
        index = bisect.bisect_left(anchor_times, video.timestamp)
        prev = anchors[index - 1] if index > 0 else None  # photo at or before the video
        nxt = anchors[index] if index < len(anchors) else None  # photo at or after the video
        gap_prev = video.timestamp - prev.timestamp if prev else None
        gap_next = nxt.timestamp - video.timestamp if nxt else None
        both_near = (
            gap_prev is not None and gap_next is not None
            and gap_prev <= TRANSIT_WINDOW_S and gap_next <= TRANSIT_WINDOW_S
        )
        if both_near and haversine_m(prev.coordinate, nxt.coordinate) > TRANSIT_MAX_DISTANCE_M:
            transit.append((video, _midpoint(prev.coordinate, nxt.coordinate)))
            continue
        near = [(gap, anchor) for gap, anchor in ((gap_prev, prev), (gap_next, nxt)) if gap is not None]
        close = [(gap, anchor) for gap, anchor in near if gap <= PHOTO_MAX_GAP_S]
        if close:
            _gap, anchor = min(close, key=lambda pair: pair[0])
            video.coordinate = anchor.coordinate
            video.gps_source = "inherited"
        elif near:
            _gap, anchor = min(near, key=lambda pair: pair[0])
            transit.append((video, anchor.coordinate))
    return transit


def _midpoint(a: Coordinate, b: Coordinate) -> Coordinate:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


# ---------------------------------------------------------------- stops


def group_stops(items: Iterable[MediaItem]) -> list[dict[str, Any]]:
    """Chronological stops. A new stop starts after a 30 min gap or 150 m from the current centroid.

    The photo count does not split a stop: 25 photos at one viewpoint in 15 minutes stay one stop.
    """
    timed = sorted(
        (item for item in items if item.coordinate and item.timestamp is not None),
        key=lambda item: (item.timestamp, item.name),
    )
    groups: list[dict[str, Any]] = []
    for item in timed:
        current = groups[-1] if groups else None
        if (
            current is None
            or item.timestamp - current["last_ts"] > STOP_MAX_GAP_S
            or haversine_m(item.coordinate, current["centroid"]) > STOP_MAX_DISTANCE_M
        ):
            current = {"members": [], "last_ts": item.timestamp, "centroid": item.coordinate}
            groups.append(current)
        current["members"].append(item)
        current["last_ts"] = item.timestamp
        lat = sum(member.coordinate[0] for member in current["members"]) / len(current["members"])
        lon = sum(member.coordinate[1] for member in current["members"]) / len(current["members"])
        current["centroid"] = (lat, lon)
    return [_stop_record(index, group["members"], group["centroid"]) for index, group in enumerate(groups, start=1)]


def _stop_record(index: int, members: list[MediaItem], centroid: Coordinate) -> dict[str, Any]:
    first = min(members, key=lambda item: (item.timestamp, item.name))
    last = max(members, key=lambda item: (item.timestamp, item.name))
    altitudes = [item.altitude_m for item in members if item.media_type == "photo" and item.altitude_m is not None]
    return {
        "stop_id": f"stop_{index:03d}",
        "lat": round(centroid[0], 6),
        "lon": round(centroid[1], 6),
        "start_time": first.taken_at,
        "end_time": last.taken_at,
        "photo_count": sum(1 for item in members if item.media_type == "photo"),
        "video_count": sum(1 for item in members if item.media_type == "video"),
        "items": [item.name for item in members],
        "altitude_m": round(statistics.median(altitudes)) if altitudes else None,
        "place_label": "",
        "category": "",
        "region": "",
        "country": "",
        "source": "",
        **place_metadata({}),
        "candidates": [],
        "custom_label": "",
        "disabled": False,
    }


# ---------------------------------------------------------------- names, categories and ranking

_EMOJI_JOINERS = {"\ufe0f", "\u200d", "\u200b"}
_EDGE_SEPARATORS = " -–—|•·:;,.~*#/\\"
_PLUS_CODE = r"[23456789CFGHJMPQRVWX]{4,8}\+[23456789CFGHJMPQRVWX]{2,3}"
_PLUS_CODE_RE = re.compile(rf"(?<![A-Za-z0-9]){_PLUS_CODE}(?![A-Za-z0-9])")
_PLUS_CODE_TOKEN_RE = re.compile(rf"^{_PLUS_CODE}$")
_ADDRESS_SPLIT_RE = re.compile(r"[,،、，]")  # Latin, Arabic, CJK commas
_POSTAL_LIKE_RE = re.compile(r"^[\d][\d \-]*$")

# Business and service types that must never become the main label of a stop.
JUNK_PLACE_TYPES = frozenset({
    "travel_agency", "tour_agency", "local_government_office", "government_office", "real_estate_agency",
    "insurance_agency", "accounting", "lawyer", "atm", "bank", "car_dealer", "car_repair",
    "auto_parts_store", "moving_company", "storage", "corporate_office", "apartment_building",
    "condominium_complex", "manufacturer", "wholesaler", "warehouse", "parking_lot", "parking_garage",
    "electrical_substation",
})

# Commercial and service types: never a photo's place fact and never gets a popularity bonus.
COMMERCIAL_PRIMARY_TYPES = frozenset({
    "lodging", "hotel", "resort_hotel", "motel", "bed_and_breakfast", "restaurant", "cafe", "bar", "bakery",
    "fast_food_restaurant", "store", "shopping_mall", "supermarket", "convenience_store", "gas_station",
    "parking", "bank", "atm", "pharmacy", "car_rental", "real_estate_agency", "gym", "spa", "night_club",
    "fishing_charter", "coffee_shop", "parking_lot", "parking_garage", "manufacturer", "wholesaler", "warehouse",
})

# Main-label priority: travel-relevant places first, unknown types in the middle, shops and bars last.
_PRIORITY_HIGH = frozenset({
    "tourist_attraction", "historical_landmark", "cultural_landmark", "monument", "castle", "beach",
    "natural_feature", "national_park", "park", "garden", "scenic_spot", "observation_deck", "hiking_area",
    "museum", "art_gallery", "resort_hotel", "hotel", "place_of_worship", "mosque", "church",
    "buddhist_temple", "shrine", "hindu_temple", "synagogue", "zoo", "aquarium", "amusement_park",
    "historical_place", "waterfall", "lake", "cave",
})
_PRIORITY_LOW = frozenset({
    "bar", "night_club", "convenience_store", "store", "supermarket", "clothing_store", "gas_station",
    "pharmacy", "grocery_store", "liquor_store", "shoe_store", "electronics_store", "hardware_store",
})
PRIORITY_HIGH, PRIORITY_NORMAL, PRIORITY_LOW_RANK = 3, 2, 1

# Attractions, nature, culture and heritage: the types that may carry a fact (place_facts re-exports it).
NATURE_CULTURE_TYPES = frozenset({
    "tourist_attraction", "natural_feature", "park", "national_park", "museum", "mosque", "church",
    "synagogue", "hindu_temple", "buddhist_temple", "shrine", "place_of_worship", "historical_landmark",
    "historical_place", "cultural_landmark", "monument", "castle", "beach", "mountain_peak", "hiking_area",
    "scenic_spot", "garden", "botanical_garden", "observation_deck", "waterfall", "canyon", "ruins", "cave", "lake",
})
# Never commercial: nature and culture, plus every high-priority type except lodging (hotels stay commercial).
_LODGING_TYPES = frozenset({"hotel", "resort_hotel", "lodging"})
_NON_COMMERCIAL_TYPES = NATURE_CULTURE_TYPES | (_PRIORITY_HIGH - _LODGING_TYPES) | {"art_gallery"}
# Narrow suffixes only: _office, _agency, _market, _repair and a bare 'service' also name travel-relevant places.
_COMMERCIAL_SUFFIXES = ("_restaurant", "_shop", "_store", "_cafe", "_bar", "_charter")


def is_commercial_primary_type(primary_type: Any) -> bool:
    """One source of truth for 'commercial' by Google primary type (lodging counts as commercial too).

    Exclusions come first: nature and culture types are never commercial, whatever their name says.
    """
    value = str(primary_type or "").strip().casefold()
    if not value or value in _NON_COMMERCIAL_TYPES:
        return False
    if value in COMMERCIAL_PRIMARY_TYPES:
        return True
    return value.endswith(_COMMERCIAL_SUFFIXES)

# Short Polish labels for the most common Google primaryType values.
CATEGORY_PL = {
    "tourist_attraction": "Atrakcja turystyczna",
    "beach": "Plaża",
    "natural_feature": "Miejsce przyrodnicze",
    "national_park": "Park",
    "park": "Park",
    "garden": "Ogród",
    "hiking_area": "Szlak / teren spacerowy",
    "scenic_spot": "Punkt widokowy",
    "observation_deck": "Punkt widokowy",
    "historical_landmark": "Zabytek",
    "cultural_landmark": "Zabytek",
    "monument": "Zabytek",
    "castle": "Zabytek",
    "museum": "Muzeum",
    "resort_hotel": "Hotel / resort",
    "hotel": "Hotel / resort",
    "lodging": "Hotel / resort",
    "restaurant": "Restauracja",
    "cafe": "Kawiarnia",
    "bar": "Bar",
    "mosque": "Świątynia",
    "church": "Świątynia",
    "buddhist_temple": "Świątynia",
    "shrine": "Świątynia",
    "hindu_temple": "Świątynia",
    "synagogue": "Świątynia",
    "place_of_worship": "Świątynia",
    "marina": "Marina / port",
    "harbor": "Marina / port",
    "waterfall": "Wodospad",
    "lake": "Jezioro",
    "cave": "Jaskinia",
    "zoo": "Zoo",
    "aquarium": "Akwarium",
}

# Nominatim classes that describe an area or a road, not a place worth naming as a stop.
_OSM_NON_PLACE_CLASSES = frozenset({"boundary", "highway"})


def clean_place_name(name: Any) -> str:
    """Strip emoji and decorative symbols, collapse spaces, trim edge separators."""
    if not isinstance(name, str):
        return ""
    kept: list[str] = []
    for char in name:
        if char in _EMOJI_JOINERS:
            continue
        if unicodedata.category(char) in ("So", "Sk", "Cs", "Co"):
            kept.append(" ")
            continue
        kept.append(char)
    text = re.sub(r"\s+", " ", "".join(kept)).strip()
    return text.strip(_EDGE_SEPARATORS).strip()


def is_technical_code(name: str) -> bool:
    """True for building or unit codes such as 'TU-V01' or 'B12-4' (digits, no real word of 3+ letters)."""
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/_.]{1,14}", name):
        return False
    return any(char.isdigit() for char in name) and not re.search(r"[A-Za-z]{3,}", name)


def is_latin_name(name: str) -> bool:
    """True when most letters are Latin, including every diacritic (Ä, Å, Ł, Ś, Ệ, ...)."""
    letters = [char for char in name if char.isalpha()]
    if not letters:
        return False
    latin = sum(1 for char in letters if unicodedata.name(char, "").startswith("LATIN"))
    return latin / len(letters) >= 0.5


def strip_plus_codes(text: str) -> str:
    return re.sub(r"\s+", " ", _PLUS_CODE_RE.sub(" ", text)).strip(" ,،、，")


def polish_category(primary_type: str, display_name: str) -> str:
    if primary_type in CATEGORY_PL:
        return CATEGORY_PL[primary_type]
    if display_name:
        return display_name
    return primary_type.replace("_", " ").strip().capitalize() if primary_type else ""


def place_priority(types: Iterable[str], primary_type: str = "") -> int:
    values = set(types)
    primary = str(primary_type or "").strip()
    if primary and is_commercial_primary_type(primary) and primary not in _LODGING_TYPES:
        # A shop, charter or restaurant keeps its own rank: a secondary 'tourist_attraction' does not lift it.
        values = {primary}
    if values & _PRIORITY_HIGH:
        return PRIORITY_HIGH
    if values & _PRIORITY_LOW and not values & (_PRIORITY_HIGH | {"restaurant", "cafe"}):
        return PRIORITY_LOW_RANK
    return PRIORITY_NORMAL


def _address_component(components: Sequence[Any], *types: str) -> str:
    for wanted in types:
        for component in components:
            if not isinstance(component, dict) or wanted not in (component.get("types") or []):
                continue
            text = component.get("longText") or component.get("text") or ""
            if isinstance(text, str) and text.strip() and not _PLUS_CODE_TOKEN_RE.match(text.strip()):
                return text.strip()
    return ""


def region_country_from_components(components: Sequence[Any]) -> tuple[str, str]:
    """Region and country from Google addressComponents (locality, admin1/admin2, country)."""
    country = _address_component(components, "country")
    first = _address_component(components, "locality", "postal_town") or _address_component(
        components, "administrative_area_level_2")
    second = _address_component(components, "administrative_area_level_1")
    parts = _unique_nonempty([first, second, country])
    return ", ".join(parts), country


def region_country_from_formatted(formatted: str) -> tuple[str, str]:
    """Fallback when addressComponents are missing: split on any comma, drop Plus Codes."""
    text = strip_plus_codes(formatted or "")
    parts = [part.strip() for part in _ADDRESS_SPLIT_RE.split(text) if part.strip()]
    if not parts:
        return "", ""
    country = parts[-1]
    if _POSTAL_LIKE_RE.match(country) and len(parts) >= 2:
        country = parts[-2]
        parts = parts[:-1]
    if len(parts) >= 4:
        local = parts[-3:-1]  # street or district, city
    elif len(parts) == 3:
        local = parts[1:2]  # parts[0] is the place itself, not a region
    else:
        local = parts[:-1]
    region = ", ".join(_unique_nonempty(local + [country]))
    return region, country


def _unique_nonempty(values: Iterable[str]) -> list[str]:
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def _google_candidate(place: Mapping[str, Any], lat: float, lon: float) -> dict[str, Any] | None:
    location = place.get("location") if isinstance(place.get("location"), dict) else {}
    coordinate = valid_coordinate(location.get("latitude"), location.get("longitude"))
    if coordinate is None:
        return None
    display = place.get("displayName") if isinstance(place.get("displayName"), dict) else {}
    kind = place.get("primaryTypeDisplayName") if isinstance(place.get("primaryTypeDisplayName"), dict) else {}
    primary = str(place.get("primaryType") or "")
    types = {str(value) for value in (place.get("types") or []) if isinstance(value, str)} | ({primary} if primary else set())
    raw_name = clean_place_name(display.get("text"))
    name = normalize_bilingual_place_label(raw_name)
    components = place.get("addressComponents") if isinstance(place.get("addressComponents"), list) else []
    region, country = region_country_from_components(components) if components else region_country_from_formatted(
        str(place.get("formattedAddress") or ""))
    return {
        "label": name,
        "category": polish_category(primary, str(kind.get("text") or "").strip()),
        "distance_m": round(haversine_m((lat, lon), coordinate)),
        "priority": place_priority(types, primary),
        "latin": is_latin_name(name),
        "junk": bool(not name or is_technical_code(name) or _is_junk_place(types) or _INFRA_NOISE_RE.search(raw_name)),
        "region": region,
        "country": country,
        **place_metadata({
            "place_id": place.get("id"),
            "rating": place.get("rating"),
            "user_rating_count": place.get("userRatingCount"),
            "primary_type": primary,
        }),
    }


def _is_junk_place(types: set[str]) -> bool:
    """Office, agency or bank type with no travel-relevant type next to it."""
    return bool(types & JUNK_PLACE_TYPES) and not types & _PRIORITY_HIGH


def _candidate_score(candidate: Mapping[str, Any]) -> float:
    """Soft ranking: distance and category decide first; popularity is a bonus, a low rating a small penalty.

    Each 50 m costs one point. A tourist attraction gets +4 (a shop -4). Popularity adds
    POPULARITY_WEIGHT * log1p(reviews) for non-commercial places only, so a well-known attraction beats a
    stray point with a few reviews next to it, but a lone point 200 m away is still chosen.
    """
    score = -candidate["distance_m"] / 50.0
    score += {PRIORITY_HIGH: 4.0, PRIORITY_LOW_RANK: -4.0}.get(candidate.get("priority", PRIORITY_NORMAL), 0.0)
    # A non-Latin name is never penalised for its alphabet: it is translated (or hidden) later.
    commercial = candidate["priority"] == PRIORITY_LOW_RANK or is_commercial_primary_type(candidate.get("primary_type") or "")
    count = candidate.get("user_rating_count")
    if count and not commercial:
        score += min(math.log1p(count), POPULARITY_LOG_CAP) * POPULARITY_WEIGHT
    rating = candidate.get("rating")
    if rating is not None and rating < LOW_RATING_THRESHOLD:
        score -= LOW_RATING_PENALTY
    return score


def _candidate_sort_key(candidate: Mapping[str, Any]) -> tuple[float, int]:
    return (-_candidate_score(candidate), candidate["distance_m"])


def _coerce_rating(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return round(float(value), 2) if 0 <= float(value) <= 5 else None


def _coerce_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    return int(value) if value >= 0 else None


def place_metadata(source: Mapping[str, Any]) -> dict[str, Any]:
    """Google place id, rating, review count and primary type. Missing keys (old files, OSM) become None or ''."""
    return {
        "place_id": str(source.get("place_id") or "").strip()[:200],
        "rating": _coerce_rating(source.get("rating")),
        "user_rating_count": _coerce_count(source.get("user_rating_count")),
        "primary_type": str(source.get("primary_type") or "").strip()[:80],
    }


def choose_google_place(places: Sequence[Mapping[str, Any]], lat: float, lon: float) -> dict[str, Any] | None:
    """Pick the main POI and up to MAX_CANDIDATES alternatives from Google results.

    Returns None when there is no usable name (only agencies, offices, codes or nothing), so the
    caller falls back to a region-level lookup instead of naming an office.
    """
    candidates = []
    for place in places:
        if not isinstance(place, dict):
            continue
        candidate = _google_candidate(place, lat, lon)
        if candidate is not None and candidate["distance_m"] <= GOOGLE_RADIUS_M + 1:
            candidates.append(candidate)
    if not candidates:
        return None
    usable = sorted((c for c in candidates if not c["junk"]), key=_candidate_sort_key)
    if not usable:
        return None
    main = usable[0]
    seen: set[str] = set()
    alternatives: list[dict[str, Any]] = []
    for candidate in usable:
        if candidate["label"] in seen:
            continue
        seen.add(candidate["label"])
        alternatives.append({
            "place_label": candidate["label"],
            "category": candidate["category"],
            "distance_m": candidate["distance_m"],
            "source": "google",
            **{key: candidate[key] for key in PLACE_META_KEYS},
        })
        if len(alternatives) == MAX_CANDIDATES:
            break
    return {
        "place_label": main["label"],
        "category": main["category"],
        "region": main["region"],
        "country": main["country"],
        "candidates": alternatives,
        **{key: main[key] for key in PLACE_META_KEYS},
    }


# ---------------------------------------------------------------- geocoding cache and providers


def cache_key(lat: float, lon: float) -> str:
    """Grid key rounded to 4 decimals (about 11 m)."""
    return f"{lat + 0.0:.{CACHE_DECIMALS}f},{lon + 0.0:.{CACHE_DECIMALS}f}"


class GeocodeCache:
    """Global `data/geocode_cache.json`. Writes are atomic; a corrupt file starts an empty cache."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.corrupt = False
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entries = data.get("entries") if isinstance(data, dict) else None
                if isinstance(entries, dict):
                    self.entries = {str(k): v for k, v in entries.items() if isinstance(v, dict)}
                else:
                    self.corrupt = True
            except (OSError, UnicodeError, json.JSONDecodeError):
                self.corrupt = True

    def get(self, key: str) -> dict[str, Any] | None:
        """A deep copy: callers may change candidates freely without touching what `save()` writes."""
        entry = self.entries.get(key)
        return copy.deepcopy(entry) if entry is not None else None

    def put(self, key: str, entry: Mapping[str, Any]) -> None:
        self.entries[key] = {**copy.deepcopy(dict(entry)), "cache_version": CACHE_VERSION}

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": CACHE_VERSION, "entries": self.entries}, ensure_ascii=False, indent=2)
        _atomic_write_text(self.path, payload)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def nominatim_place(data: Mapping[str, Any]) -> dict[str, Any]:
    """Fields from a Nominatim jsonv2 reverse result.

    Boundaries and roads are not places: their name is dropped and only the region and country stay.
    """
    address = data.get("address") if isinstance(data.get("address"), dict) else {}
    locality = next(
        (str(address[key]) for key in ("city", "town", "village", "hamlet", "municipality", "suburb", "locality")
         if address.get(key)),
        "",
    )
    state = str(address.get("state") or address.get("region") or address.get("county") or "")
    country = str(address.get("country") or "")
    region = ", ".join(_unique_nonempty([locality, state, country]))
    osm_class = str(data.get("class") or data.get("category") or "")
    label = "" if osm_class in _OSM_NON_PLACE_CLASSES else clean_place_name(data.get("name"))
    if is_technical_code(label):
        label = ""
    category = "" if osm_class in _OSM_NON_PLACE_CLASSES else str(data.get("type") or osm_class or "").strip()
    return {"place_label": label, "category": category, "region": region, "country": country, "candidates": []}


class NominatimClient:
    """OpenStreetMap reverse geocoding under the Nominatim usage policy.

    Identifying User-Agent, at least `min_interval_s` between live requests (start to start), and a
    hard cap of `max_live_requests` per run. `sleep` and `clock` are injectable for tests.
    """

    def __init__(
        self,
        *,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        min_interval_s: float = NOMINATIM_MIN_INTERVAL_S,
        max_live_requests: int = NOMINATIM_MAX_LIVE_REQUESTS,
        user_agent: str = NOMINATIM_USER_AGENT,
    ) -> None:
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep
        self._clock = clock
        self.min_interval_s = max(min_interval_s, NOMINATIM_MIN_INTERVAL_S)
        self.max_live_requests = max_live_requests
        self.user_agent = user_agent
        self.live_requests = 0
        self._last_start: float | None = None

    @property
    def exhausted(self) -> bool:
        return self.live_requests >= self.max_live_requests

    def reverse(self, lat: float, lon: float) -> dict[str, Any] | None:
        if self.exhausted:
            raise LocationBudgetExceeded(
                f"Limit {self.max_live_requests} zapytań do OpenStreetMap w tym przebiegu został wyczerpany."
            )
        if self._last_start is not None:
            elapsed = self._clock() - self._last_start
            if elapsed < self.min_interval_s:
                self._sleep(self.min_interval_s - elapsed)
        query = urllib.parse.urlencode({
            "format": "jsonv2", "lat": f"{lat:.6f}", "lon": f"{lon:.6f}",
            "zoom": "16", "addressdetails": "1", "accept-language": "pl,en",
        })
        request = urllib.request.Request(
            f"{NOMINATIM_REVERSE_URL}?{query}",
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            method="GET",
        )
        self.live_requests += 1
        self._last_start = self._clock()
        try:
            with self._opener(request, timeout=HTTP_TIMEOUT_S) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            raise LocationError(f"OpenStreetMap odpowiedział HTTP {exc.code}.") from None
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise LocationError(f"OpenStreetMap jest niedostępny ({type(exc).__name__}).") from None
        try:
            data = json.loads(body or b"{}")
        except (json.JSONDecodeError, UnicodeError):
            raise LocationError("OpenStreetMap zwrócił nieczytelną odpowiedź.") from None
        if not isinstance(data, dict) or data.get("error"):
            return None
        return nominatim_place(data)


def google_nearby(
    lat: float,
    lon: float,
    api_key: str,
    *,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any] | None:
    """Best Google Places (New) POI within 200 m with alternatives, or None when there is no usable name.

    One request per stop. The field mask has no reviews, editorial summaries, price level or opening
    hours; it does carry the place id, rating, review count and primary type. The key is sent only in the header.
    """
    body = {
        "locationRestriction": {
            "circle": {"center": {"latitude": lat, "longitude": lon}, "radius": GOOGLE_RADIUS_M},
        },
        "maxResultCount": GOOGLE_MAX_RESULTS,
        "rankPreference": "DISTANCE",
        "languageCode": GOOGLE_LANGUAGE,
    }
    request = urllib.request.Request(
        GOOGLE_NEARBY_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": GOOGLE_FIELD_MASK,
        },
        method="POST",
    )
    try:
        with (opener or urllib.request.urlopen)(request, timeout=HTTP_TIMEOUT_S) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        raise LocationError(f"Google Places odpowiedział HTTP {exc.code}.") from None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise LocationError(f"Google Places jest niedostępny ({type(exc).__name__}).") from None
    try:
        data = json.loads(raw or b"{}")
    except (json.JSONDecodeError, UnicodeError):
        raise LocationError("Google Places zwrócił nieczytelną odpowiedź.") from None
    places = data.get("places") if isinstance(data, dict) else None
    if not isinstance(places, list):
        return None
    return choose_google_place(places, lat, lon)


class PlaceResolver:
    """Hybrid resolver: cache first, Google Places when a key is present, Nominatim otherwise.

    `live=False` uses only the cache (no network at all). Stale cache entries (no current
    `cache_version`) are refreshed in live mode and still readable offline. Warnings never contain the key.
    """

    def __init__(
        self,
        cache: GeocodeCache,
        *,
        google_api_key: str | None = None,
        google_call: Callable[[float, float], dict[str, Any] | None] | None = None,
        nominatim: NominatimClient | None = None,
        live: bool = True,
    ) -> None:
        self.cache = cache
        self.live = live
        self.google_api_key = (google_api_key or "").strip() if live else ""
        self._google_call = google_call
        self.nominatim = nominatim or NominatimClient()
        self.warnings: list[str] = []
        self.live_providers: set[str] = set()
        self.cache_hits = 0

    def _warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def _google(self, lat: float, lon: float) -> tuple[dict[str, Any] | None, bool]:
        """(entry, answered). `answered` is False when the request failed and should be retried later."""
        try:
            if self._google_call is not None:
                place = self._google_call(lat, lon)
            else:
                place = google_nearby(lat, lon, self.google_api_key)
        except LocationError as exc:
            self._warn(f"{exc} Użyto danych z OpenStreetMap, gdzie to możliwe.")
            return None, False
        if place is None:
            return None, True
        entry = {**place, "source": "google", "cached_at": _now_iso(), "google_checked": True}
        self.cache.put(cache_key(lat, lon), entry)
        self.live_providers.add("google")
        return entry, True

    def _nominatim(self, lat: float, lon: float, key: str, google_checked: bool) -> dict[str, Any] | None:
        try:
            place = self.nominatim.reverse(lat, lon)
        except LocationBudgetExceeded as exc:
            self._warn(str(exc) + " Pozostałe przystanki bez etykiety; uruchom ponownie, aby uzupełnić.")
            return None
        except LocationError as exc:
            self._warn(str(exc))
            return None
        entry = {
            **(place or {"place_label": "", "category": "", "region": "", "country": "", "candidates": []}),
            "source": "osm",
            "cached_at": _now_iso(),
            "google_checked": google_checked,
        }
        self.cache.put(key, entry)
        self.live_providers.add("osm")
        return entry

    def place_for(self, lat: float, lon: float) -> dict[str, Any]:
        """POI, region and candidates for a stop. Empty dict when nothing could be resolved."""
        key = cache_key(lat, lon)
        entry = self.cache.get(key)
        if not self.live:
            if entry:
                self.cache_hits += 1
                return entry
            return {}
        if entry and entry.get("cache_version") != CACHE_VERSION:
            entry = None  # stale: refresh from the providers
        key_present = bool(self.google_api_key)
        if entry and (entry.get("source") == "google" or not key_present or entry.get("google_checked")):
            self.cache_hits += 1
            return entry
        google_checked = bool(entry and entry.get("google_checked"))
        if key_present:
            place, answered = self._google(lat, lon)
            if place is not None:
                return place
            google_checked = answered
        if entry and entry.get("source") == "osm":
            refreshed = {**entry, "google_checked": google_checked}
            self.cache.put(key, refreshed)
            self.cache_hits += 1
            return dict(self.cache.get(key) or refreshed)
        return self._nominatim(lat, lon, key, google_checked) or {}

    def region_for(self, lat: float, lon: float) -> dict[str, Any]:
        """Region and country only (for in-transit points): cache first, then Nominatim, never a POI."""
        key = cache_key(lat, lon)
        entry = self.cache.get(key)
        if not self.live:
            if entry:
                self.cache_hits += 1
                return entry
            return {}
        if entry and entry.get("cache_version") == CACHE_VERSION:
            self.cache_hits += 1
            return entry
        return self._nominatim(lat, lon, key, False) or {}


def provider_summary(resolver: PlaceResolver | None) -> str:
    if resolver is None:
        return "brak"
    if resolver.live_providers:
        return "+".join(name for name in ("google", "osm") if name in resolver.live_providers)
    if resolver.cache_hits:
        return "cache"
    return "brak"


# ---------------------------------------------------------------- manual edits and the document


def apply_manual_edits(stops: list[dict[str, Any]], previous_stops: Sequence[Mapping[str, Any]]) -> None:
    """Carry custom_label and disabled over from the previous run for the same place.

    A previous stop matches only when it shares items or its centroid is within 150 m. The same
    stop_id alone is not enough: a renumbered stop must not inherit someone else's label or
    "disabled" flag. Among matches, shared items rank first, then stop_id, then distance.
    Each previous stop is used at most once.
    """
    used: set[int] = set()
    for stop in stops:
        best: tuple[tuple[int, int, int], int] | None = None
        for index, old in enumerate(previous_stops):
            if index in used:
                continue
            old_items = set(old.get("items") or [])
            overlap = len(old_items & set(stop["items"]))
            same_id = 1 if old.get("stop_id") == stop["stop_id"] else 0
            close = 0
            if _valid_stop_point(old):
                close = 1 if haversine_m((stop["lat"], stop["lon"]), (old["lat"], old["lon"])) < STOP_MAX_DISTANCE_M else 0
            if not (overlap or close):
                continue
            score = (1 if overlap else 0, same_id, close)
            if best is None or score > best[0]:
                best = (score, index)
        if best is None:
            continue
        old = previous_stops[best[1]]
        used.add(best[1])
        label = old.get("custom_label")
        stop["custom_label"] = label.strip() if isinstance(label, str) else ""
        stop["disabled"] = old.get("disabled") is True


def _valid_stop_point(stop: Mapping[str, Any]) -> bool:
    return valid_coordinate(stop.get("lat"), stop.get("lon")) is not None


def build_project_locations(
    items: Sequence[MediaItem],
    *,
    resolver: PlaceResolver | None = None,
    previous: Mapping[str, Any] | None = None,
    now: str | None = None,
    name_cache: PlaceNameCache | None = None,
    name_translator: Callable[[list[str]], Sequence[Any]] | None = None,
) -> dict[str, Any]:
    """Build the locations.json document from media items. Pure except for `resolver` calls."""
    working = [item.copy() for item in items]
    warnings: list[str] = []
    transit_pairs = resolve_video_locations(working)
    transit_names = {item.name for item, _point in transit_pairs}
    stops = group_stops(working)

    untimed = [item.name for item in working if item.coordinate and item.timestamp is None]
    if untimed:
        warnings.append(f"{len(untimed)} elementów z GPS nie ma czasu i nie zostało przypisanych do przystanków.")
    without_gps = sorted(set(
        [item.name for item in working if item.coordinate is None and item.name not in transit_names] + untimed
    ))

    in_transit: list[dict[str, Any]] = []
    for item, point in sorted(transit_pairs, key=lambda pair: (pair[0].timestamp or 0.0, pair[0].name)):
        record: dict[str, Any] = {"item": item.name, "region": "", "country": ""}
        if point is not None:
            record["lat"] = round(point[0], 6)
            record["lon"] = round(point[1], 6)
            if resolver is not None:
                place = resolver.region_for(*point)
                record["region"] = str(place.get("region") or "")
                record["country"] = str(place.get("country") or "")
        in_transit.append(record)

    if resolver is not None:
        for stop in stops:
            place = resolver.place_for(stop["lat"], stop["lon"])
            for field in ("place_label", "category", "region", "country"):
                stop[field] = str(place.get(field) or "")
            stop["source"] = str(place.get("source") or "")
            stop.update(place_metadata(place))
            stop["candidates"] = [dict(c) for c in (place.get("candidates") or []) if isinstance(c, dict)][:MAX_CANDIDATES]
        warnings.extend(resolver.warnings)
        if resolver.cache is not None and resolver.cache.corrupt:
            warnings.append("Plik geocode_cache.json był uszkodzony i został pominięty.")

    if name_cache is not None:
        translate_stop_names(stops, name_cache, name_translator)
    if previous and isinstance(previous.get("stops"), list):
        apply_manual_edits(stops, [s for s in previous["stops"] if isinstance(s, dict)])

    # Per-file overrides survive a rescan for files that are still in the project.
    present = {item.name for item in working}
    overrides = {
        name: dict(entry)
        for name, entry in clean_item_overrides(previous.get("item_overrides") if previous else None).items()
        if name in present
    }

    return {
        "version": SCHEMA_VERSION,
        "enabled": True,
        "updated_at": now or _now_iso(),
        "provider_summary": provider_summary(resolver),
        "warnings": _unique(warnings),
        "stops": stops,
        "in_transit": in_transit,
        "items_without_gps": without_gps,
        "item_overrides": overrides,
    }


# ---------------------------------------------------------------- per-file overrides and lookup

ITEM_NAME_MAX_CHARS = 500
ALTITUDE_LABEL_MIN_M = 250.0  # below this the altitude is not shown or used


# Which curiosity the user picked for a file: None (automatic), a fact id, or "none" (no fact).
FACT_CHOICES = (None, "f1", "f2", "f3", "none")


def clean_item_overrides(raw: Any) -> dict[str, dict[str, Any]]:
    """Old files have no `item_overrides` key: that means no overrides, never an error."""
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            continue
        label = entry.get("custom_label")
        chosen = entry.get("selected_fact_id")
        cleaned[name] = {
            "custom_label": label.strip() if isinstance(label, str) else "",
            "disabled": entry.get("disabled") is True,
            "selected_fact_id": chosen if chosen in FACT_CHOICES else None,
        }
    return cleaned


_NAME_SEPARATOR_RE = re.compile(r"\s*[|•·]\s*")
# Infrastructure and utility noise from Google listings: never a place the user should pick.
_INFRA_NOISE_RE = re.compile(r"(?i)\b(?:pss|gsm|kva?|substation|sub[\s-]?station|transformer|switchyard|pylon)\b")


def _latin_tokens(text: str) -> str:
    """Drop every whitespace token that contains a non-Latin letter; keep Latin words, digits and punctuation."""
    kept = []
    for token in text.split():
        letters = [char for char in token if char.isalpha()]
        if any(not unicodedata.name(char, "").startswith("LATIN") for char in letters):
            continue
        kept.append(token)
    return " ".join(kept)


def clean_candidate_name(raw: Any) -> str:
    """A readable Latin place name, or '' when nothing usable is left.

    Bilingual labels ('Iftalqoot Beach | شاطئ افتلقوت') keep their Latin part; labels made only of
    non-Latin text, technical codes ('33/11'), plus codes or infrastructure noise ('TawiAtair PSS') are rejected.
    """
    if not isinstance(raw, str):
        return ""
    for part in _NAME_SEPARATOR_RE.split(clean_place_name(raw)):
        latin = clean_place_name(_latin_tokens(part))
        if sum(char.isalpha() for char in latin) < 3:
            continue
        if "/" in latin or is_technical_code(latin) or _PLUS_CODE_RE.search(latin) or _INFRA_NOISE_RE.search(latin):
            continue
        return latin
    return ""


def normalize_bilingual_place_label(raw: Any) -> str:
    """The single rule for a place name, fresh from Google or read from a saved file (no network).

    1. Infrastructure noise ('PSS', 'kV', 'substation', ...) gives '' for the whole label, never a Latin fragment.
    2. Bilingual or mixed text gives its readable Latin part ('Iftalqoot Beach | شاطئ' -> 'Iftalqoot Beach');
       Latin text that is only a code, a plus code or a voltage gives ''.
    3. Purely non-Latin text is returned unchanged, so translate_stop_names can still translate it.
    """
    text = clean_place_name(raw)
    if not text or _INFRA_NOISE_RE.search(text):
        return ""
    latin = clean_candidate_name(text)
    if latin:
        return latin
    if any(char.isalpha() and unicodedata.name(char, "").startswith("LATIN") for char in text):
        return ""
    if re.search(r"\d\s*/\s*\d", text):
        return ""  # a non-Latin label that is only a voltage or a code
    return text


def _stop_candidate_labels(stop: Mapping[str, Any]) -> list[str]:
    labels = [clean_candidate_name(stop.get("place_label"))]
    for candidate in stop.get("candidates") or []:
        if isinstance(candidate, Mapping):
            labels.append(clean_candidate_name(candidate.get("place_label")))
    return _dedupe_labels(labels)


def _dedupe_labels(values: Iterable[str]) -> list[str]:
    """Unique non-empty labels, first spelling kept, case-insensitive."""
    seen: list[str] = []
    keys: set[str] = set()
    for value in values:
        text = value.strip() if isinstance(value, str) else ""
        key = text.casefold()
        if text and key not in keys:
            keys.add(key)
            seen.append(text)
    return seen


def _locate(locations_data: Mapping[str, Any], filename: str) -> tuple[Mapping[str, Any] | None, bool]:
    """(record, is_stop). The record is the stop or the in-transit entry that holds the file."""
    for stop in locations_data.get("stops") or []:
        if isinstance(stop, Mapping) and filename in (stop.get("items") or []):
            return stop, True
    for record in locations_data.get("in_transit") or []:
        if isinstance(record, Mapping) and record.get("item") == filename and _valid_stop_point(record):
            return record, False
    return None, False


def _repick_stored_main(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """The saved stop's main place under today's ranking, chosen from its saved candidates only.

    The stored place_label stays unless a saved candidate scores strictly higher. Never a request, never a write.
    """
    usable = [c for c in record.get("candidates") or [] if isinstance(c, Mapping) and is_usable_label(c.get("place_label"))]
    if not usable:
        return record
    best = max(usable, key=lambda c: (_stored_candidate_score(c), -(c.get("distance_m") or 0)))
    current_label = clean_candidate_name(record.get("place_label"))
    current = [c for c in usable if clean_candidate_name(c.get("place_label")) == current_label]
    if not current and current_label:
        return record  # a clean stored label that no saved candidate matches: keep it as saved
    if current and _stored_candidate_score(current[0]) >= _stored_candidate_score(best):
        return record  # the stored label is already the best: nothing to re-pick
    return {**record, "place_label": best.get("place_label") or "", "category": best.get("category") or ""}


def resolve_item_location(locations_data: Any, filename: str) -> dict[str, Any]:
    """What a single photo or clip shows: its name, candidates and state. Pure, never raises.

    The per-file override wins; without one, the stop-level custom_label/disabled from Part 1 apply.
    place_id, rating, user_rating_count and primary_type describe the active place when it is a Google place.
    """
    empty = {
        "item": filename if isinstance(filename, str) else "",
        "has_gps": False,
        "active_label": "",
        "place_label": "",
        "custom_label": "",
        "disabled": False,
        "candidates": [],
        "category": "",
        "region": "",
        "country": "",
        "altitude_m": None,
        **place_metadata({}),
        "typed_custom": False,
        "selected_fact_id": None,
    }
    if not isinstance(locations_data, Mapping) or not isinstance(filename, str) or not filename:
        return empty
    record, is_stop = _locate(locations_data, filename)
    if record is None:
        return empty
    overrides = clean_item_overrides(locations_data.get("item_overrides"))
    override = overrides.get(filename)
    selected_fact_id = override.get("selected_fact_id") if override is not None else None
    if override is not None:
        custom_label, disabled = override["custom_label"], override["disabled"]
    elif is_stop:
        custom_label = str(record.get("custom_label") or "").strip()
        disabled = record.get("disabled") is True
    else:
        custom_label, disabled = "", False

    # A saved stop without a manual edit may show a better saved candidate; a user's choice is never re-picked.
    shown = _repick_stored_main(record) if is_stop and override is None and not custom_label and not disabled else record
    place_label = clean_candidate_name(shown.get("place_label")) if is_stop else ""
    region = _latin_only(record.get("region"))
    altitude = record.get("altitude_m") if is_stop else None
    altitude_m = altitude if isinstance(altitude, (int, float)) and not isinstance(altitude, bool) and altitude >= ALTITUDE_LABEL_MIN_M else None
    candidates = _stop_candidate_labels(record) if is_stop else []
    if is_stop and not candidates and region:
        candidates = [region]  # no usable point of interest: the clean Latin region is the only candidate
    # A user's custom_label is never filtered; the automatic choice falls back to the first clean candidate.
    active = "" if disabled else (custom_label or place_label or (candidates[0] if candidates else region))
    meta = place_metadata({})
    typed_custom = False
    if is_stop and active and not disabled:
        matched = _stop_place_match(record, active)
        if matched is not None:
            meta = matched
    if custom_label:
        # A typed name is not a Google place; a picked candidate (stored as custom_label) keeps its identity.
        typed_custom = not is_stop or _stop_place_match(record, clean_candidate_name(custom_label)) is None
    return {
        "item": filename,
        "has_gps": True,
        "active_label": active,
        "place_label": place_label,
        "custom_label": custom_label,
        "disabled": disabled,
        "candidates": candidates,
        "category": str(shown.get("category") or "").strip() if is_stop else "",
        "region": region,
        "country": str(record.get("country") or "").strip(),
        "altitude_m": altitude_m,
        **meta,
        "typed_custom": typed_custom,
        "selected_fact_id": selected_fact_id,
    }


def _stop_place_match(record: Mapping[str, Any], label: str) -> dict[str, Any] | None:
    """Google metadata when `label` names the stop's main place or one of its candidates; None otherwise.

    The ◀ ▶ selector stores a picked candidate as custom_label, so a custom label that equals a known
    place is still that place (its place_id, rating and type apply), not a typed name.
    """
    if not label:
        return None
    if clean_candidate_name(record.get("place_label")) == label:
        return place_metadata(record)
    for candidate in record.get("candidates") or []:
        if isinstance(candidate, Mapping) and clean_candidate_name(candidate.get("place_label")) == label:
            return place_metadata(candidate)
    return None


# ---------------------------------------------------------------- non-Latin place names

NAME_CACHE_FILENAME = "place_names_cache.json"
NAME_CACHE_VERSION = 1


def default_name_cache_path() -> Path:
    return repository_root() / "data" / NAME_CACHE_FILENAME


def _name_norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _name_key(place_id: Any, name: Any) -> str:
    pid = str(place_id or "").strip()
    return f"pid:{pid}" if pid else f"name:{_name_norm(name)}"


def is_usable_label(raw: Any) -> bool:
    """A label that can reach the UI or TTS as it is (Latin, or bilingual with a usable Latin part)."""
    return bool(clean_candidate_name(raw))


class PlaceNameCache:
    """`data/place_names_cache.json`: translations of non-Latin Google names. Keys are the place_id, or the
    normalised original name when there is no place_id. Writes are atomic UTF-8; a corrupt file starts empty."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        self.corrupt = False
        self._dirty = False
        if path is not None and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                entries = data.get("entries") if isinstance(data, dict) else None
                if isinstance(entries, dict):
                    self.entries = {str(k): v for k, v in entries.items() if isinstance(v, dict)}
                else:
                    self.corrupt = True
            except (OSError, UnicodeError, ValueError):
                self.corrupt = True

    def get(self, place_id: Any, name: Any) -> str:
        for key in (_name_key(place_id, name), _name_key("", name)):
            entry = self.entries.get(key)
            if entry and isinstance(entry.get("translated"), str) and is_usable_label(entry["translated"]):
                return entry["translated"]
        return ""

    def put(self, place_id: Any, name: Any, translated: str) -> None:
        pid = str(place_id or "").strip()
        self.entries[_name_key(pid, name)] = {
            "original": str(name or "")[:200], "translated": str(translated)[:200], "place_id": pid,
        }
        self._dirty = True

    def save(self) -> None:
        if self.path is None or not self._dirty:
            return
        payload = json.dumps({"version": NAME_CACHE_VERSION, "entries": self.entries}, ensure_ascii=False, indent=2)
        _atomic_write_text(self.path, payload)
        self._dirty = False


def _stored_candidate_score(candidate: Mapping[str, Any]) -> float:
    return _candidate_score({
        "distance_m": candidate.get("distance_m") or 0,
        "priority": place_priority([str(candidate.get("primary_type") or "")], str(candidate.get("primary_type") or "")) if candidate.get("primary_type") else PRIORITY_NORMAL,
        "primary_type": candidate.get("primary_type") or "",
        "user_rating_count": candidate.get("user_rating_count"),
        "rating": candidate.get("rating"),
    })


def apply_name_translations(stops: Sequence[Any], cache: PlaceNameCache) -> int:
    """Replace cached translations in the stops' candidates, keep original_name, and re-rank. No network.

    The stop's main place follows the best candidate after re-ranking. Returns the number of changed stops.
    """
    changed = 0
    for stop in stops:
        if not isinstance(stop, dict):
            continue
        candidates = [c for c in stop.get("candidates") or [] if isinstance(c, dict)]
        touched = False
        for candidate in candidates:
            raw = str(candidate.get("original_name") or candidate.get("place_label") or "")
            if not raw or is_usable_label(raw):
                continue
            translated = cache.get(candidate.get("place_id"), raw)
            if translated and candidate.get("place_label") != translated:
                candidate["original_name"] = raw
                candidate["place_label"] = translated
                touched = True
        if not touched and not _stop_out_of_step(stop, candidates):
            continue
        order = sorted(candidates, key=lambda c: (-_stored_candidate_score(c), c.get("distance_m") or 0))
        stop["candidates"] = order[:MAX_CANDIDATES]
        top = next((c for c in order if is_usable_label(c.get("place_label"))), None)
        if top is None:
            changed += 1 if touched else 0  # translated candidates were stored, but no usable main place yet
            continue
        before = {key: stop.get(key) for key in ("place_label", "category", *PLACE_META_KEYS)}
        stop["place_label"] = top.get("place_label", "")
        stop["category"] = top.get("category", "")
        for key in PLACE_META_KEYS:
            stop[key] = top.get(key)
        if touched or {key: stop.get(key) for key in before} != before:
            changed += 1
    return changed


def _stop_out_of_step(stop: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> bool:
    """A saved stop whose own label is unusable, or that differs from a translated candidate with its place_id.

    Such a stop comes from an older, desynchronised cache entry: its candidates are already translated.
    """
    if not is_usable_label(stop.get("place_label")):
        return bool(candidates)
    pid = str(stop.get("place_id") or "").strip()
    if not pid:
        return False
    return any(
        str(c.get("place_id") or "").strip() == pid and c.get("place_label") != stop.get("place_label")
        for c in candidates
    )


def _is_well_rated(candidate: Mapping[str, Any]) -> bool:
    rating = candidate.get("rating")
    count = candidate.get("user_rating_count") or 0
    return isinstance(rating, (int, float)) and rating >= MIN_FACT_RATING_FOR_NAMES and count >= MIN_FACT_REVIEWS_FOR_NAMES


MIN_FACT_RATING_FOR_NAMES = 4.0  # the same bar as the curiosity gate (place_facts.MIN_FACT_RATING)
MIN_FACT_REVIEWS_FOR_NAMES = 50  # place_facts.MIN_FACT_REVIEWS


def _untranslatable_candidate(candidate: Mapping[str, Any], raw: str) -> bool:
    """Never sent to the translator: a junk type, infrastructure noise, a technical code, or a bilingual name
    whose Latin part is already readable (the read path uses that part, no request needed)."""
    if str(candidate.get("primary_type") or "").strip().casefold() in JUNK_PLACE_TYPES:
        return True
    if _INFRA_NOISE_RE.search(raw):
        return True
    normalized = normalize_bilingual_place_label(raw)
    return not normalized or is_usable_label(normalized)


def translate_stop_names(
    stops: Sequence[Any],
    cache: PlaceNameCache,
    translator: Callable[[list[str]], Sequence[Any]] | None,
    *,
    high_rated_only: bool = False,
) -> int:
    """Translate the non-Latin candidate names that the cache does not know yet, then re-rank.

    One batched call through `translator` (a list of names in, a list of translations out, aligned by index).
    Without a translator only the cache is applied. Never raises; returns the number of changed stops.
    """
    if translator is None:
        return apply_name_translations(stops, cache)
    pending: list[tuple[Any, str]] = []
    seen: set[str] = set()
    for stop in stops:
        if not isinstance(stop, dict):
            continue
        for candidate in stop.get("candidates") or []:
            if not isinstance(candidate, dict):
                continue
            raw = str(candidate.get("original_name") or candidate.get("place_label") or "")
            if not raw or is_usable_label(raw) or cache.get(candidate.get("place_id"), raw):
                continue
            if _untranslatable_candidate(candidate, raw):
                continue
            if high_rated_only and not _is_well_rated(candidate):
                continue
            key = _name_key(candidate.get("place_id"), raw)
            if key not in seen:
                seen.add(key)
                pending.append((candidate.get("place_id"), raw))
    if pending:
        try:
            answers = list(translator([raw for _pid, raw in pending]))
        except Exception:  # a translation problem never blocks the location result
            answers = []
        for (pid, raw), answer in zip(pending, answers):
            if isinstance(answer, str) and is_usable_label(answer):
                cache.put(pid, raw, clean_candidate_name(answer))
        try:
            cache.save()
        except OSError:
            pass
    return apply_name_translations(stops, cache)


def gps_item_names(locations_data: Any) -> list[str]:
    """Every file that has coordinates: stops first, then transit points. Order is stable."""
    if not isinstance(locations_data, Mapping):
        return []
    names: list[str] = []
    for stop in locations_data.get("stops") or []:
        if isinstance(stop, Mapping):
            names.extend(str(name) for name in stop.get("items") or [] if isinstance(name, str))
    for record in locations_data.get("in_transit") or []:
        if isinstance(record, Mapping) and _valid_stop_point(record) and isinstance(record.get("item"), str):
            names.append(record["item"])
    return _unique(names)


def known_item_names(locations_data: Any) -> set[str]:
    """Every file the document knows about, with or without GPS."""
    if not isinstance(locations_data, Mapping):
        return set()
    names = set(gps_item_names(locations_data))
    names.update(str(name) for name in locations_data.get("items_without_gps") or [] if isinstance(name, str))
    return names


def validate_item_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Nie podano zdjęcia ani klipu.")
    if len(name) > ITEM_NAME_MAX_CHARS or any(ord(char) < 32 or ord(char) == 127 for char in name):
        raise ValueError("Nieprawidłowa nazwa pliku.")
    return name


def update_item_override(document: dict[str, Any], filename: str, *, custom_label: Any = None, disabled: Any = None,
                         label_given: bool = False, disabled_given: bool = False,
                         selected_fact_id: Any = None, selected_given: bool = False) -> dict[str, Any]:
    """Change one file's override in place and return its resolved state.

    A new override starts from what the file shows now, so the untouched field keeps its value.
    """
    if not isinstance(document, dict):
        raise ValueError("Nie ma jeszcze rozpoznanych miejsc.")
    current = resolve_item_location(document, filename)
    if not current["has_gps"]:
        raise ValueError("Nie ma GPS dla tego zdjęcia, więc nie ma czego zmieniać.")
    overrides = clean_item_overrides(document.get("item_overrides"))
    entry = overrides.get(filename) or {"custom_label": current["custom_label"], "disabled": current["disabled"],
                                        "selected_fact_id": current.get("selected_fact_id")}
    if label_given:
        if (custom_label or "") != (entry["custom_label"] or ""):
            entry["selected_fact_id"] = None  # a new place drops the fact picked for the old one
        entry["custom_label"] = custom_label
    if disabled_given:
        entry["disabled"] = disabled
    if selected_given:
        if selected_fact_id not in FACT_CHOICES:
            raise ValueError("Nieprawidłowy wybór ciekawostki.")
        entry["selected_fact_id"] = selected_fact_id
    overrides[filename] = entry
    document["item_overrides"] = overrides
    return resolve_item_location(document, filename)


AI_TRIP_SUMMARY_MAX_PLACES = 25


def _latin_only(value: Any) -> str:
    """Keep only the Latin-alphabet parts of a comma-separated place string (a country, a region)."""
    if not isinstance(value, str):
        return ""
    parts = [part.strip() for part in _ADDRESS_SPLIT_RE.split(clean_place_name(value))]
    kept = [part for part in parts if part and is_latin_name(part) and not _PLUS_CODE_RE.search(part)]
    return ", ".join(kept)


# Words that make an uncategorised Latin name a recognisable place (EN and PL, matched as whole words).
GEO_PLACE_KEYWORDS = (
    "beach", "bay", "coast", "cliff", "mountain", "mount", "jabal", "jebel", "peak", "valley", "wadi",
    "canyon", "gorge", "waterfall", "falls", "lake", "lagoon", "island", "desert", "oasis", "dune", "forest",
    "park", "garden", "reserve", "view", "viewpoint", "lookout", "mosque", "temple", "shrine", "church",
    "cathedral", "castle", "fort", "palace", "ruins", "museum", "harbor", "harbour", "marina", "resort",
    "old town", "plaża", "zatoka", "góra", "dolina", "wodospad", "zamek", "twierdza", "pałac", "meczet",
    "świątynia", "klif",
)
_GEO_KEYWORD_RE = re.compile(
    r"(?<![^\W\d_])(?:"
    + "|".join(re.escape(word) for word in sorted(GEO_PLACE_KEYWORDS, key=len, reverse=True))
    + r")(?![^\W\d_])",
    re.IGNORECASE,
)


def _has_geo_keyword(name: str) -> bool:
    return bool(_GEO_KEYWORD_RE.search(name))


def _confident_auto_place(name: str, category: str) -> bool:
    """An automatically found name is passed to the AI when it is Latin, not technical, and either
    categorised or a recognisable geographic name (e.g. 'Fazayah Beach 2' with an empty category)."""
    if not name or not is_latin_name(name) or is_technical_code(name) or _PLUS_CODE_RE.search(name) or "/" in name:
        return False
    return bool(category.strip()) or _has_geo_keyword(name)


def build_ai_location_context(locations_data: Any, item_names: Iterable[str] | None = None) -> dict[str, Any]:
    """Compact, confidence-filtered place context for the AI prompts. Pure, never raises.

    Returns {"enabled", "trip_summary", "by_item"}; by_item is keyed by file name. A file the user
    switched to "Brak" carries only user_disabled=True and no place name. Coordinates never appear here.
    """
    empty: dict[str, Any] = {"enabled": False, "trip_summary": "", "by_item": {}}
    if not isinstance(locations_data, Mapping) or locations_data.get("enabled") is False:
        return empty
    wanted = set(item_names) if item_names is not None else None
    by_item: dict[str, dict[str, Any]] = {}
    ordered_places: list[tuple[str, float | None]] = []
    countries: list[str] = []
    regions: list[str] = []
    for filename in gps_item_names(locations_data):
        if wanted is not None and filename not in wanted:
            continue
        info = resolve_item_location(locations_data, filename)
        if not info["has_gps"]:
            continue
        if info["disabled"]:
            by_item[filename] = {"place": "", "category": "", "region": "", "country": "",
                                 "altitude_m": None, "user_disabled": True}
            continue
        category = info["category"]
        if info["custom_label"]:
            place = clean_place_name(info["custom_label"])  # verified by the user: highest confidence
        else:
            candidate = clean_place_name(info["place_label"])
            if _INFRA_NOISE_RE.search(candidate):
                candidate = ""
            place = candidate if _confident_auto_place(candidate, category) else ""
        region = _latin_only(info["region"])
        country = _latin_only(info["country"])
        altitude = info["altitude_m"]
        if not isinstance(altitude, (int, float)) or isinstance(altitude, bool) or altitude < ALTITUDE_LABEL_MIN_M:
            altitude = None
        if not (place or region or country or altitude is not None):
            continue
        by_item[filename] = {"place": place, "category": category if place else "", "region": region,
                             "country": country, "altitude_m": altitude, "user_disabled": False}
        if place:
            ordered_places.append((place, altitude))
        if country and country not in countries:
            countries.append(country)
        if region and region not in regions:
            regions.append(region)
    seen: set[str] = set()
    place_parts: list[str] = []
    for place, altitude in ordered_places:
        if place in seen:
            continue
        seen.add(place)
        if len(place_parts) >= AI_TRIP_SUMMARY_MAX_PLACES:
            break
        place_parts.append(f"{place} (ok. {round(altitude)} m)" if altitude is not None else place)
    summary_parts = []
    if countries:
        summary_parts.append("Kraje: " + ", ".join(countries) + ".")
    if regions:
        summary_parts.append("Regiony: " + ", ".join(regions) + ".")
    if place_parts:
        summary_parts.append("Miejsca w kolejności przystanków: " + "; ".join(place_parts) + ".")
    return {"enabled": True, "trip_summary": " ".join(summary_parts), "by_item": by_item}


def _unique(values: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        os.replace(temp_name, path)
    finally:
        try:
            os.unlink(temp_name)
        except OSError:
            pass


def save_project_locations(project_dir: Path, document: Mapping[str, Any]) -> Path:
    path = Path(project_dir) / LOCATIONS_FILENAME
    _atomic_write_text(path, json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    return path


def load_project_locations(project_dir: Path) -> dict[str, Any] | None:
    """The saved document, or None when it is missing, unreadable or from another schema."""
    path = Path(project_dir) / LOCATIONS_FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("version") != SCHEMA_VERSION or not isinstance(data.get("stops"), list):
        return None
    return data


# ---------------------------------------------------------------- secrets and cache location


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_cache_path() -> Path:
    return repository_root() / "data" / CACHE_FILENAME


def load_google_maps_key(env_path: str | os.PathLike[str] | None = None) -> str:
    """GOOGLE_MAPS_API_KEY from the repository .env, then the process environment (same as TTS keys)."""
    path = Path(env_path) if env_path is not None else repository_root() / ".env"
    value = ""
    if path.is_file():
        try:
            from dotenv import dotenv_values
        except ImportError:
            dotenv_values = None  # type: ignore[assignment]
        if dotenv_values is not None:
            try:
                value = str(dotenv_values(path).get(GOOGLE_API_KEY_ENV) or "").strip()
            except (OSError, UnicodeError) as exc:
                raise LocationError(f"Nie można odczytać pliku .env ({type(exc).__name__}).") from None
    return value or os.environ.get(GOOGLE_API_KEY_ENV, "").strip()


# ---------------------------------------------------------------- inputs from a manifest or a folder

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".tif", ".tiff", ".webp", ".heic", ".heif"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}


def items_from_manifest(project_dir: Path, *, ffprobe: str | None = None) -> tuple[list[MediaItem], list[str]]:
    """Media items of a project, GPS read from the original files in `source_root`."""
    warnings: list[str] = []
    manifest = json.loads((Path(project_dir) / "manifest.json").read_text(encoding="utf-8"))
    source_root = Path(str(manifest.get("source_root") or ""))
    items: list[MediaItem] = []
    for photo in manifest.get("photos", []):
        if not isinstance(photo, dict) or not isinstance(photo.get("relative_path"), str):
            continue
        name = photo["relative_path"]
        media_type = "video" if photo.get("media_type") == "video" else "photo"
        path = source_root / name
        if not source_root or not path.is_file():
            warnings.append("Brak pliku źródłowego (dysk niepodłączony?) — pominięto GPS.")
            items.append(MediaItem(name, media_type, photo.get("taken_at")))
            continue
        if media_type == "video":
            try:
                metadata = probe_metadata(path, ffprobe)
                items.append(MediaItem(name, media_type, photo.get("taken_at"), video_gps_from_metadata(metadata), "video_metadata"))
            except LocationError as exc:
                warnings.append(str(exc))
                items.append(MediaItem(name, media_type, photo.get("taken_at")))
        else:
            coordinate, altitude = read_photo_location(path)
            items.append(MediaItem(name, media_type, photo.get("taken_at"), coordinate,
                                   "exif" if coordinate else None, altitude))
    return items, _unique(warnings)


def items_from_folder(folder: Path, *, ffprobe: str | None = None) -> tuple[list[MediaItem], list[str]]:
    """Photos and videos found in a folder (CLI without a project). Recursive."""
    warnings: list[str] = []
    items: list[MediaItem] = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and not p.name.startswith(".")):
        suffix = path.suffix.lower()
        name = path.relative_to(folder).as_posix()
        if suffix in PHOTO_SUFFIXES:
            coordinate, altitude = read_photo_location(path)
            items.append(MediaItem(name, "photo", _exif_taken_at(path), coordinate,
                                   "exif" if coordinate else None, altitude))
        elif suffix in VIDEO_SUFFIXES:
            try:
                metadata = probe_metadata(path, ffprobe)
            except LocationError as exc:
                warnings.append(str(exc))
                items.append(MediaItem(name, "video", None))
                continue
            coordinate = video_gps_from_metadata(metadata)
            items.append(MediaItem(name, "video", video_taken_at_from_metadata(metadata), coordinate,
                                   "video_metadata" if coordinate else None))
    return items, _unique(warnings)


def _exif_taken_at(path: Path) -> str | None:
    try:
        from PIL import Image

        with Image.open(path) as image:
            exif = image.getexif()
            value = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)  # DateTimeOriginal / DateTime
    except Exception:  # noqa: BLE001 - unreadable EXIF means no time, not a failure
        return None
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S").isoformat()
    except ValueError:
        return None


def refresh_project_locations(
    project_dir: Path,
    items: Sequence[MediaItem],
    resolver: PlaceResolver | None = None,
) -> dict[str, Any]:
    """Build from items, keep manual edits from the saved file, and save the result."""
    previous = load_project_locations(project_dir)
    document = build_project_locations(items, resolver=resolver, previous=previous)
    save_project_locations(project_dir, document)
    return document


# ---------------------------------------------------------------- CLI


def _cli(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m photo_inventory.locations",
        description="Wykrywa przystanki z GPS. Folder z manifest.json zapisuje locations.json w projekcie; "
                    "zwykły folder zdjęć wypisuje wynik JSON na stdout.",
    )
    parser.add_argument("folder", type=Path, help="katalog projektu (z manifest.json) lub folder zdjęć")
    parser.add_argument("--live", action="store_true",
                        help="zezwól na zapytania do Google Places (klucz z .env) i OpenStreetMap; bez flagi tylko cache")
    parser.add_argument("--no-google", action="store_true", help="nie używaj Google Places nawet przy kluczu")
    args = parser.parse_args(argv)

    folder: Path = args.folder.expanduser()
    if not folder.is_dir():
        print(f"Nie znaleziono katalogu: {folder}", file=sys.stderr)
        return 2
    try:
        google_key = "" if args.no_google else load_google_maps_key()
    except LocationError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    project_mode = (folder / "manifest.json").is_file()
    if project_mode:
        items, warnings = items_from_manifest(folder)
    else:
        items, warnings = items_from_folder(folder)

    cache = GeocodeCache(default_cache_path())
    resolver = PlaceResolver(cache, google_api_key=google_key, live=args.live)
    if not args.live:
        warnings.append("Tryb offline: użyto wyłącznie cache. Dodaj --live, aby pobrać nazwy miejsc.")
    if args.live and not google_key and not args.no_google:
        warnings.append("Brak GOOGLE_MAPS_API_KEY w .env — używam OpenStreetMap.")
    try:
        if project_mode:
            document = refresh_project_locations(folder, items, resolver)
        else:
            document = build_project_locations(items, resolver=resolver)
    finally:
        if args.live:
            cache.save()
    document["warnings"] = _unique(list(warnings) + list(document.get("warnings", [])))
    if project_mode:
        print(f"Zapisano {folder / LOCATIONS_FILENAME}")
    print(json.dumps(document, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(_cli())
