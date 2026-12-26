"""GPS-based location detection for creator projects: stops, places and `locations.json`.

Part 1 of the GPS location feature: backend only. Nothing here runs during a normal scan, and
no network call happens unless a caller explicitly asks for a live resolver.

Data flow:
  1. read GPS from photo EXIF and video containers (ffprobe tags, ISO 6709);
  2. give videos without GPS a position from geotagged neighbours, or mark them as in transit;
  3. group chronologically into stops (30 min gap or 150 m jump starts a new stop);
  4. resolve each stop to a place: Google Places (New) when GOOGLE_MAPS_API_KEY is set, with
     OpenStreetMap Nominatim as the default and as the fallback for the region;
  5. keep manual edits (custom_label, disabled) from the previous locations.json and save it.

Secrets: the Google key is sent only in the X-Goog-Api-Key header. It never goes into URLs,
logs, warnings or exception messages.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .core import IFD_GPS, _enable_heif, parse_gps

SCHEMA_VERSION = 1
LOCATIONS_FILENAME = "locations.json"
CACHE_FILENAME = "geocode_cache.json"
GOOGLE_API_KEY_ENV = "GOOGLE_MAPS_API_KEY"

NULL_ISLAND_RADIUS_DEG = 0.001
PHOTO_MAX_GAP_S = 300.0  # a video inherits GPS only from a photo this close in time
TRANSIT_WINDOW_S = 900.0  # photos on both sides within this window define a transit check
TRANSIT_MAX_DISTANCE_M = 500.0  # if the two sides are farther apart, the video is in transit
STOP_MAX_GAP_S = 1800.0
STOP_MAX_DISTANCE_M = 150.0
GOOGLE_RADIUS_M = 150.0
GOOGLE_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
GOOGLE_FIELD_MASK = (
    "places.displayName,places.primaryType,places.primaryTypeDisplayName,"
    "places.formattedAddress,places.location"
)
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


def read_photo_gps(path: Path) -> Coordinate | None:
    """GPS from a photo's EXIF. A broken, unsupported or GPS-less file gives None, never a crash."""
    _enable_heif()  # no-op when pillow-heif is not installed
    try:
        from PIL import Image

        with Image.open(path) as image:
            exif = image.getexif()
            gps_ifd = exif.get_ifd(IFD_GPS) if exif else {}
    except Exception:  # noqa: BLE001 - any decoding problem means "no GPS for this file"
        return None
    return photo_gps_from_exif_ifd(gps_ifd)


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

    __slots__ = ("name", "media_type", "taken_at", "coordinate", "gps_source", "timestamp")

    def __init__(
        self,
        name: str,
        media_type: str,
        taken_at: str | None,
        coordinate: Coordinate | None = None,
        gps_source: str | None = None,
    ) -> None:
        if media_type not in ("photo", "video"):
            raise ValueError(f"Nieznany typ elementu: {media_type!r}")
        self.name = name
        self.media_type = media_type
        self.taken_at = taken_at if isinstance(taken_at, str) and taken_at.strip() else None
        self.coordinate = valid_coordinate(*coordinate) if coordinate else None
        self.gps_source = gps_source if self.coordinate else None
        self.timestamp = timestamp_of(self.taken_at)

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"MediaItem({self.name!r}, {self.media_type}, {self.taken_at!r}, {self.coordinate!r})"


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
    return {
        "stop_id": f"stop_{index:03d}",
        "lat": round(centroid[0], 6),
        "lon": round(centroid[1], 6),
        "start_time": first.taken_at,
        "end_time": last.taken_at,
        "photo_count": sum(1 for item in members if item.media_type == "photo"),
        "video_count": sum(1 for item in members if item.media_type == "video"),
        "items": [item.name for item in members],
        "place_label": "",
        "category": "",
        "region": "",
        "country": "",
        "source": "",
        "custom_label": "",
        "disabled": False,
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
        entry = self.entries.get(key)
        return dict(entry) if entry is not None else None

    def put(self, key: str, entry: Mapping[str, Any]) -> None:
        self.entries[key] = dict(entry)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"version": 1, "entries": self.entries}, ensure_ascii=False, indent=2)
        _atomic_write_text(self.path, payload)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _split_region(parts: Sequence[str]) -> tuple[str, str]:
    """(region, country) from address parts ordered from local to national."""
    clean = [part.strip() for part in parts if isinstance(part, str) and part.strip()]
    if not clean:
        return "", ""
    country = clean[-1]
    unique: list[str] = []
    for part in clean:
        if part not in unique:
            unique.append(part)
    return ", ".join(unique), country


def nominatim_place(data: Mapping[str, Any]) -> dict[str, str]:
    """Fields from a Nominatim jsonv2 reverse result."""
    address = data.get("address") if isinstance(data.get("address"), dict) else {}
    locality = next(
        (str(address[key]) for key in ("city", "town", "village", "hamlet", "municipality", "suburb", "locality")
         if address.get(key)),
        "",
    )
    state = str(address.get("state") or address.get("region") or address.get("county") or "")
    country = str(address.get("country") or "")
    region, _ = _split_region([locality, state, country])
    label = str(data.get("name") or "").strip()
    category = str(data.get("category") or data.get("type") or "").strip()
    return {"place_label": label, "category": category, "region": region, "country": country}


def google_place(place: Mapping[str, Any]) -> dict[str, str]:
    """Fields from a Google Places (New) result. Region and country come from formattedAddress."""
    name = place.get("displayName") if isinstance(place.get("displayName"), dict) else {}
    kind = place.get("primaryTypeDisplayName") if isinstance(place.get("primaryTypeDisplayName"), dict) else {}
    formatted = str(place.get("formattedAddress") or "")
    parts = [part for part in formatted.split(",")]
    region, country = _split_region(parts[-3:-1] + parts[-1:] if len(parts) >= 2 else parts)
    return {
        "place_label": str(name.get("text") or "").strip(),
        "category": str(kind.get("text") or place.get("primaryType") or "").strip(),
        "region": region,
        "country": country,
    }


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

    def reverse(self, lat: float, lon: float) -> dict[str, str] | None:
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
) -> dict[str, str] | None:
    """Closest Google Places (New) POI within 150 m, or None when there is none.

    The field mask excludes reviews, editorial summaries, price level, opening hours and rating.
    """
    body = {
        "locationRestriction": {
            "circle": {"center": {"latitude": lat, "longitude": lon}, "radius": GOOGLE_RADIUS_M},
        },
        "maxResultCount": 5,
        "rankPreference": "DISTANCE",
        "languageCode": "pl",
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
    best: tuple[float, dict[str, Any]] | None = None
    for place in places:
        if not isinstance(place, dict):
            continue
        location = place.get("location") if isinstance(place.get("location"), dict) else {}
        coordinate = valid_coordinate(location.get("latitude"), location.get("longitude"))
        if coordinate is None:
            continue
        distance = haversine_m((lat, lon), coordinate)
        if distance <= GOOGLE_RADIUS_M and (best is None or distance < best[0]):
            best = (distance, place)
    return google_place(best[1]) if best else None


class PlaceResolver:
    """Hybrid resolver: cache first, Google Places when a key is present, Nominatim otherwise.

    `live=False` uses only the cache (no network at all). Warnings never contain the key.
    """

    def __init__(
        self,
        cache: GeocodeCache,
        *,
        google_api_key: str | None = None,
        google_call: Callable[[float, float], dict[str, str] | None] | None = None,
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

    def _google(self, lat: float, lon: float, key: str) -> tuple[dict[str, Any] | None, bool]:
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
        if not self.live:
            return None
        try:
            place = self.nominatim.reverse(lat, lon)
        except LocationBudgetExceeded as exc:
            self._warn(str(exc) + " Pozostałe przystanki bez etykiety; uruchom ponownie, aby uzupełnić.")
            return None
        except LocationError as exc:
            self._warn(str(exc))
            return None
        entry = {
            **(place or {"place_label": "", "category": "", "region": "", "country": ""}),
            "source": "osm",
            "cached_at": _now_iso(),
            "google_checked": google_checked,
        }
        self.cache.put(key, entry)
        self.live_providers.add("osm")
        return entry

    def place_for(self, lat: float, lon: float) -> dict[str, Any]:
        """POI and region for a stop. Empty dict when nothing could be resolved."""
        key = cache_key(lat, lon)
        entry = self.cache.get(key)
        if entry and (entry.get("source") == "google" or not self.google_api_key or entry.get("google_checked")):
            self.cache_hits += 1
            return entry
        google_checked = bool(entry and entry.get("google_checked"))
        if self.google_api_key and self.live:
            place, answered = self._google(lat, lon, self.google_api_key)
            if place is not None:
                return place
            google_checked = answered
        if entry and entry.get("source") == "osm":
            refreshed = {**entry, "google_checked": google_checked}
            self.cache.put(key, refreshed)
            self.cache_hits += 1
            return refreshed
        if not self.live:
            return {}
        return self._nominatim(lat, lon, key, google_checked) or {}

    def region_for(self, lat: float, lon: float) -> dict[str, Any]:
        """Region and country only (for in-transit points): cache first, then Nominatim, never a POI."""
        key = cache_key(lat, lon)
        entry = self.cache.get(key)
        if entry:
            self.cache_hits += 1
            return entry
        if not self.live:
            return {}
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
) -> dict[str, Any]:
    """Build the locations.json document from media items. Pure except for `resolver` calls."""
    working = [MediaItem(item.name, item.media_type, item.taken_at, item.coordinate, item.gps_source) for item in items]
    warnings: list[str] = []
    transit_pairs = resolve_video_locations(working)
    transit_names = {item.name for item, _point in transit_pairs}
    stops = group_stops(working)

    untimed = [item.name for item in working if item.coordinate and item.timestamp is None]
    if untimed:
        warnings.append(f"{len(untimed)} elementów z GPS nie ma czasu i nie zostało przypisanych do przystanków.")
    without_gps = sorted(
        item.name for item in working
        if item.coordinate is None and item.name not in transit_names
    )
    without_gps = sorted(set(without_gps + untimed))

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
        warnings.extend(resolver.warnings)
        if resolver.cache is not None and resolver.cache.corrupt:
            warnings.append("Plik geocode_cache.json był uszkodzony i został pominięty.")

    if previous and isinstance(previous.get("stops"), list):
        apply_manual_edits(stops, [s for s in previous["stops"] if isinstance(s, dict)])

    return {
        "version": SCHEMA_VERSION,
        "enabled": True,
        "updated_at": now or _now_iso(),
        "provider_summary": provider_summary(resolver),
        "warnings": _unique(warnings),
        "stops": stops,
        "in_transit": in_transit,
        "items_without_gps": without_gps,
    }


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
            coordinate = read_photo_gps(path)
            items.append(MediaItem(name, media_type, photo.get("taken_at"), coordinate, "exif" if coordinate else None))
    return items, _unique(warnings)


def items_from_folder(folder: Path, *, ffprobe: str | None = None) -> tuple[list[MediaItem], list[str]]:
    """Photos and videos found directly in a folder (CLI without a project). Recursive."""
    warnings: list[str] = []
    items: list[MediaItem] = []
    for path in sorted(p for p in Path(folder).rglob("*") if p.is_file() and not p.name.startswith(".")):
        suffix = path.suffix.lower()
        name = path.relative_to(folder).as_posix()
        if suffix in PHOTO_SUFFIXES:
            coordinate = read_photo_gps(path)
            items.append(MediaItem(name, "photo", _exif_taken_at(path), coordinate, "exif" if coordinate else None))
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
