"""Local, non-destructive photo review gallery with time and GPS zones."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from . import core

STATE_VERSION = 1
DECISIONS = frozenset({"undecided", "keep", "maybe", "reject"})
EARTH_RADIUS_M = 6_371_008.8
DEFAULT_ZONE_RADIUS_M = 400
DEFAULT_HOTEL_RADIUS_M = 500
DEFAULT_VISIT_GAP_MINUTES = 60
MAX_NOTE_LENGTH = 2000
MAX_ZONE_LABEL_LENGTH = 80


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres. Coordinates are validated, not guessed."""
    coordinates = (lat1, lon1, lat2, lon2)
    if not all(math.isfinite(float(value)) for value in coordinates):
        raise ValueError("Współrzędne muszą być skończonymi liczbami.")
    if not (-90 <= lat1 <= 90 and -90 <= lat2 <= 90):
        raise ValueError("Szerokość geograficzna musi być w zakresie -90..90.")
    if not (-180 <= lon1 <= 180 and -180 <= lon2 <= 180):
        raise ValueError("Długość geograficzna musi być w zakresie -180..180.")

    lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
    dlat = lat2_r - lat1_r
    dlon = math.radians(lon2 - lon1)
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(value)))


def _safe_trip_slug(trip_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", trip_id.strip(), flags=re.ASCII).strip("._-")
    if not slug:
        raise ValueError("Identyfikator podróży musi zawierać litery lub cyfry.")
    return slug[:80]


def _within(candidate: Path, parent: Path) -> bool:
    try:
        return os.path.commonpath((os.path.normcase(str(candidate)), os.path.normcase(str(parent)))) == os.path.normcase(str(parent))
    except ValueError:
        return False


def _ensure_state_path_ignored(state_path: Path, thumbnail_dir: Path) -> None:
    """Refuse to write GPS/private review state into an unignored Git worktree."""
    repository_root = next((parent for parent in (state_path.parent, *state_path.parents) if (parent / ".git").exists()), None)
    if repository_root is None:
        return
    try:
        resolved_root = repository_root.resolve(strict=True)
    except OSError as exc:
        raise ValueError("Nie można potwierdzić reguły .gitignore dla lokalnego stanu. Wybierz katalog poza repozytorium Git.") from exc

    try:
        state_dir_relative = state_path.parent.resolve(strict=False).relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError("Katalog stanu leży poza wykrytym repozytorium Git. Wybierz inny katalog stanu.") from exc
    try:
        tracked = subprocess.run(
            ["git", "--literal-pathspecs", "-C", str(repository_root), "ls-files", "--", state_dir_relative],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise ValueError("Nie można sprawdzić, czy katalog stanu jest już śledzony przez Git.") from exc
    if tracked.returncode != 0:
        raise ValueError("Nie można sprawdzić, czy katalog stanu jest już śledzony przez Git.")
    if tracked.stdout.strip():
        raise ValueError("Katalog lokalnego stanu zawiera już pliki śledzone przez Git; usuń je z indeksu przed uruchomieniem galerii.")

    sentinels = (
        state_path,
        state_path.parent / ".gallery_state.ignore-check.tmp",
        thumbnail_dir / ("ph-" + "a" * 64 + ".jpg"),
    )
    for candidate in sentinels:
        try:
            relative = candidate.resolve(strict=False).relative_to(resolved_root).as_posix()
        except ValueError as exc:
            raise ValueError("Katalog stanu leży poza wykrytym repozytorium Git. Wybierz inny katalog stanu.") from exc
        try:
            result = subprocess.run(
                ["git", "-C", str(repository_root), "check-ignore", "--quiet", "--no-index", relative],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError as exc:
            raise ValueError("Nie można potwierdzić reguły .gitignore dla lokalnego stanu. Wybierz katalog poza repozytorium Git.") from exc
        if result.returncode != 0:
            raise ValueError("Lokalny stan zawiera GPS i ścieżki; katalog w repozytorium musi być ignorowany przez .gitignore albo znajdować się poza Git.")


def _photo_id(relative_path: str, size: int, mtime_ns: int) -> str:
    """Stable local identity without hashing/reading all image bytes.

    The relative path, size and modification time are sufficient for review
    state identity while avoiding a full-file read solely for an ID. A changed
    file receives a new ID and its previous state remains archived as stale.
    """
    material = f"{relative_path}\0{size}\0{mtime_ns}".encode("utf-8")
    return "ph-" + hashlib.sha256(material).hexdigest()


def _capture_datetime(record: dict[str, Any]) -> datetime | None:
    exif = record.get("exif_datetime") or {}
    value = exif.get("value")
    if not isinstance(value, str):
        return None
    for pattern in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            # EXIF wall-clock time is kept as written. No timezone is inferred.
            return datetime.strptime(value, pattern)
        except ValueError:
            pass
    return None


def _coordinate(record: dict[str, Any]) -> tuple[float, float] | None:
    gps = record.get("gps") or {}
    lat = gps.get("latitude_decimal_degrees")
    lon = gps.get("longitude_decimal_degrees")
    if gps.get("status") != "obecne" or lat is None or lon is None:
        return None
    try:
        lat_f, lon_f = float(lat), float(lon)
        if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
            return None
        if not (-90 <= lat_f <= 90 and -180 <= lon_f <= 180):
            return None
        return lat_f, lon_f
    except (TypeError, ValueError, OverflowError):
        return None


def _spherical_center(points: list[tuple[float, float]]) -> tuple[float, float]:
    x = y = z = 0.0
    for latitude, longitude in points:
        lat_r, lon_r = math.radians(latitude), math.radians(longitude)
        x += math.cos(lat_r) * math.cos(lon_r)
        y += math.cos(lat_r) * math.sin(lon_r)
        z += math.sin(lat_r)
    count = len(points)
    x, y, z = x / count, y / count, z / count
    longitude = math.atan2(y, x)
    hyp = math.sqrt(x * x + y * y)
    latitude = math.atan2(z, hyp)
    return math.degrees(latitude), math.degrees(longitude)


def cluster_zones(records: list[dict[str, Any]], radius_m: int) -> list[dict[str, Any]]:
    """Cluster photos by GPS using fixed leaders, avoiding transitive chaining.

    Each point must be within ``radius_m`` of a zone's fixed anchor. The anchor
    never moves as points are added, so A-B and B-C proximity cannot silently
    merge distant A and C. Zones are global across dates; visits are built later.
    """
    if isinstance(radius_m, bool) or not isinstance(radius_m, int) or not 100 <= radius_m <= 1000:
        raise ValueError("Promień strefy musi być liczbą całkowitą w zakresie 100–1000 m.")

    geotagged = [record for record in records if _coordinate(record) is not None]
    geotagged.sort(
        key=lambda record: (
            record.get("capture_sort") or "9999",
            record["relative_path"].casefold(),
            record["relative_path"],
            record["photo_id"],
        )
    )

    clusters: list[dict[str, Any]] = []
    for record in geotagged:
        lat, lon = _coordinate(record)  # type: ignore[misc]
        candidates = [
            (haversine_m(lat, lon, cluster["anchor_lat"], cluster["anchor_lon"]), index)
            for index, cluster in enumerate(clusters)
        ]
        nearest = min(candidates, default=(math.inf, -1))
        if nearest[0] <= radius_m:
            clusters[nearest[1]]["records"].append(record)
        else:
            clusters.append({
                "seed_photo_id": record["photo_id"],
                "anchor_lat": lat,
                "anchor_lon": lon,
                "records": [record],
            })

    zones: list[dict[str, Any]] = []
    for cluster in clusters:
        members = cluster["records"]
        seed = cluster["seed_photo_id"]
        zone_id = "zone-" + hashlib.sha256(seed.encode("ascii")).hexdigest()[:12]
        center_lat, center_lon = _spherical_center([_coordinate(member) for member in members])  # type: ignore[list-item]
        labels = sorted({member.get("zone_label", "").strip() for member in members if member.get("zone_label", "").strip()}, key=str.casefold)
        label = labels[0] if len(labels) == 1 else ""
        for member in members:
            member["zone_id"] = zone_id
            if len(labels) == 1:
                member["zone_label"] = label
            member["zone_label_conflict"] = labels if len(labels) > 1 else []

        zones.append({
            "zone_id": zone_id,
            "label": label,
            "label_conflict": labels if len(labels) > 1 else [],
            "anchor_lat": cluster["anchor_lat"],
            "anchor_lon": cluster["anchor_lon"],
            "center_lat": center_lat,
            "center_lon": center_lon,
            "photo_ids": [member["photo_id"] for member in members],
            "photo_count": len(members),
            "day_count": 0,
            "visit_count": 0,
            "suggestion": "",
        })

    for record in records:
        if _coordinate(record) is None:
            record["zone_id"] = None
            record["zone_label"] = ""
            record["zone_label_conflict"] = []
    return zones


def _apply_manual_visit_label(visit: dict[str, Any], members: list[dict[str, Any]]) -> None:
    """Derive a shared manual label for a GPS-unlocated time block."""
    labels = sorted({
        label.strip()
        for record in members
        if isinstance((label := record.get("visit_label", "")), str) and label.strip()
    }, key=str.casefold) if visit.get("zone_id") is None else []
    visit["label"] = labels[0] if len(labels) == 1 else ""
    visit["label_conflict"] = labels if len(labels) > 1 else []
    for record in members:
        record["visit_label_conflict"] = list(visit["label_conflict"])


def build_visits(records: list[dict[str, Any]], gap_minutes: int = DEFAULT_VISIT_GAP_MINUTES) -> list[dict[str, Any]]:
    """Create chronological visit blocks while keeping spatial zone IDs shared."""
    if isinstance(gap_minutes, bool) or not isinstance(gap_minutes, int) or not 15 <= gap_minutes <= 240:
        raise ValueError("Przerwa wizyty musi wynosić 15–240 minut.")

    by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    undated: list[dict[str, Any]] = []
    for record in records:
        if record.get("capture_day"):
            by_day[record["capture_day"]].append(record)
        else:
            undated.append(record)

    visits: list[dict[str, Any]] = []
    for day in sorted(by_day):
        day_records = sorted(
            by_day[day],
            key=lambda record: (record.get("capture_sort") or "9999", record["relative_path"].casefold(), record["relative_path"]),
        )
        current: list[dict[str, Any]] = []
        previous_zone: str | None = None
        previous_time: datetime | None = None
        visit_index = 0

        def flush() -> None:
            nonlocal current, visit_index
            if not current:
                return
            visit_index += 1
            zone_id = current[0].get("zone_id")
            visit_id = f"{day}|{zone_id or 'unlocated'}|{visit_index}"
            times = [record.get("capture_sort") for record in current if record.get("capture_sort")]
            visit = {
                "visit_id": visit_id,
                "day": day,
                "zone_id": zone_id,
                "photo_ids": [record["photo_id"] for record in current],
                "photo_count": len(current),
                "start_time": min(times)[11:19] if times else None,
                "end_time": max(times)[11:19] if times else None,
            }
            _apply_manual_visit_label(visit, current)
            visits.append(visit)
            for record in current:
                record["visit_id"] = visit_id
            current = []

        for record in day_records:
            captured = datetime.fromisoformat(record["capture_sort"]) if record.get("capture_sort") else None
            zone_id = record.get("zone_id")
            time_gap = None
            if captured is not None and previous_time is not None:
                time_gap = (captured - previous_time).total_seconds() / 60
            split = bool(current) and (
                zone_id != previous_zone
                or (time_gap is not None and time_gap > gap_minutes)
                or (captured is None and previous_time is not None)
            )
            if split:
                flush()
            current.append(record)
            previous_zone = zone_id
            previous_time = captured
        flush()

    if undated:
        undated.sort(key=lambda record: (record.get("zone_id") or "", record["relative_path"].casefold(), record["relative_path"]))
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in undated:
            groups[record.get("zone_id") or "unlocated"].append(record)
        for zone_key, members in sorted(groups.items()):
            visit_id = f"undated|{zone_key}"
            visit = {
                "visit_id": visit_id,
                "day": None,
                "zone_id": members[0].get("zone_id"),
                "photo_ids": [record["photo_id"] for record in members],
                "photo_count": len(members),
                "start_time": None,
                "end_time": None,
            }
            _apply_manual_visit_label(visit, members)
            visits.append(visit)
            for record in members:
                record["visit_id"] = visit_id

    return visits


class GalleryStore:
    """Private JSON state and thumbnails for one locally reviewed source folder."""

    def __init__(
        self,
        source_dir: str | os.PathLike[str],
        trip_id: str,
        state_dir: str | os.PathLike[str],
        *,
        zone_radius_m: int | None = None,
        hotel_radius_m: int | None = None,
        visit_gap_minutes: int | None = None,
    ) -> None:
        self.source_root = Path(source_dir).expanduser().resolve(strict=True)
        if not self.source_root.is_dir():
            raise ValueError("Źródło musi być katalogiem.")
        self.trip_id = trip_id.strip()
        self.trip_slug = _safe_trip_slug(self.trip_id)
        self.state_dir = Path(state_dir).expanduser().resolve(strict=False) / self.trip_slug
        if _within(self.state_dir, self.source_root):
            raise ValueError("Dane galerii muszą być poza folderem źródłowym.")
        self.state_path = self.state_dir / "gallery_state.json"
        self.thumbnail_dir = self.state_dir / "thumbnails"
        _ensure_state_path_ignored(self.state_path, self.thumbnail_dir)
        self.paths: dict[str, Path] = {}
        self.records: list[dict[str, Any]] = []
        self.zones: list[dict[str, Any]] = []
        self.visits: list[dict[str, Any]] = []
        self.state = self._load_state()

        settings = self.state["settings"]
        if zone_radius_m is not None:
            settings["zone_radius_m"] = self._validate_zone_radius(zone_radius_m)
        if hotel_radius_m is not None:
            settings["hotel_radius_m"] = self._validate_hotel_radius(hotel_radius_m)
        if visit_gap_minutes is not None:
            settings["visit_gap_minutes"] = self._validate_visit_gap(visit_gap_minutes)
        self.scan()

    @staticmethod
    def _validate_zone_radius(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 100 <= value <= 1000:
            raise ValueError("Promień strefy musi być liczbą całkowitą w zakresie 100–1000 m.")
        return value

    @staticmethod
    def _validate_hotel_radius(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 100 <= value <= 5000:
            raise ValueError("Promień filtra od strefy musi być liczbą całkowitą w zakresie 100–5000 m.")
        return value

    @staticmethod
    def _validate_visit_gap(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 15 <= value <= 240:
            raise ValueError("Przerwa wizyty musi wynosić 15–240 minut.")
        return value

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "schema_version": STATE_VERSION,
                "trip_id": self.trip_id,
                "source_directory": str(self.source_root),
                "settings": {
                    "zone_radius_m": DEFAULT_ZONE_RADIUS_M,
                    "hotel_radius_m": DEFAULT_HOTEL_RADIUS_M,
                    "visit_gap_minutes": DEFAULT_VISIT_GAP_MINUTES,
                    "proximity_zone_id": "",
                },
                "photos": {},
            }
        try:
            with self.state_path.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
            if not isinstance(state, dict) or state.get("schema_version") != STATE_VERSION:
                raise ValueError("nieobsługiwana wersja lokalnego stanu galerii")
            if state.get("trip_id") != self.trip_id or not isinstance(state.get("photos"), dict):
                raise ValueError("stan galerii nie pasuje do identyfikatora podróży")
            for photo_id, photo_state in state["photos"].items():
                if not isinstance(photo_id, str) or not isinstance(photo_state, dict):
                    raise ValueError("nieprawidłowy wpis zdjęcia w stanie galerii")
                if photo_state.get("decision", "undecided") not in DECISIONS:
                    raise ValueError("nieprawidłowa zapisana decyzja zdjęcia")
                note = photo_state.get("note", "")
                label = photo_state.get("zone_label", "")
                visit_label = photo_state.get("visit_label", "")
                if not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH:
                    raise ValueError("nieprawidłowa zapisana notatka")
                if not isinstance(label, str) or len(label) > MAX_ZONE_LABEL_LENGTH:
                    raise ValueError("nieprawidłowa zapisana etykieta strefy")
                if not isinstance(visit_label, str) or len(visit_label) > MAX_ZONE_LABEL_LENGTH:
                    raise ValueError("nieprawidłowa zapisana etykieta bloku bez GPS")
            settings = state.get("settings")
            if not isinstance(settings, dict):
                raise ValueError("brak ustawień w stanie galerii")
            settings["zone_radius_m"] = self._validate_zone_radius(settings.get("zone_radius_m", DEFAULT_ZONE_RADIUS_M))
            settings["hotel_radius_m"] = self._validate_hotel_radius(settings.get("hotel_radius_m", DEFAULT_HOTEL_RADIUS_M))
            settings["visit_gap_minutes"] = self._validate_visit_gap(settings.get("visit_gap_minutes", DEFAULT_VISIT_GAP_MINUTES))
            settings.setdefault("proximity_zone_id", "")
            if not isinstance(settings["proximity_zone_id"], str):
                raise ValueError("nieprawidłowa zapisana strefa filtra")
            state["source_directory"] = str(self.source_root)
            return state
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError(f"Nie można bezpiecznie odczytać lokalnego stanu galerii {self.state_path.name}: {exc}. Plik nie został nadpisany.") from exc

    def _save_state(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".gallery_state.", suffix=".tmp", dir=self.state_dir)
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(self.state, handle, ensure_ascii=False, indent=2, allow_nan=False)
                handle.write("\n")
            os.replace(temporary_path, self.state_path)
        finally:
            temporary_path.unlink(missing_ok=True)

    def scan(self) -> None:
        errors: list[dict[str, str]] = []
        paths = core._discover_images(self.source_root, errors)
        if errors:
            details = "; ".join(f"{item['relative_path']}: {item['error']}" for item in errors[:5])
            raise OSError(f"Przerwano niekompletny skan galerii ({len(errors)} błędów): {details}. Stan nie został nadpisany.")

        old_photos = self.state["photos"]
        for previous in old_photos.values():
            if isinstance(previous, dict):
                previous["current"] = False
        current_records: list[dict[str, Any]] = []
        self.paths = {}
        heif_ready, heif_note = core._enable_heif()

        for path in paths:
            try:
                stat = path.stat()
            except OSError as exc:
                raise OSError(f"Nie można bezpiecznie sprawdzić pliku {path.name}: {type(exc).__name__}: {exc}. Stan nie został nadpisany.") from exc
            relative_path = path.relative_to(self.source_root).as_posix()
            photo_id = _photo_id(relative_path, int(stat.st_size), int(stat.st_mtime_ns))
            record = core._inspect_photo(path, self.source_root, heif_ready, heif_note)
            # Keep only the user-owned state when refreshing machine-derived EXIF.
            previous_state = old_photos.get(photo_id, {})
            record.update({
                "photo_id": photo_id,
                "current": True,
                "decision": previous_state.get("decision", "undecided"),
                "note": previous_state.get("note", ""),
                "zone_label": previous_state.get("zone_label", ""),
                "visit_label": previous_state.get("visit_label", ""),
            })
            capture_dt = _capture_datetime(record)
            record["capture_day"] = capture_dt.date().isoformat() if capture_dt else None
            record["capture_sort"] = capture_dt.isoformat(sep=" ") if capture_dt else None
            record["zone_id"] = None
            record["visit_id"] = None
            current_records.append(record)
            self.paths[photo_id] = path
            old_photos[photo_id] = record

        self.records = current_records
        settings = self.state["settings"]
        self._rebuild(settings["zone_radius_m"], settings["visit_gap_minutes"])
        self.state["source_directory"] = str(self.source_root)
        self._save_state()

    def _rebuild(self, zone_radius_m: int, visit_gap_minutes: int) -> None:
        self.zones = cluster_zones(self.records, zone_radius_m)
        self.visits = build_visits(self.records, visit_gap_minutes)
        visit_ids_by_zone: dict[str, set[str]] = defaultdict(set)
        days_by_zone: dict[str, set[str]] = defaultdict(set)
        for record in self.records:
            zone_id = record.get("zone_id")
            if zone_id:
                if record.get("visit_id"):
                    visit_ids_by_zone[zone_id].add(record["visit_id"])
                if record.get("capture_day"):
                    days_by_zone[zone_id].add(record["capture_day"])
        for zone in self.zones:
            zone["visit_count"] = len(visit_ids_by_zone[zone["zone_id"]])
            zone["day_count"] = len(days_by_zone[zone["zone_id"]])
            if zone["day_count"] >= 2 or zone["visit_count"] >= 2:
                zone["suggestion"] = "Powracająca strefa — możliwa baza (sprawdź i nazwij ręcznie)"

    def update_photo(self, photo_id: str, *, decision: str | None = None, note: str | None = None) -> None:
        record = next((item for item in self.records if item["photo_id"] == photo_id), None)
        if record is None:
            raise KeyError("Nie znaleziono aktywnego zdjęcia.")
        if decision is not None:
            if decision not in DECISIONS:
                raise ValueError("Decyzja musi mieć wartość: undecided, keep, maybe lub reject.")
            record["decision"] = decision
        if note is not None:
            if not isinstance(note, str) or len(note) > MAX_NOTE_LENGTH:
                raise ValueError(f"Notatka może mieć maksymalnie {MAX_NOTE_LENGTH} znaków.")
            record["note"] = note
        self._save_state()

    def set_zone_label(self, zone_id: str, label: str) -> None:
        if not isinstance(label, str) or len(label) > MAX_ZONE_LABEL_LENGTH:
            raise ValueError(f"Etykieta może mieć maksymalnie {MAX_ZONE_LABEL_LENGTH} znaków.")
        zone = next((item for item in self.zones if item["zone_id"] == zone_id), None)
        if zone is None:
            raise KeyError("Nie znaleziono aktywnej strefy.")
        normalized_label = label.strip()
        for record in self.records:
            if record.get("zone_id") == zone_id:
                record["zone_label"] = normalized_label
                record["zone_label_conflict"] = []
        # The API returns payload() immediately after saving. Update this cached
        # aggregate too, or the UI redraws the just-saved label as an empty field.
        zone["label"] = normalized_label
        zone["label_conflict"] = []
        self._save_state()

    def set_visit_label(self, visit_id: str, label: str) -> None:
        """Apply one manual label to every photo in a GPS-unlocated time block."""
        if not isinstance(label, str) or len(label) > MAX_ZONE_LABEL_LENGTH:
            raise ValueError(f"Etykieta może mieć maksymalnie {MAX_ZONE_LABEL_LENGTH} znaków.")
        visit = next((item for item in self.visits if item["visit_id"] == visit_id), None)
        if visit is None:
            raise KeyError("Nie znaleziono aktywnego bloku zdjęć.")
        if visit.get("zone_id") is not None:
            raise ValueError("Etykiety bloków ręcznych są dostępne tylko dla zdjęć bez poprawnego GPS.")

        normalized_label = label.strip()
        records_by_id = {record["photo_id"]: record for record in self.records}
        members = [records_by_id[photo_id] for photo_id in visit["photo_ids"] if photo_id in records_by_id]
        if not members:
            raise KeyError("Nie znaleziono zdjęć w wybranym bloku.")
        for record in members:
            record["visit_label"] = normalized_label
            record["visit_label_conflict"] = []
        visit["label"] = normalized_label
        visit["label_conflict"] = []
        self._save_state()

    def update_settings(
        self,
        *,
        zone_radius_m: int | None = None,
        hotel_radius_m: int | None = None,
        visit_gap_minutes: int | None = None,
        proximity_zone_id: str | None = None,
    ) -> None:
        settings = self.state["settings"]
        if zone_radius_m is not None:
            settings["zone_radius_m"] = self._validate_zone_radius(zone_radius_m)
        if hotel_radius_m is not None:
            settings["hotel_radius_m"] = self._validate_hotel_radius(hotel_radius_m)
        if visit_gap_minutes is not None:
            settings["visit_gap_minutes"] = self._validate_visit_gap(visit_gap_minutes)
        if proximity_zone_id is not None:
            if proximity_zone_id and not any(zone["zone_id"] == proximity_zone_id for zone in self.zones):
                raise ValueError("Wybrana strefa filtra już nie istnieje.")
            settings["proximity_zone_id"] = proximity_zone_id
        self._rebuild(settings["zone_radius_m"], settings["visit_gap_minutes"])
        if settings.get("proximity_zone_id") and not any(zone["zone_id"] == settings["proximity_zone_id"] for zone in self.zones):
            settings["proximity_zone_id"] = ""
        self._save_state()

    def make_thumbnail(self, photo_id: str) -> Path:
        source = self.paths.get(photo_id)
        if source is None:
            raise KeyError("Nie znaleziono aktywnego zdjęcia.")
        self.thumbnail_dir.mkdir(parents=True, exist_ok=True)
        target = self.thumbnail_dir / f"{photo_id}.jpg"
        if target.is_file():
            return target
        with Image.open(source) as original:
            preview = ImageOps.exif_transpose(original)
            preview.thumbnail((480, 360), Image.Resampling.LANCZOS)
            clean_preview = preview.convert("RGB")
            clean_preview.info.clear()
            descriptor, temporary_name = tempfile.mkstemp(prefix=f".{photo_id}.", suffix=".tmp", dir=self.thumbnail_dir)
            os.close(descriptor)
            temporary_path = Path(temporary_name)
            try:
                clean_preview.save(temporary_path, format="JPEG", quality=82, optimize=True, exif=b"")
                os.replace(temporary_path, target)
            finally:
                clean_preview.close()
                temporary_path.unlink(missing_ok=True)
        return target

    def payload(self) -> dict[str, Any]:
        photos: list[dict[str, Any]] = []
        proximity_id = self.state["settings"].get("proximity_zone_id", "")
        proximity_zone = next((zone for zone in self.zones if zone["zone_id"] == proximity_id), None)
        for record in self.records:
            point = _coordinate(record)
            distance_to_filter_zone = None
            if point is not None and proximity_zone is not None:
                distance_to_filter_zone = haversine_m(
                    point[0], point[1], proximity_zone["center_lat"], proximity_zone["center_lon"]
                )
            photos.append({
                "photo_id": record["photo_id"],
                "relative_path": record["relative_path"],
                "file_name": record["file_name"],
                "extension": record["extension"],
                "file_size_bytes": record["file_size_bytes"],
                "dimensions": record["dimensions"],
                "orientation": record["orientation"],
                "date": record["exif_datetime"].get("value"),
                "date_source": record["exif_datetime"].get("source"),
                "timezone": record["exif_datetime"].get("timezone"),
                "capture_day": record.get("capture_day"),
                "capture_sort": record.get("capture_sort"),
                "gps": record["gps"],
                "distance_to_filter_zone_m": distance_to_filter_zone,
                "missing_metadata": record["missing_metadata"],
                "read_status": record["read_status"],
                "read_error": record["read_error"],
                "decision": record["decision"],
                "note": record["note"],
                "zone_id": record.get("zone_id"),
                "zone_label": record.get("zone_label", ""),
                "zone_label_conflict": record.get("zone_label_conflict", []),
                "visit_id": record.get("visit_id"),
            })
        gps_count = sum(_coordinate(record) is not None for record in self.records)
        return {
            "trip_id": self.trip_id,
            "summary": {
                "photo_count": len(self.records),
                "gps_count": gps_count,
                "missing_gps_count": len(self.records) - gps_count,
                "day_count": len({record["capture_day"] for record in self.records if record.get("capture_day")}),
                "zone_count": len(self.zones),
                "visit_count": len(self.visits),
            },
            "settings": dict(self.state["settings"]),
            "zones": self.zones,
            "visits": self.visits,
            "photos": photos,
        }
