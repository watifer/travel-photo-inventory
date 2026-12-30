"""GeocodeCache isolation, self-healing of desynchronised stops, and read-path robustness (Oman-800 scene 25).

Offline only: the resolver runs with live=False and the name translator is a fake.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

from photo_inventory import locations as L

OMAN = (23.1234, 58.5678)  # synthetic
ARABIC = "صخرة تسونادي"
LATIN = "Tsunade Rock"
PID = "pid-tsunade"


def iso(seconds: float) -> str:
    base = datetime(2026, 5, 1, 8, 0, 0).timestamp()
    return datetime.fromtimestamp(base + seconds).isoformat(timespec="seconds")


def _candidate(label, original=None, *, place_id=PID, distance=20, reviews=300):
    return {
        "place_id": place_id,
        "original_name": original if original is not None else label,
        "place_label": label,
        "category": "natural_feature",
        "distance_m": distance,
        "rating": 4.6,
        "user_rating_count": reviews,
        "primary_type": "natural_feature",
    }


def _poisoned_entry():
    """What a previously translated, saved geocode entry looks like: the candidate is already Latin."""
    return {
        "source": "google",
        "google_checked": True,
        "place_label": ARABIC,
        "category": "natural_feature",
        "region": "Oman",
        "country": "Oman",
        "candidates": [_candidate(LATIN, ARABIC)],
    }


def _poisoned_stop(**extra):
    """A saved stop whose own place_label stayed Arabic while its candidate was translated."""
    stop = {
        "lat": OMAN[0], "lon": OMAN[1], "items": ["photo.jpg"],
        "place_label": ARABIC, "category": "natural_feature", "region": "Oman", "country": "Oman",
        "source": "google", "candidates": [_candidate(LATIN, ARABIC)],
        "place_id": PID, "rating": 4.6, "user_rating_count": 300, "primary_type": "natural_feature",
    }
    stop.update(extra)
    return stop


def _document(stops, **extra):
    return {"version": L.SCHEMA_VERSION, "enabled": True, "stops": stops, "in_transit": [],
            "items_without_gps": [], "item_overrides": {}, **extra}


class GeocodeCacheIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.geo_path = self.root / "geocode_cache.json"
        self.cache = L.GeocodeCache(self.geo_path)
        self.cache.put(L.cache_key(*OMAN), _poisoned_entry())

    def test_translating_a_built_project_never_mutates_the_geocode_cache(self):
        resolver = L.PlaceResolver(self.cache, live=False)
        translator = Mock(return_value=[LATIN])
        items = [L.MediaItem("photo.jpg", "photo", iso(0), OMAN)]
        names = L.PlaceNameCache(self.root / "names.json")
        # Start from the Arabic original, as a fresh Google answer would be, to force a real translation.
        self.cache.entries[L.cache_key(*OMAN)]["candidates"] = [_candidate(ARABIC)]
        document = L.build_project_locations(items, resolver=resolver, name_cache=names,
                                             name_translator=translator, now="2026-05-01T08:00:00")
        translator.assert_called_once()
        self.assertEqual(document["stops"][0]["candidates"][0]["place_label"], LATIN)
        self.cache.save()

        saved = json.loads(self.geo_path.read_text(encoding="utf-8"))
        saved_candidate = saved["entries"][L.cache_key(*OMAN)]["candidates"][0]
        self.assertEqual(saved_candidate["place_label"], ARABIC)
        self.assertEqual(saved_candidate["original_name"], ARABIC)

    def test_resolver_returns_copies_not_the_cache_entry(self):
        resolver = L.PlaceResolver(self.cache, live=False)
        place = resolver.place_for(*OMAN)
        place["candidates"][0]["place_label"] = "changed by a caller"
        place["candidates"].append(_candidate("extra"))
        self.assertEqual(self.cache.entries[L.cache_key(*OMAN)]["candidates"][0]["place_label"], LATIN)
        self.assertEqual(len(self.cache.entries[L.cache_key(*OMAN)]["candidates"]), 1)

    def test_get_returns_a_deep_copy(self):
        entry = self.cache.get(L.cache_key(*OMAN))
        entry["candidates"][0]["place_label"] = "changed"
        self.assertEqual(self.cache.entries[L.cache_key(*OMAN)]["candidates"][0]["place_label"], LATIN)


class SelfHealingStopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.names = L.PlaceNameCache(Path(self.temp.name) / "names.json")

    def test_desynchronised_stop_is_resynced_once(self):
        stops = [_poisoned_stop()]
        self.assertEqual(L.apply_name_translations(stops, self.names), 1)
        self.assertEqual(stops[0]["place_label"], LATIN)
        self.assertEqual(stops[0]["category"], "natural_feature")
        self.assertEqual(stops[0]["place_id"], PID)
        self.assertEqual(L.apply_name_translations(stops, self.names), 0)  # idempotent
        self.assertEqual(stops[0]["place_label"], LATIN)

    def test_stop_without_a_usable_candidate_keeps_its_label(self):
        stop = _poisoned_stop(candidates=[_candidate(ARABIC, ARABIC, place_id="pid-x")], place_id="pid-x")
        stops = [stop]
        self.assertEqual(L.apply_name_translations(stops, self.names), 0)
        self.assertEqual(stops[0]["place_label"], ARABIC)

    def test_manual_edits_are_never_overwritten(self):
        stops = [_poisoned_stop(custom_label="Moje miejsce", disabled=False)]
        L.apply_name_translations(stops, self.names)
        self.assertEqual(stops[0]["custom_label"], "Moje miejsce")


class ReadPathOman800Tests(unittest.TestCase):
    """Scene 25: an existing locations.json, no rescan, no translation run."""

    def _data(self, stop):
        return _document([stop])

    def test_resolve_and_ai_context_show_the_latin_candidate(self):
        data = self._data(_poisoned_stop())
        info = L.resolve_item_location(data, "photo.jpg")
        self.assertEqual(info["place_label"], LATIN)
        self.assertEqual(info["active_label"], LATIN)
        context = L.build_ai_location_context(data)
        self.assertEqual(context["by_item"]["photo.jpg"]["place"], LATIN)

    def test_stop_without_clean_candidates_gives_empty_place_and_region_only(self):
        stop = _poisoned_stop(candidates=[_candidate(ARABIC, ARABIC, place_id="pid-x")], place_id="pid-x")
        data = self._data(stop)
        info = L.resolve_item_location(data, "photo.jpg")
        self.assertEqual(info["place_label"], "")
        self.assertEqual(info["active_label"], "Oman")
        context = L.build_ai_location_context(data)
        self.assertEqual(context["by_item"]["photo.jpg"]["place"], "")
        self.assertEqual(context["by_item"]["photo.jpg"]["region"], "Oman")


class ManualEditProtectionTests(unittest.TestCase):
    def test_stop_custom_label_wins_and_is_kept(self):
        data = _document([_poisoned_stop(custom_label="Moje miejsce")])
        info = L.resolve_item_location(data, "photo.jpg")
        self.assertEqual(info["custom_label"], "Moje miejsce")
        self.assertEqual(info["active_label"], "Moje miejsce")
        self.assertEqual(data["stops"][0]["custom_label"], "Moje miejsce")

    def test_item_override_custom_label_and_disabled_are_kept(self):
        data = _document([_poisoned_stop()], item_overrides={"photo.jpg": {"custom_label": "Ręcznie"}})
        self.assertEqual(L.resolve_item_location(data, "photo.jpg")["active_label"], "Ręcznie")
        data = _document([_poisoned_stop()], item_overrides={"photo.jpg": {"disabled": True}})
        self.assertTrue(L.resolve_item_location(data, "photo.jpg")["disabled"])
        self.assertTrue(L.build_ai_location_context(data)["by_item"]["photo.jpg"]["user_disabled"])


if __name__ == "__main__":
    unittest.main()
