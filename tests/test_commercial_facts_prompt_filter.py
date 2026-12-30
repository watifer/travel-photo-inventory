"""Cached facts for commercial places reach the AI prompt only after an explicit choice; the UI still shows them.

Offline only: a temporary place_facts_cache.json, no client is created, no network.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_inventory import locations as L
from photo_inventory.ai import place_facts as PF
from photo_inventory.creator_web import CreatorApp

PROJECT_ID = "sample-trip"
PID_OLIVE = "pid-olive"
PID_AYN = "pid-ayn"


def _fact(fid, text):
    return {"id": fid, "scope": "place", "text": text, "sources": [{"title": "example.org", "uri": "https://example.org/x"}]}


def _stop(stop_id, lat, item, label, category, primary, pid):
    return {
        "stop_id": stop_id, "lat": lat, "lon": 58.5678, "items": [item],
        "place_label": label, "category": category, "region": "Ad Dakhiliyah", "country": "Oman",
        "source": "google", "place_id": pid, "rating": 4.6, "user_rating_count": 400,
        "primary_type": primary, "altitude_m": None,
        "candidates": [{
            "place_id": pid, "original_name": label, "place_label": label, "category": category,
            "distance_m": 10, "rating": 4.6, "user_rating_count": 400, "primary_type": primary,
        }],
    }


class CommercialFactsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "photos" / "day").mkdir(parents=True)
        self.app = CreatorApp(self.root)
        self.project = self.app.project_root / PROJECT_ID
        (self.project / "previews").mkdir(parents=True)
        self.photos = {"olive.jpg": "000000000001", "ayn.jpg": "000000000002"}
        for pid in self.photos.values():
            Image.new("RGB", (50, 30), (20, 90, 120)).save(self.project / "previews" / f"{pid}.jpg")
        (self.project / "manifest.json").write_text(json.dumps({
            "project_id": PROJECT_ID, "source_root": str(self.root / "photos"),
            "photos": [{"photo_id": pid, "relative_path": name, "preview_path": f"previews/{pid}.jpg",
                        "taken_at": None} for name, pid in self.photos.items()],
        }), encoding="utf-8")
        (self.project / "moments.json").write_text(json.dumps({"episodes": [
            {"moment_id": "m1", "photo_ids": list(self.photos.values()), "alternatives": {}}]}), encoding="utf-8")
        self.app._save_state(self.project, {"title": "Wyjazd", "story_style": "documentary"})
        L.save_project_locations(self.project, {
            "version": L.SCHEMA_VERSION, "enabled": True, "in_transit": [], "items_without_gps": [],
            "item_overrides": {}, "stops": [
                _stop("s-olive", 23.1234, "olive.jpg", "Olive Restaurant", "Restauracja", "italian_restaurant", PID_OLIVE),
                _stop("s-ayn", 23.2000, "ayn.jpg", "Ayn Hashir", "Atrakcja turystyczna", "tourist_attraction", PID_AYN),
            ],
        })
        cache = PF.PlaceFactsCache(self.app._place_facts_path())
        today = datetime.now(timezone.utc).date().isoformat()
        cache.put(PF.fact_key({"place_id": PID_OLIVE}), {
            "status": "ok", "fetched_at": today,
            "facts": [_fact("f1", "Restauracja tłoczy oliwę z własnego gaju."), _fact("f2", "Menu zmienia się co sezon.")],
        })
        cache.put(PF.fact_key({"place_id": PID_AYN}), {
            "status": "ok", "fetched_at": today, "facts": [_fact("f1", "Ayn Hashir to źródło w górach.")],
        })
        cache.save()
        self.document = L.load_project_locations(self.project)
        # The AI path must never reach the network: the client factory raises if anything calls it.
        network = patch("photo_inventory.ai.client.create_client", side_effect=AssertionError("no network"))
        network.start()
        self.addCleanup(network.stop)

    def _set_choice(self, name, fact_id):
        L.save_project_locations(self.project, {**self.document, "item_overrides": {
            name: {"custom_label": "", "disabled": False, "selected_fact_id": fact_id}}})
        self.document = L.load_project_locations(self.project)

    def _context(self, **kwargs):
        return self.app._ai_location_context(self.project, **kwargs)

    def test_commercial_without_choice_sends_no_cached_fact_but_keeps_the_place(self):
        context = self._context(facts=True)
        olive = context["by_item"]["olive.jpg"]
        self.assertNotIn("facts", olive)
        self.assertEqual(olive["place"], "Olive Restaurant")
        self.assertTrue(olive["commercial"])
        self.assertIsNone(olive["selected_fact_id"])
        self.assertIn("Olive Restaurant", json.dumps(context, ensure_ascii=False))

    def test_commercial_without_choice_still_shows_facts_on_the_card(self):
        view = self.app._location_item_view(self.document, "olive.jpg")
        self.assertEqual(view["fact_status"], "ok")
        self.assertTrue(view["is_commercial"])
        self.assertEqual([fact["id"] for fact in view["facts"]], ["f1", "f2"])
        self.assertEqual(view["fact_sources"], ["example.org"])

    def test_commercial_with_explicit_choice_passes_the_chosen_fact(self):
        self._set_choice("olive.jpg", "f1")
        olive = self._context(facts=True)["by_item"]["olive.jpg"]
        self.assertEqual(olive["selected_fact_id"], "f1")
        self.assertIn("f1", [fact["id"] for fact in olive["facts"]])
        self.assertTrue(olive["facts"])

    def test_explicit_none_is_a_refusal_and_sends_no_fact(self):
        self._set_choice("olive.jpg", "none")
        olive = self._context(facts=True)["by_item"]["olive.jpg"]
        self.assertNotIn("facts", olive)
        self.assertEqual(olive["selected_fact_id"], "none")

    def test_non_commercial_without_choice_keeps_the_cached_facts(self):
        ayn = self._context(facts=True)["by_item"]["ayn.jpg"]
        self.assertFalse(ayn["commercial"])
        self.assertEqual([fact["id"] for fact in ayn["facts"]], ["f1"])

    def test_switch_off_and_chosen_fact_send_only_that_fact(self):
        self._set_choice("olive.jpg", "f2")
        olive = self._context(facts=False, auto_place_facts=False)["by_item"]["olive.jpg"]
        self.assertEqual([fact["id"] for fact in olive["facts"]], ["f2"])

    def test_switch_on_still_sends_all_cached_facts_for_non_commercial(self):
        ayn = self._context(facts=True, auto_place_facts=True)["by_item"]["ayn.jpg"]
        self.assertEqual([fact["id"] for fact in ayn["facts"]], ["f1"])


if __name__ == "__main__":
    unittest.main()
