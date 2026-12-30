"""Per-project switch for the automatic place-facts batch (documentary style).

Offline only: the batch, the Gemini client and the storyboard run are all stubbed; nothing touches the network.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from photo_inventory import locations as L
from photo_inventory.ai import place_facts as PF
from photo_inventory.creator_web import CreatorApp

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ID = "sample-trip"
PID_A = "pid-jebel"
PID_B = "pid-fort"


def _candidate(pid, label, category="viewpoint"):
    return {
        "place_id": pid, "original_name": label, "place_label": label, "category": category,
        "distance_m": 15, "rating": 4.7, "user_rating_count": 300, "primary_type": "tourist_attraction",
    }


def _stop(stop_id, lat, pid, label, item, altitude):
    return {
        "stop_id": stop_id, "lat": lat, "lon": 58.5678, "items": [item],
        "place_label": label, "category": "viewpoint", "region": "Ad Dakhiliyah", "country": "Oman",
        "source": "google", "place_id": pid, "rating": 4.7, "user_rating_count": 300,
        "primary_type": "tourist_attraction", "altitude_m": altitude,
        "candidates": [_candidate(pid, label)],
    }


def _fact(fid, text):
    return {"id": fid, "scope": "place", "text": text, "sources": []}


class _AppBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "photos" / "day").mkdir(parents=True)
        self.app = CreatorApp(self.root)
        self.project = self.app.project_root / PROJECT_ID
        (self.project / "previews").mkdir(parents=True)
        self.photos = {"a.jpg": "000000000001", "b.jpg": "000000000002"}
        for name, pid in self.photos.items():
            Image.new("RGB", (50, 30), (20, 90, 120)).save(self.project / "previews" / f"{pid}.jpg")
        self._write("manifest.json", {
            "project_id": PROJECT_ID, "source_root": str(self.root / "photos"),
            "photos": [{"photo_id": pid, "relative_path": name, "preview_path": f"previews/{pid}.jpg",
                        "taken_at": None} for name, pid in self.photos.items()],
        })
        self._write("moments.json", {"episodes": [{"moment_id": "m1", "photo_ids": list(self.photos.values()),
                                                   "alternatives": {}}]})
        self.app._save_state(self.project, {"title": "Wyjazd", "notes": "Byliśmy w górach.",
                                            "story_style": "documentary"})
        self.app.save_storyboard(PROJECT_ID, {"title": "Wyjazd", "scenes": [
            {"photo_id": self.photos["a.jpg"], "caption": "Początek", "duration_s": 5},
        ]})
        self._save_locations(item_overrides={})
        self.facts_path = self.app._place_facts_path()

    def _write(self, name, value):
        (self.project / name).write_text(json.dumps(value), encoding="utf-8")

    def _save_locations(self, *, item_overrides):
        stops = [
            _stop("s-a", 23.1234, PID_A, "Jebel Viewpoint", "a.jpg", 900),
            _stop("s-b", 23.2000, PID_B, "Old Fort", "b.jpg", 400),
        ]
        document = {"version": L.SCHEMA_VERSION, "enabled": True, "stops": stops, "in_transit": [],
                    "items_without_gps": [], "item_overrides": item_overrides}
        L.save_project_locations(self.project, document)

    def _put_facts(self, pid, facts):
        cache = PF.PlaceFactsCache(self.facts_path)
        cache.put(PF.fact_key({"place_id": pid}), {
            "status": "ok", "fetched_at": datetime.now(timezone.utc).date().isoformat(), "facts": facts,
        })
        cache.save()

    def _run_storyboard(self, payload):
        """Run the real storyboard job with the batch and the storyboard run stubbed."""
        config = SimpleNamespace(model="test-model")
        with patch("photo_inventory.ai.config.load_ai_config", return_value=config), \
                patch("photo_inventory.creator_web.load_api_key", return_value=None), \
                patch("photo_inventory.ai.place_facts.prepare_place_facts") as prepare, \
                patch("photo_inventory.ai.pipeline.run_describe", return_value={"completed_count": 0}), \
                patch("photo_inventory.ai.pipeline.run_storyboard", return_value={"scene_count": 1}) as storyboard:
            job_id = self.app.start_ai_job(PROJECT_ID, "storyboard", payload)
            deadline = time.monotonic() + 4
            job = self.app.job(job_id)
            while job["status"] not in {"done", "error"} and time.monotonic() < deadline:
                time.sleep(0.01)
                job = self.app.job(job_id)
        self.assertEqual(job["status"], "done", job.get("message"))
        context = storyboard.call_args.kwargs["location_context"] if storyboard.called else None
        return prepare, context


class DefaultAndPersistenceTests(_AppBase):
    def test_missing_key_means_true_and_false_survives_a_reload(self):
        self.assertIs(self.app._state(self.project)["auto_place_facts"], True)
        saved = self.app.save_project_state(PROJECT_ID, {"auto_place_facts": False})
        self.assertIs(saved["auto_place_facts"], False)
        reloaded = CreatorApp(self.root)
        self.assertIs(reloaded._state(reloaded.project_root / PROJECT_ID)["auto_place_facts"], False)

    def test_existing_state_without_the_key_reads_as_true(self):
        path = self.project / "creator_state.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["state"].pop("auto_place_facts", None)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertIs(self.app._state(self.project)["auto_place_facts"], True)

    def test_non_boolean_payload_value_is_rejected_by_the_clean_state(self):
        from photo_inventory.creator_web import _clean_state
        with self.assertRaises(ValueError):
            _clean_state({"auto_place_facts": "no"}, voice_ids=None)


class DocumentaryBatchTests(_AppBase):
    def test_off_skips_the_batch_but_keeps_gps_names_and_altitude(self):
        self.app.save_project_state(PROJECT_ID, {"auto_place_facts": False})
        prepare, context = self._run_storyboard({"story_style": "documentary"})
        prepare.assert_not_called()
        item = context["by_item"]["a.jpg"]
        self.assertEqual(item["place"], "Jebel Viewpoint")
        self.assertEqual(item["altitude_m"], 900)
        self.assertEqual(item["region"], "Ad Dakhiliyah")

    def test_off_does_not_leak_cached_facts_without_a_chosen_fact(self):
        self.app.save_project_state(PROJECT_ID, {"auto_place_facts": False})
        self._put_facts(PID_A, [_fact("f1", "Fort na szczycie ma tablicę z 1998 roku.")])
        self._put_facts(PID_B, [_fact("f1", "Forteca ma trzy baszty."), _fact("f2", "Mur ma dwie bramy.")])
        self._save_locations(item_overrides={"b.jpg": {"custom_label": "", "disabled": False,
                                                       "selected_fact_id": "f2"}})
        _prepare, context = self._run_storyboard({"story_style": "documentary"})
        self.assertNotIn("facts", context["by_item"]["a.jpg"])
        self.assertEqual(context["by_item"]["b.jpg"]["facts"], [{"id": "f2", "scope": "place",
                                                                  "text": "Mur ma dwie bramy."}])
        self.assertEqual(context["by_item"]["b.jpg"]["selected_fact_id"], "f2")

    def test_on_keeps_the_batch_and_the_cached_facts(self):
        self.app.save_project_state(PROJECT_ID, {"auto_place_facts": True})
        self._put_facts(PID_A, [_fact("f1", "Fort na szczycie ma tablicę z 1998 roku.")])
        prepare, context = self._run_storyboard({"story_style": "documentary"})
        prepare.assert_called_once()
        self.assertEqual(context["by_item"]["a.jpg"]["facts"][0]["id"], "f1")

    def test_request_payload_overrides_the_saved_choice(self):
        self.app.save_project_state(PROJECT_ID, {"auto_place_facts": True})
        prepare, _context = self._run_storyboard({"story_style": "documentary", "auto_place_facts": False})
        prepare.assert_not_called()


class ManualSearchTests(_AppBase):
    def test_manual_search_from_cache_is_not_blocked_by_the_switch(self):
        self.app.save_project_state(PROJECT_ID, {"auto_place_facts": False})
        self._put_facts(PID_A, [_fact("f1", "Fort na szczycie ma tablicę z 1998 roku.")])
        with patch("photo_inventory.ai.client.create_client") as client:
            answer = self.app.search_location_facts(PROJECT_ID, {"photo_id": self.photos["a.jpg"]})
        client.assert_not_called()
        self.assertEqual(answer["status"], "ok")
        self.assertTrue(answer["from_cache"])
        self.assertEqual(answer["facts"][0]["id"], "f1")

    def test_manual_search_with_force_calls_the_single_search_while_switched_off(self):
        self.app.save_project_state(PROJECT_ID, {"auto_place_facts": False})
        fresh = {"status": "ok", "fetched_at": datetime.now(timezone.utc).date().isoformat(),
                 "facts": [_fact("f1", "Fort ma trzy baszty.")]}
        with patch("photo_inventory.creator_web.load_api_key", return_value="test-key"), \
                patch("photo_inventory.ai.config.load_ai_config", return_value=SimpleNamespace(model="m")), \
                patch("photo_inventory.ai.client.create_client", return_value=Mock()), \
                patch("photo_inventory.ai.place_facts.fetch_single_place_facts", return_value=fresh) as fetch:
            answer = self.app.search_location_facts(PROJECT_ID, {"photo_id": self.photos["a.jpg"], "force": True})
        fetch.assert_called_once()
        self.assertEqual(answer["status"], "ok")
        self.assertEqual(answer["facts"][0]["id"], "f1")


class TemplateTests(unittest.TestCase):
    def setUp(self):
        self.html = (ROOT / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")

    def test_control_label_and_help_text_are_present(self):
        self.assertIn("Automatycznie wyszukuj ciekawostki o miejscach", self.html)
        self.assertIn("ikoną 🔍 na wybranych scenach", self.html)

    def test_checkbox_is_bound_to_the_saved_state_field(self):
        self.assertIn('id="autoPlaceFacts"', self.html)
        self.assertRegex(self.html, r'\bauto_place_facts:\s*\$\("autoPlaceFacts"\)\.checked')
        self.assertRegex(self.html, r's\.auto_place_facts\s*!==\s*false')
        self.assertRegex(self.html, r'project\.state\?\.auto_place_facts\s*!==\s*false')

    def test_control_sits_inside_step2_not_step1(self):
        step2 = self.html.index('<section id="step2">')
        step3 = self.html.index('<section id="step3"')
        field = self.html.index('id="autoPlaceFactsField"')
        self.assertLess(step2, field)
        self.assertLess(field, step3)
        # next to the video option, which lives in step 2
        self.assertLess(self.html.index('id="aiVideoOptionField"'), field)

    def test_control_is_hidden_outside_documentary_with_gps(self):
        self.assertIn('id="autoPlaceFactsField"', self.html)
        self.assertRegex(self.html, r'function refreshAutoPlaceFactsOption\(\)')
        self.assertRegex(self.html, r'documentary\s*=\s*\$\("storyStyle"\)\.value\s*===\s*"documentary"')


if __name__ == "__main__":
    unittest.main()
