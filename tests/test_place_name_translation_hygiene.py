"""Place-name translation: independent of the curiosity setting, junk sieve before Gemini, two micro-bugs.

Offline only: the translator is always a fake, no network and no real Gemini client.
"""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from photo_inventory import locations as _locations
from photo_inventory.ai import place_names
from photo_inventory.creator_web import CreatorApp


def _candidate(place_id, original, *, label=None, rating=4.6, reviews=120, primary="restaurant", **extra):
    base = {
        "place_id": place_id,
        "original_name": original,
        "place_label": label if label is not None else original,
        "rating": rating,
        "user_rating_count": reviews,
        "primary_type": primary,
        "distance_m": 40,
        "category": "food",
    }
    base.update(extra)
    return base


def _stop(stop_id, candidates):
    top = candidates[0]
    return {
        "stop_id": stop_id,
        "place_label": top["place_label"],
        "category": top["category"],
        "candidates": candidates,
    }


class SieveTests(unittest.TestCase):
    """translate_stop_names: what may reach the translator."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cache = _locations.PlaceNameCache(Path(self.temp.name) / "cache.json")

    def tearDown(self):
        self.temp.cleanup()

    def _run(self, stops, translator, **kwargs):
        return _locations.translate_stop_names(stops, self.cache, translator, **kwargs)

    def test_infrastructure_and_junk_are_never_sent(self):
        stops = [
            _stop("s1", [_candidate("p-infra", "محطة كهرباء substation", primary="establishment")]),
            _stop("s2", [_candidate("p-junk", "عمارة تجارية", primary="manufacturer")]),
            _stop("s3", [_candidate("p-agency", "مكتب سياحة", primary="travel_agency")]),
        ]
        translator = Mock(return_value=[])
        self.assertEqual(self._run(stops, translator, high_rated_only=False), 0)
        translator.assert_not_called()

    def test_bilingual_name_with_usable_latin_part_is_not_sent(self):
        stops = [_stop("s1", [_candidate("p-bi", "عين حاشر / Ayn Hashir")])]
        translator = Mock(return_value=["unused"])
        self.assertEqual(self._run(stops, translator, high_rated_only=False), 0)
        translator.assert_not_called()

    def test_pure_non_latin_name_with_few_reviews_reaches_translator_and_cache(self):
        custom = "Moja nazwa"
        stops = [_stop("s1", [_candidate("p-ar", "عين حاشر", reviews=12, custom_label=custom)])]
        translator = Mock(return_value=["Ayn Hashir"])
        changed = self._run(stops, translator, high_rated_only=False)
        translator.assert_called_once_with(["عين حاشر"])
        self.assertEqual(changed, 1)
        self.assertEqual(self.cache.get("p-ar", "عين حاشر"), "Ayn Hashir")
        candidate = stops[0]["candidates"][0]
        self.assertEqual(candidate["place_label"], "Ayn Hashir")
        self.assertEqual(candidate["custom_label"], custom)

    def test_high_rated_only_gate_is_still_applied(self):
        stops = [_stop("s1", [_candidate("p-ar", "عين حاشر", reviews=12)])]
        translator = Mock(return_value=["Ayn Hashir"])
        self._run(stops, translator, high_rated_only=True)
        translator.assert_not_called()


class _FakeAppBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "photos" / "day").mkdir(parents=True)
        Image.new("RGB", (60, 40), (80, 120, 160)).save(self.root / "photos" / "day" / "0.jpg")
        self.app = CreatorApp(self.root)
        self.project_id = "sample-trip"
        self.project = self.app.project_root / self.project_id
        (self.project / "previews").mkdir(parents=True)
        self.photo_id = "000000000001"
        Image.new("RGB", (50, 30), (10, 90, 120)).save(self.project / "previews" / f"{self.photo_id}.jpg")
        self._write("manifest.json", {
            "project_id": self.project_id,
            "source_root": str(self.root / "photos"),
            "photos": [{"photo_id": self.photo_id, "relative_path": "day/0.jpg",
                        "preview_path": f"previews/{self.photo_id}.jpg", "taken_at": None}],
        })
        self._write("moments.json", {"episodes": [{"moment_id": "m1", "photo_ids": [self.photo_id],
                                                   "alternatives": {}}]})
        self.app._save_state(self.project, {"title": "Wyjazd", "notes": "Byliśmy w górach."})
        self.app.save_storyboard(self.project_id, {"title": "Wyjazd", "scenes": [
            {"photo_id": self.photo_id, "caption": "Początek", "duration_s": 5},
        ]})
        self.stop_custom = "Moje miejsce"
        self._save_locations(
            [_stop("s1", [_candidate("p-ar", "عين حاشر", reviews=120, custom_label=self.stop_custom)])],
            item_overrides={"photo-x": {"title": "Ręczny tytuł"}},
        )

    def tearDown(self):
        self.temp.cleanup()

    def _write(self, name, value):
        (self.project / name).write_text(json.dumps(value), encoding="utf-8")

    def _save_locations(self, stops, **extra):
        document = {"version": _locations.SCHEMA_VERSION, "stops": stops, **extra}
        _locations.save_project_locations(self.project, document)

    def _saved(self):
        return _locations.load_project_locations(self.project)

    def _translator_patch(self, translator):
        """Real cache in the temporary data root; only the key lookup and the Gemini translator are faked."""
        return (
            patch("photo_inventory.creator_web.load_api_key", return_value="test-key"),
            patch("photo_inventory.ai.config.load_ai_config", return_value=SimpleNamespace(model="test-model")),
            patch("photo_inventory.ai.place_names.make_name_translator", return_value=translator),
        )


class EnsureTranslatedPlaceNamesTests(_FakeAppBase):
    def test_writes_once_and_second_call_makes_no_request(self):
        translator = Mock(return_value=["Ayn Hashir"])
        key_patch, config_patch, translator_patch = self._translator_patch(translator)
        with key_patch, config_patch, translator_patch:
            self.assertTrue(self.app._ensure_translated_place_names(self.project))
            self.assertFalse(self.app._ensure_translated_place_names(self.project))
        translator.assert_called_once()
        stop = self._saved()["stops"][0]
        self.assertEqual(stop["candidates"][0]["place_label"], "Ayn Hashir")

    def test_custom_label_and_item_overrides_are_never_touched(self):
        translator = Mock(return_value=["Ayn Hashir"])
        key_patch, config_patch, translator_patch = self._translator_patch(translator)
        with key_patch, config_patch, translator_patch:
            self.app._ensure_translated_place_names(self.project)
        saved = self._saved()
        self.assertEqual(saved["stops"][0]["candidates"][0]["custom_label"], self.stop_custom)
        self.assertEqual(saved["item_overrides"], {"photo-x": {"title": "Ręczny tytuł"}})

    def test_nothing_to_translate_makes_no_request(self):
        self._save_locations([_stop("s1", [_candidate("p-lat", "Ayn Hashir")])])
        translator = Mock(return_value=[])
        key_patch, config_patch, translator_patch = self._translator_patch(translator)
        with key_patch, config_patch, translator_patch:
            self.assertFalse(self.app._ensure_translated_place_names(self.project))
        translator.assert_not_called()

    def test_without_translator_only_the_cache_is_used(self):
        key_patch, config_patch, translator_patch = self._translator_patch(None)
        with key_patch, config_patch, translator_patch:
            self.assertFalse(self.app._ensure_translated_place_names(self.project))
        self.assertEqual(self._saved()["stops"][0]["candidates"][0]["place_label"], "عين حاشر")

    def test_no_gps_or_no_locations_returns_false(self):
        translator = Mock(return_value=["Ayn Hashir"])
        key_patch, config_patch, translator_patch = self._translator_patch(translator)
        with key_patch, config_patch, translator_patch:
            self.app._save_state(self.project, {"use_gps_locations": False})
            self.assertFalse(self.app._ensure_translated_place_names(self.project))
            (self.project / _locations.LOCATIONS_FILENAME).unlink()
            self.app._save_state(self.project, {"use_gps_locations": True})
            self.assertFalse(self.app._ensure_translated_place_names(self.project))
        translator.assert_not_called()

    def test_never_raises(self):
        with patch.object(self.app, "_name_translation", side_effect=RuntimeError("boom")):
            self.assertFalse(self.app._ensure_translated_place_names(self.project))


class StoryboardTranslatesWithoutCuriosityTests(_FakeAppBase):
    def _run_storyboard(self, translator):
        key_patch, config_patch, translator_patch = self._translator_patch(translator)
        with key_patch, config_patch, translator_patch, \
                patch("photo_inventory.ai.place_facts.facts_wanted", return_value=False), \
                patch("photo_inventory.ai.place_facts.prepare_place_facts") as prepare, \
                patch("photo_inventory.ai.pipeline.run_describe", return_value={"completed_count": 1}), \
                patch("photo_inventory.ai.pipeline.run_storyboard", return_value={"scene_count": 1}) as storyboard:
            job_id = self.app.start_ai_job(self.project_id, "storyboard", {"feedback": "Krótszy tytuł."})
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                job = self.app.job(job_id)
                if job["status"] in {"done", "error"}:
                    break
                time.sleep(0.01)
        return job, prepare, storyboard

    def test_storyboard_translates_names_and_skips_curiosity_search(self):
        translator = Mock(return_value=["Ayn Hashir"])
        job, prepare, storyboard = self._run_storyboard(translator)
        self.assertEqual(job["status"], "done")
        translator.assert_called_once()
        prepare.assert_not_called()
        self.assertTrue(storyboard.called)
        self.assertEqual(self._saved()["stops"][0]["candidates"][0]["place_label"], "Ayn Hashir")


class TranslatorModelFromConfigTests(unittest.TestCase):
    def test_name_translation_uses_the_configured_model(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "photos").mkdir()
        config_path = root / "config.test.yaml"
        config_path.write_text("ai:\n  model: gemini-test-model-from-config\n", encoding="utf-8")
        app = CreatorApp(root)
        app.config_path = config_path
        seen_paths = []

        def fake_load(path):
            seen_paths.append(Path(path))
            return SimpleNamespace(model="gemini-test-model-from-config")

        with patch("photo_inventory.creator_web.load_api_key", return_value="test-key"), \
                patch("photo_inventory.ai.config.load_ai_config", side_effect=fake_load), \
                patch("photo_inventory.ai.place_names.make_name_translator", return_value=None) as make:
            app._name_translation()
        self.assertEqual(seen_paths, [config_path])
        self.assertEqual(make.call_args.args[1], "gemini-test-model-from-config")


class SystemInstructionExampleTests(unittest.TestCase):
    def test_example_is_baobab_not_tblidi(self):
        self.assertIn("Baobab", place_names.SYSTEM_INSTRUCTION)
        self.assertNotIn("Tblidi", place_names.SYSTEM_INSTRUCTION)


if __name__ == "__main__":
    unittest.main()
