"""GPS place context for the AI prompts (offline: fake clients, no network, no real keys)."""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from photo_inventory import locations as L
from photo_inventory.ai import location_rewrite as RW
from photo_inventory.ai import pipeline as P
from photo_inventory.ai.config import load_film_facts
from tests import test_project_ai as TPA
from tests.test_locations_web import GpsWebBase


def _stop(items, *, place="", category="", region="", country="", altitude=None, custom="", disabled=False):
    return {
        "stop_id": f"stop_{items[0]}", "lat": 23.1, "lon": 58.5,
        "start_time": "2026-05-01T08:00:00", "end_time": "2026-05-01T09:00:00",
        "photo_count": len(items), "video_count": 0, "items": list(items),
        "altitude_m": altitude, "place_label": place, "category": category,
        "region": region, "country": country, "candidates": [],
        "custom_label": custom, "disabled": disabled,
    }


def _doc(stops, *, enabled=True, overrides=None):
    document = {
        "version": L.SCHEMA_VERSION, "enabled": enabled, "updated_at": "2026-05-01T10:00:00",
        "provider_summary": "nominatim", "warnings": [], "stops": stops, "in_transit": [],
        "items_without_gps": [],
    }
    if overrides is not None:
        document["item_overrides"] = overrides
    return document


class BuildAiLocationContextTests(unittest.TestCase):
    def test_disabled_or_missing_document_gives_empty_context(self):
        empty = {"enabled": False, "trip_summary": "", "by_item": {}}
        self.assertEqual(L.build_ai_location_context(None), empty)
        self.assertEqual(L.build_ai_location_context(_doc([_stop(["d/a.jpg"], place="Salalah")], enabled=False)), empty)

    def test_custom_label_passes_and_brak_keeps_only_the_flag(self):
        doc = _doc(
            [_stop(["d/a.jpg", "d/b.jpg"], place="Muzeum", category="muzeum", region="Dhofar", country="Oman")],
            overrides={"d/a.jpg": {"custom_label": "Muzeum Narodowe w Maskacie"},
                       "d/b.jpg": {"disabled": True}},
        )
        context = L.build_ai_location_context(doc)
        self.assertEqual(context["by_item"]["d/a.jpg"]["place"], "Muzeum Narodowe w Maskacie")
        brak = context["by_item"]["d/b.jpg"]
        self.assertIs(brak["user_disabled"], True)
        self.assertEqual(brak["place"], "")
        self.assertNotIn("Muzeum", json.dumps(brak, ensure_ascii=False))
        self.assertNotIn("Dhofar", json.dumps(brak, ensure_ascii=False))

    def test_arabic_and_uncategorised_names_fall_back_to_latin_region_and_country(self):
        doc = _doc([
            _stop(["d/arab.jpg"], place="زهور عرش الملهم", category="park",
                  region="Dhofar, ظفار", country="Oman"),
            _stop(["d/tawi.jpg"], place="TawiAtair PSS", category="",
                  region="Dhofar", country="Oman"),
        ])
        context = L.build_ai_location_context(doc)
        arab = context["by_item"]["d/arab.jpg"]
        self.assertEqual(arab["place"], "")
        self.assertEqual(arab["region"], "Dhofar")
        self.assertEqual(arab["country"], "Oman")
        tawi = context["by_item"]["d/tawi.jpg"]
        self.assertEqual(tawi["place"], "")
        self.assertEqual(tawi["region"], "Dhofar")
        self.assertNotIn("TawiAtair", json.dumps(context, ensure_ascii=False))
        self.assertNotIn("زهور", json.dumps(context, ensure_ascii=False))

    def test_altitude_threshold_is_250_metres(self):
        altitudes = {"d/m27.jpg": -27, "d/m180.jpg": 180, "d/m324.jpg": 324, "d/m1264.jpg": 1264}
        doc = _doc([
            _stop([name], place="Jabal Samhan", category="góra", region="Dhofar", country="Oman", altitude=value)
            for name, value in altitudes.items()
        ])
        by_item = L.build_ai_location_context(doc)["by_item"]
        self.assertIsNone(by_item["d/m27.jpg"]["altitude_m"])
        self.assertIsNone(by_item["d/m180.jpg"]["altitude_m"])
        self.assertEqual(by_item["d/m324.jpg"]["altitude_m"], 324)
        self.assertEqual(by_item["d/m1264.jpg"]["altitude_m"], 1264)

    def test_item_names_filter_and_no_coordinates_in_output(self):
        doc = _doc([
            _stop(["d/a.jpg"], place="Salalah Rotana Resort", category="hotel", region="Dhofar", country="Oman"),
            _stop(["d/b.jpg"], place="Fazayah", category="plaża", region="Dhofar", country="Oman"),
        ])
        context = L.build_ai_location_context(doc, ["d/a.jpg"])
        self.assertEqual(set(context["by_item"]), {"d/a.jpg"})
        text = json.dumps(context, ensure_ascii=False)
        self.assertNotIn("23.1", text)
        self.assertNotIn("58.5", text)

    def test_trip_summary_lists_countries_regions_and_confident_places(self):
        doc = _doc([
            _stop(["d/a.jpg"], place="Salalah Rotana Resort", category="hotel", region="Dhofar", country="Oman"),
            _stop(["d/b.jpg"], place="Jabal Samhan", category="góra", region="Dhofar", country="Oman", altitude=1264),
        ])
        summary = L.build_ai_location_context(doc)["trip_summary"]
        self.assertIn("Oman", summary)
        self.assertIn("Dhofar", summary)
        self.assertIn("Jabal Samhan (ok. 1264 m)", summary)
        self.assertLess(summary.index("Salalah"), summary.index("Jabal"))


class GpsPayloadAndPromptTests(unittest.TestCase):
    def _photos(self):
        return [
            {"photo_id": "000000000001", "relative_path": "d/a.jpg"},
            {"photo_id": "000000000002", "relative_path": "d/b.jpg"},
            {"photo_id": "000000000003", "relative_path": "d/c.jpg"},
        ]

    def _context(self):
        doc = _doc(
            [_stop(["d/a.jpg", "d/b.jpg"], place="Jabal Samhan", category="góra", region="Dhofar", country="Oman",
                   altitude=1264),
             _stop(["d/c.jpg"], place="Salalah", category="miasto", region="Dhofar", country="Oman")],
            overrides={"d/b.jpg": {"disabled": True}},
        )
        return L.build_ai_location_context(doc)

    def test_payload_is_none_without_context(self):
        self.assertIsNone(P._gps_places_payload(None, self._photos()))
        self.assertIsNone(P._gps_places_payload({"enabled": False, "trip_summary": "", "by_item": {}}, self._photos()))

    def test_payload_maps_names_to_photo_ids_and_keeps_brak_bare(self):
        payload = P._gps_places_payload(self._context(), self._photos())
        self.assertIn("Oman", payload["trip_summary"])
        self.assertEqual(payload["by_photo_id"]["000000000001"]["place"], "Jabal Samhan")
        self.assertEqual(payload["by_photo_id"]["000000000002"], {"user_disabled": True})
        self.assertNotIn("Jabal", json.dumps(payload["by_photo_id"]["000000000002"]))

    def test_story_prompt_without_gps_has_no_gps_block(self):
        prompt = P._story_prompt("podróż", "ciepło", load_film_facts(None), [], min_scenes=1, max_scenes=5)
        self.assertNotIn("gps_places", prompt)
        self.assertNotIn(P.GPS_STORYBOARD_RULES, prompt)

    def test_story_prompt_with_gps_has_rules_and_style_dosing(self):
        payload = P._gps_places_payload(self._context(), self._photos())
        prompt = P._story_prompt("podróż", "ciepło", load_film_facts(None), [], min_scenes=1, max_scenes=5,
                                 gps_places=payload, story_style="documentary")
        self.assertIn('"gps_places"', prompt)
        self.assertIn("ZAKAZ WYMYŚLANIA PRZEŻYĆ", prompt)
        self.assertIn("TŁO-DEKORACJA vs TŁO-BOHATER", prompt)
        self.assertIn("obcych alfabetów", prompt)
        self.assertIn("user_disabled", prompt)
        self.assertIn(P._gps_style_dosing("documentary"), prompt)
        self.assertNotIn(P._gps_style_dosing("warm"), prompt)

    def test_style_dosing_differs_between_personal_and_documentary(self):
        documentary = P._gps_style_dosing("documentary")
        personal = P._gps_style_dosing("warm")
        self.assertNotEqual(documentary, personal)
        self.assertEqual(P._gps_style_dosing("humorous"), personal)
        self.assertEqual(P._gps_style_dosing("adventurous"), personal)
        self.assertIn("ciekawostk", documentary)
        self.assertIn("maks. 1–2", personal)

    def test_concepts_rule_forbids_asking_about_country_when_gps_knows_it(self):
        self.assertIn("NIE pytaj użytkownika o kraj ani region", P.GPS_CONCEPTS_RULE)

    def setUp(self):
        # Reuse the offline project fixture of AiPipelineTests without running its test methods.
        TPA.AiPipelineTests.setUp(self)
        TPA.AiPipelineTests.write_project(self, 2, with_vision_notes=True)
        self.addCleanup(self.temporary.cleanup)

    def test_run_concepts_sends_gps_places_and_rule_only_with_context(self):
        seen = []

        def response(kwargs, _call):
            seen.append(kwargs)
            return SimpleNamespace(text=json.dumps({
                "questions": [],
                "concepts": [{"id": i, "working_title": f"Pomysł {i}",
                              "narrative_approach": "Konkretna nazwa Omanu. Druga myśl. Trzecia myśl."}
                             for i in (1, 2, 3)],
            }))

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            P.run_concepts("test-project", facts_path=self.facts, config_path=self.config, project_dir=self.project,
                           execute=True, force=True, client=TPA.FakeClient(response), stream=io.StringIO(),
                           location_context=self._context())
            after_first = len(seen)
            P.run_concepts("test-project", facts_path=self.facts, config_path=self.config, project_dir=self.project,
                           execute=True, force=True, client=TPA.FakeClient(response), stream=io.StringIO())
        self.assertGreater(after_first, 0)
        with_gps, without_gps = seen[0], seen[-1]
        self.assertIn('"gps_places"', with_gps["contents"])
        self.assertIn(P.GPS_CONCEPTS_RULE, str(with_gps["config"]))
        self.assertNotIn("gps_places", without_gps["contents"])
        self.assertNotIn(P.GPS_CONCEPTS_RULE, str(without_gps["config"]))


class CreatorWiringTests(GpsWebBase):
    def _write_locations(self):
        doc = _doc(
            [_stop(["day/a1.jpg", "day/a2.jpg"], place="Muzeum Narodowe", category="muzeum",
                   region="Małopolska", country="Polska"),
             _stop(["day/b1.jpg"], place="زهور عرش الملهم", category="park", region="Dhofar", country="Oman")],
            overrides={"day/a2.jpg": {"disabled": True}},
        )
        L.save_project_locations(self.folder, doc)

    def test_context_is_built_from_saved_locations_and_manifest_names(self):
        self._write_locations()
        self.app.save_project_state(self.slug, {"use_gps_locations": True})
        context = self.app._ai_location_context(self.folder)
        self.assertTrue(context["enabled"])
        self.assertEqual(context["by_item"]["day/a1.jpg"]["place"], "Muzeum Narodowe")
        self.assertIs(context["by_item"]["day/a2.jpg"]["user_disabled"], True)
        self.assertEqual(context["by_item"]["day/b1.jpg"]["place"], "")
        self.assertIn("Małopolska", context["trip_summary"])

    def test_gps_off_gives_no_context_at_all(self):
        self._write_locations()
        self.app.save_project_state(self.slug, {"use_gps_locations": False})
        self.assertIsNone(self.app._ai_location_context(self.folder))

    def _capture_job(self, action, payload):
        captured = {}

        def start_job(_label, fn, **_kwargs):
            captured["fn"] = fn
            return "job-1"

        with patch.object(self.app, "_start_job", side_effect=start_job):
            self.app.start_ai_job(self.slug, action, payload)
        return captured["fn"]

    def _run_and_record(self, function_name, action, payload):
        kwargs_seen = {}

        def fake(*args, **kwargs):
            kwargs_seen.update(kwargs)
            raise RuntimeError("stop after capture")

        fn = self._capture_job(action, payload)
        with patch(f"photo_inventory.ai.pipeline.{function_name}", side_effect=fake):
            try:
                fn(lambda *a, **k: None)
            except Exception:
                pass
        return kwargs_seen

    def test_concepts_and_storyboard_jobs_receive_the_gps_context(self):
        self._write_locations()
        self.app.save_project_state(self.slug, {"use_gps_locations": True})
        concepts = self._run_and_record("run_concepts", "concepts", {})
        storyboard = self._run_and_record("run_storyboard", "storyboard", {})
        self.assertTrue(concepts["location_context"]["enabled"])
        self.assertEqual(concepts["location_context"]["by_item"]["day/a1.jpg"]["place"], "Muzeum Narodowe")
        self.assertTrue(storyboard["location_context"]["enabled"])

    def test_gps_off_jobs_receive_none(self):
        self._write_locations()
        self.app.save_project_state(self.slug, {"use_gps_locations": False})
        concepts = self._run_and_record("run_concepts", "concepts", {})
        storyboard = self._run_and_record("run_storyboard", "storyboard", {})
        self.assertIsNone(concepts["location_context"])
        self.assertIsNone(storyboard["location_context"])


class RewritePromptAndUiTests(unittest.TestCase):
    def test_rewrite_prompt_asks_for_brevity_after_inserting_a_name(self):
        self.assertIn("zwięzłość", RW.SYSTEM_INSTRUCTION)
        self.assertIn("5–6 sekund", RW.SYSTEM_INSTRUCTION)

    def test_ui_offers_documentary_as_reportage(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn('<option value="documentary">Dokumentalny · reportaż</option>', html)
        self.assertNotIn("Dokumentalny · rzeczowy", html)
        self.assertIn("Trzy style osobiste używają miejsc z GPS oszczędnie", html)


if __name__ == "__main__":
    unittest.main()
