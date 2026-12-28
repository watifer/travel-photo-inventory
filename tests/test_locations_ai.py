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
from photo_inventory.ai import usage_log as _usage_log
_usage_log.set_sink(lambda line: None)  # quiet console in unit tests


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
        self.assertNotIn('"gps_places"', prompt)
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



class PlaceFilterPart4Tests(unittest.TestCase):
    def _single(self, place, category="", region="Dhofar", country="Oman", altitude=None):
        doc = _doc([_stop(["d/x.jpg"], place=place, category=category, region=region, country=country,
                          altitude=altitude)])
        return L.build_ai_location_context(doc)["by_item"]["d/x.jpg"]

    def test_geographic_name_with_empty_category_passes(self):
        self.assertEqual(self._single("Fazayah Beach 2")["place"], "Fazayah Beach 2")
        self.assertEqual(self._single("Wadi Hanan waterfalls")["place"], "Wadi Hanan waterfalls")
        self.assertEqual(self._single("Salalah Rotana Resort", category="hotel")["place"], "Salalah Rotana Resort")

    def test_unrecognisable_or_technical_names_without_category_are_rejected(self):
        self.assertEqual(self._single("TawiAtair PSS")["place"], "")
        self.assertEqual(self._single("Lorem Ipsum Dolor")["place"], "")
        self.assertEqual(self._single("TU-V01")["place"], "")
        self.assertEqual(self._single("Dhofar Park 33/11")["place"], "")
        self.assertEqual(self._single("زهور عرش الملهم", category="park")["place"], "")
        self.assertEqual(self._single("زهور عرش الملهم")["region"], "Dhofar")

    def test_whole_word_keywords_only(self):
        self.assertEqual(self._single("Parkinson Street")["place"], "")


class VisualReviewGpsAndStyleTests(unittest.TestCase):
    def _package(self):
        from photo_inventory.ai.visual_review import VisualCandidate, VisualReviewPackage
        candidate = VisualCandidate(
            alias="A01", photo_id="000000000001", media_type="photo",
            scene={"scene_order": 1, "scene_type": "photo", "photo_id": "000000000001", "caption": "",
                   "duration_s": 5.0, "facts_used": [], "uncertain": False},
            media={"photo_id": "000000000001", "media_type": "photo"},
            moment_id=None, vision_notes="Biały parasol nad krzesłami", image_bytes=None,
        )
        return VisualReviewPackage(
            candidates=(candidate,), alias_to_photo_id={"A01": "000000000001"},
            photo_id_to_alias={"000000000001": "A01"}, thumbnail_count=0, thumbnails_bytes=0,
            candidates_without_preview=1,
        )

    def _parts(self, *, style, gps):
        from photo_inventory.ai.pipeline import FilmFacts, _storyboard_visual_review_contents
        package = self._package()
        scene = package.candidates[0].scene
        parts = _storyboard_visual_review_contents(
            package, facts=FilmFacts("", frozenset(), None, None), topic="podróż", tone="rzeczowy", concept=None,
            stage_one={"title": "Wyjazd", "scenes": [scene]}, answers="", ordering_mode="auto", focus_person=None,
            narrator_mode="auto", narrator_voice="we", participants=None, pace="naturalne",
            narration_mode="voiceover", min_scenes=1, max_scenes=2, style_examples=[],
            gps_places=gps, story_style=style,
        )
        return "\n".join(part.text for part in parts if isinstance(getattr(part, "text", None), str))

    GPS = {"trip_summary": "Kraje: Oman.", "by_photo_id": {
        "000000000001": {"place": "Jabal Samhan", "region": "Dhofar", "altitude_m": 1264}}}

    def test_stage_two_protects_gps_names_and_bans_dry_inventory(self):
        text = self._parts(style="warm", gps=self.GPS)
        self.assertIn("NIE usuwaj nazwy miejsca ani wysokości", text)
        self.assertIn("równorzędnym, zweryfikowanym źródłem", text)
        self.assertIn("Zakaz suchego inwentarza", text)
        self.assertIn("miejsce=Jabal Samhan", text)
        self.assertIn("gps_places", text)

    def test_stage_two_without_gps_has_no_gps_block(self):
        text = self._parts(style="documentary", gps=None)
        self.assertNotIn("NIE usuwaj nazwy miejsca", text)
        self.assertNotIn('"gps_places"', text)

    def test_stage_two_documentary_budget_is_larger_only_for_documentary(self):
        documentary = self._parts(style="documentary", gps=self.GPS)
        warm = self._parts(style="warm", gps=self.GPS)
        self.assertIn("10–14 słów", documentary)
        self.assertNotIn("10–14 słów", warm)
        self.assertIn("4–8 słów", warm)

    def test_user_disabled_candidate_gets_no_gps_label(self):
        from photo_inventory.ai.pipeline import _gps_candidate_place
        self.assertIsNone(_gps_candidate_place({"by_photo_id": {"000000000001": {"user_disabled": True}}}, "000000000001"))
        self.assertIsNone(_gps_candidate_place(None, "000000000001"))
        self.assertEqual(_gps_candidate_place(self.GPS, "000000000001"), "Jabal Samhan")


class StylePromptPart4Tests(unittest.TestCase):
    def test_documentary_directive_is_rewritten_and_not_dry(self):
        from photo_inventory.ai.pipeline import STORY_STYLE_DIRECTIVES
        directive = STORY_STYLE_DIRECTIVES["documentary"]
        self.assertIn("REPORTAŻ", directive)
        self.assertNotIn("faktograficzn", directive)
        self.assertNotIn("kamera", directive)
        self.assertNotIn("Przy brzegu woda jest płytka", directive)
        self.assertIn("nie kopiuj", directive)

    def test_dry_inventory_ban_is_in_shared_narration_rules_for_all_styles(self):
        from photo_inventory.ai import pipeline as P
        self.assertIn("Zakaz suchego inwentarza we wszystkich stylach", P.NARRATION_STYLE_RULES)
        self.assertIn("Zakaz suchego inwentarza", P.CONCEPTS_SYSTEM_INSTRUCTION)
        self.assertIn("Zakaz suchego inwentarza", P.STORYBOARD_SYSTEM_INSTRUCTION)

    def test_stage_one_prompt_documentary_budget_and_active_gps_names(self):
        from photo_inventory.ai import pipeline as P
        payload = {"trip_summary": "Kraje: Oman.", "by_photo_id": {"000000000001": {"place": "Fazayah"}}}
        documentary = P._story_prompt("t", "t", P.load_film_facts(None), [], min_scenes=1, max_scenes=5,
                                      gps_places=payload, story_style="documentary")
        warm = P._story_prompt("t", "t", P.load_film_facts(None), [], min_scenes=1, max_scenes=5,
                               gps_places=payload, story_style="warm")
        self.assertIn("10–14 słów", documentary)
        self.assertNotIn("10–14 słów", warm)
        self.assertIn("AKTYWNE NAZWY", documentary)
        self.assertIn("„Fazayah Beach 2” → „na plaży Fazayah”", documentary)
        self.assertIn("gps_places", documentary.split("JSON wejściowy")[0])

    def test_caption_of_twelve_words_keeps_seven_seconds(self):
        from photo_inventory.ai.pipeline import _validate_storyboard
        scene = {"scene_order": 1, "scene_type": "photo", "photo_id": "000000000001",
                 "caption": "Pod arkadami ruch na chwilę zwalnia, a światło prowadzi wzrok w głąb sali.",
                 "duration_s": 7.0, "facts_used": [], "uncertain": False}
        result = _validate_storyboard(
            {"title": "Film", "scenes": [scene]}, allowed_photo_ids={"000000000001"},
            allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=6, allowed_video_media={},
            include_videos=False, video_default_clip_s=5.0,
        )
        self.assertEqual(result["scenes"][0]["duration_s"], 7.0)
        too_long = dict(scene, duration_s=8.0)
        result = _validate_storyboard(
            {"title": "Film", "scenes": [too_long]}, allowed_photo_ids={"000000000001"},
            allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=6, allowed_video_media={},
            include_videos=False, video_default_clip_s=5.0,
        )
        self.assertEqual(result["scenes"][0]["duration_s"], 4.0)


class UiStaleLocationMessagePart4Tests(unittest.TestCase):
    def test_location_errors_are_cleared_when_storyboard_or_project_changes(self):
        import re
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        for name in ("renderEditor(storyboard)", "openProject(id)"):
            start = html.index(name)
            body = html[start:start + 400]
            self.assertIn("locationErrors.clear()", body, name)
        self.assertIsNotNone(re.search(r"locationErrors\.delete\(item\);", html))


class FilmEstimateUiTests(unittest.TestCase):
    """The Step 2 total uses the effective scene time, computed by the real functions in creator_ui.html via node."""

    @staticmethod
    def _function_source(html, name):
        start = html.index(f"function {name}(")
        brace = html.index("{", start)
        depth = 0
        for index in range(brace, len(html)):
            char = html[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return html[start:index + 1]
        raise AssertionError(name)

    def _estimate(self, scenes, subtitle_mode, credits=False):
        import shutil
        import subprocess
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not available")
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        source = "\n".join(self._function_source(html, name) for name in ("sceneEffectiveSeconds", "estimateFilmSeconds"))
        script = source + "\nprocess.stdout.write(String(estimateFilmSeconds(JSON.parse(process.argv[1]), "
        script += ("true" if subtitle_mode else "false") + ", " + ("true" if credits else "false") + ")));"
        result = subprocess.run([node, "-e", script, json.dumps(scenes)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        return float(result.stdout)

    def _long_caption_scenes(self, count=10):
        return [{"scene_type": "photo", "duration_s": 5.0, "caption": "Długi podpis, który trzeba przeczytać na ekranie.",
                 "min_reading_s": 8.1} for _ in range(count)]

    def test_subtitle_total_uses_reading_time_not_raw_duration(self):
        # 10 x max(5.0, 8.1) + 5 s overhead = 86 s -> 1:26, never the raw 0:50 of the old header.
        self.assertAlmostEqual(self._estimate(self._long_caption_scenes(), True), 86.0)

    def test_no_per_scene_subtraction_like_render(self):
        # render.py keeps the sum of scene durations (crossfades do not shorten it): 10 x 8 s + 5 s = 85 s.
        scenes = [{"scene_type": "photo", "duration_s": 8.0, "caption": "Krótki", "min_reading_s": 2.5}
                  for _ in range(10)]
        self.assertAlmostEqual(self._estimate(scenes, True), 85.0)

    def test_voiceover_mode_keeps_duration_and_ignores_reading_time(self):
        self.assertAlmostEqual(self._estimate(self._long_caption_scenes(), False), 55.0)

    def test_credits_overhead_and_title_card_default(self):
        scenes = [{"scene_type": "title_card", "duration_s": 0, "caption": "Rozdział"}]
        self.assertAlmostEqual(self._estimate(scenes, True, credits=True), 2.5 + 29)

    def test_empty_caption_has_no_reading_time(self):
        scenes = [{"scene_type": "photo", "duration_s": 4.0, "caption": "  ", "min_reading_s": None}]
        self.assertAlmostEqual(self._estimate(scenes, True), 9.0)

    def test_header_and_card_use_the_shared_helper(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn("estimateFilmSeconds(scenes, subtitleMode", html)
        self.assertIn('const sceneSeconds = sceneEffectiveSeconds(scene, $("narrationMode").value !== "voiceover");', html)
        self.assertNotIn("- count;", html.split("function refreshFilmSummary()")[1].split("function ")[0])


class VerifiedFactsPromptTests(unittest.TestCase):
    """A verified fact reaches the stage-two prompt; without one nothing is invented."""

    # Reuse the stage-two helpers without inheriting (and re-running) their tests.
    _package = VisualReviewGpsAndStyleTests._package
    _parts = VisualReviewGpsAndStyleTests._parts
    GPS = VisualReviewGpsAndStyleTests.GPS

    FACT_GPS = {"trip_summary": "Kraje: Oman.", "by_photo_id": {
        "000000000001": {"place": "Jabal Samhan", "region": "Dhofar", "altitude_m": 1264,
                         "fact": "Wapienny płaskowyż wznosi się ponad 1700 m n.p.m."}}}

    def test_fact_is_woven_in_for_documentary_and_protected_in_stage_two(self):
        text = self._parts(style="documentary", gps=self.FACT_GPS)
        self.assertIn("Pole fact w gps_places", text)
        self.assertIn("wpleć ten fakt", text)
        self.assertIn("Wapienny płaskowyż", text)
        self.assertIn("usuń je wyłącznie, gdy zdjęcie to czysty portret-zbliżenie", text)

    def test_no_fact_no_fact_rules(self):
        text = self._parts(style="documentary", gps=self.GPS)
        self.assertNotIn("Pole fact w gps_places", text)
        self.assertNotIn("wpleć ten fakt", text)


class FactsWebTests(GpsWebBase):
    """Step 2 data and the AI location context read verified facts from the local cache only."""

    def setUp(self):
        super().setUp()
        self.scan()
        from datetime import datetime, timezone
        from photo_inventory.ai import place_facts as PF

        self.doc = {
            "version": L.SCHEMA_VERSION, "enabled": True, "updated_at": "2026-05-01T10:00:00",
            "provider_summary": "google", "warnings": [], "items_without_gps": [], "in_transit": [],
            "item_overrides": {"day/a2.jpg": {"custom_label": "", "disabled": True}},
            "stops": [{
                "stop_id": "stop_001", "lat": 23.2, "lon": 58.6, "start_time": "2026-05-01T08:00:00",
                "end_time": "2026-05-01T08:10:00", "photo_count": 2, "video_count": 0,
                "items": ["day/a1.jpg", "day/a2.jpg"], "altitude_m": None, "place_label": "Wadi Shab",
                "category": "Atrakcja turystyczna", "region": "Tiwi, Dhofar, Oman", "country": "Oman",
                "source": "google", "candidates": [], "custom_label": "", "disabled": False,
                "place_id": "pid-wadi", "rating": 4.7, "user_rating_count": 600,
                "primary_type": "tourist_attraction",
            }],
        }
        L.save_project_locations(self.folder, self.doc)
        place = PF.document_places(self.doc)[0]
        cache = PF.PlaceFactsCache(self.app._place_facts_path())
        cache.put(PF.fact_key(place), {
            "place_name": "Wadi Shab", "status": "ok", "fact": "Wadi ma stały strumień przez cały rok.",
            "sources": [{"title": "unesco.org", "uri": "https://vertexaisearch.example/abc"}],
            "fetched_at": datetime.now(timezone.utc).date().isoformat(), "model": "gemini-test",
        })
        cache.save()
        create_patch = patch("photo_inventory.ai.client.create_client", side_effect=AssertionError("no network"))
        create_patch.start()
        self.addCleanup(create_patch.stop)

    def test_locations_endpoint_returns_fact_and_domains_only_from_cache(self):
        items = {item["item"]: item for item in self.app.locations_document(self.slug)["items"]}
        self.assertEqual(items["day/a1.jpg"]["fact_sources"], ["unesco.org"])
        self.assertEqual(items["day/a1.jpg"]["fact"], "Wadi ma stały strumień przez cały rok.")
        self.assertNotIn("uri", json.dumps(items["day/a1.jpg"].get("fact_sources")))
        self.assertNotIn("fact", items["day/a2.jpg"])  # Brak never shows a fact

    def test_location_context_gets_facts_only_when_asked_and_never_for_brak(self):
        plain = self.app._ai_location_context(self.folder)
        self.assertNotIn("fact", plain["by_item"]["day/a1.jpg"])
        with_facts = self.app._ai_location_context(self.folder, facts=True)
        self.assertEqual(with_facts["by_item"]["day/a1.jpg"]["facts"][0]["text"], "Wadi ma stały strumień przez cały rok.")
        self.assertNotIn("fact", with_facts["by_item"]["day/a1.jpg"])  # the scene reads the list, one fact is chosen later
        self.assertEqual(with_facts["by_item"]["day/a2.jpg"], {"place": "", "category": "", "region": "",
                                                               "country": "", "altitude_m": None,
                                                               "user_disabled": True})

    def test_missing_cache_means_no_fact_and_no_error(self):
        self.app._place_facts_path().unlink()
        self.assertNotIn("fact", self.app.locations_document(self.slug)["items"][0])
        self.assertNotIn("fact", self.app._ai_location_context(self.folder, facts=True)["by_item"]["day/a1.jpg"])

if __name__ == "__main__":
    unittest.main()
