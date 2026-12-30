"""Offline tests: the compact GPS payload at the prompt boundary (no network, the Gemini client is a fake).

The internal gps_places (by_photo_id) is never changed; only the text sent to the model is compact.
"""
from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from photo_inventory.ai import pipeline as P
from photo_inventory.ai import usage_log
from photo_inventory.ai.config import load_ai_config
from photo_inventory.ai.client import AiError
from photo_inventory.ai.pipeline import FilmFacts, MOMENTS_SCHEMA, VISION_NOTES_SCHEMA
from photo_inventory.ai.visual_review import VisualCandidate, VisualReviewPackage
from photo_inventory.project_scan import MANIFEST_SCHEMA


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def entry(place, **extra):
    return {"place": place, "category": extra.pop("category", "Plaża"), "region": extra.pop("region", "Dhofar"),
            "country": extra.pop("country", "Oman"), **extra}


def normalised(internal):
    """What the internal entries mean once blank fields are dropped: the reference for a round trip."""
    shown, disabled = {}, set()
    for photo_id, value in internal["by_photo_id"].items():
        if value.get("user_disabled") is True:
            disabled.add(photo_id)
        else:
            shown[photo_id] = P._gps_profile(value)
    return shown, disabled


def expand_photo_ids(compact):
    """Reverse of the photo_id form: photo id -> profile, plus the disabled photo ids."""
    shown, disabled = {}, set()
    for group in compact.get("places", []):
        profile = {k: v for k, v in group.items() if k != "photo_ids"}
        for photo_id in group["photo_ids"]:
            shown[photo_id] = profile
    disabled.update(compact.get("user_disabled_photo_ids", []))
    return shown, disabled


def expand_aliases(compact):
    shown = {}
    for group in compact.get("places", []):
        profile = {k: v for k, v in group.items() if k != "aliases"}
        for alias in group["aliases"]:
            shown[alias] = profile
    return shown, set(compact.get("user_disabled_aliases", []))


class PhotoIdModeTests(unittest.TestCase):
    def internal(self):
        return {
            "trip_summary": "Kraje: Oman. Regiony: Dhofar.",
            "by_photo_id": {
                "000000000001": entry("Wadi Shab", category="Dolina", altitude_m=300),
                "000000000002": entry("Wadi Shab", category="Dolina", altitude_m=300),
                "000000000003": entry("Wadi Shab", category="Dolina"),           # no altitude: its own group
                "000000000004": entry("Wadi Shab", category="Dolina", altitude_m=310),
                "000000000005": entry("Iftalqoot Beach", fact="Plaża ma stały strumień."),
                "000000000006": entry("Iftalqoot Beach"),                         # no fact: its own group
                "000000000007": {"user_disabled": True},
                "000000000008": entry("Iftalqoot Beach", fact="Plaża ma stały strumień."),
            },
        }

    def test_round_trip_matches_the_internal_meaning(self):
        internal = self.internal()
        compact = P._compact_gps_places_for_prompt(internal)
        shown, disabled = expand_photo_ids(compact)
        expected, expected_disabled = normalised(internal)
        self.assertEqual(shown, expected)
        self.assertEqual(disabled, expected_disabled)
        self.assertEqual(compact["trip_summary"], internal["trip_summary"])

    def test_group_order_and_id_order_follow_the_first_occurrence(self):
        compact = P._compact_gps_places_for_prompt(self.internal())
        groups = [group["photo_ids"] for group in compact["places"]]
        self.assertEqual(groups, [["000000000001", "000000000002"], ["000000000003"], ["000000000004"],
                                  ["000000000005", "000000000008"], ["000000000006"]])

    def test_altitude_zero_survives_and_never_merges_with_none(self):
        internal = {"by_photo_id": {"a": entry("Dolina", altitude_m=0), "b": entry("Dolina")}}
        compact = P._compact_gps_places_for_prompt(internal)
        self.assertEqual(len(compact["places"]), 2)
        self.assertEqual(compact["places"][0]["altitude_m"], 0)
        self.assertNotIn("altitude_m", compact["places"][1])

    def test_different_altitude_or_fact_never_merge(self):
        internal = {"by_photo_id": {
            "a": entry("Szczyt", altitude_m=1264),
            "b": entry("Szczyt", altitude_m=1265),
            "c": entry("Szczyt", altitude_m=1264, fact="Pierwszy fakt o tym szczycie."),
            "d": entry("Szczyt", altitude_m=1264, fact="Drugi fakt o tym szczycie."),
        }}
        compact = P._compact_gps_places_for_prompt(internal)
        self.assertEqual(len(compact["places"]), 4)

    def test_blank_and_none_fields_are_dropped_but_numbers_stay(self):
        internal = {"by_photo_id": {"a": {"place": "Plaża", "category": "", "region": None, "country": "   ",
                                          "fact": "", "altitude_m": None}}}
        compact = P._compact_gps_places_for_prompt(internal)
        self.assertEqual(compact["places"], [{"place": "Plaża", "photo_ids": ["a"]}])

    def test_disabled_names_never_leave_the_internal_dict(self):
        internal = {"by_photo_id": {"x": {"user_disabled": True}, "y": entry("Tajne miejsce")}}
        internal["by_photo_id"]["x"]["place"] = "Ukryte miejsce"  # defensive: must still not leak
        compact = P._compact_gps_places_for_prompt(internal)
        text = dump(compact)
        self.assertEqual(compact["user_disabled_photo_ids"], ["x"])
        self.assertNotIn("Ukryte", text)
        self.assertIn("Tajne miejsce", text)

    def test_trip_summary_only_and_empty_inputs(self):
        self.assertEqual(P._compact_gps_places_for_prompt({"trip_summary": "Oman.", "by_photo_id": {}}),
                         {"trip_summary": "Oman."})
        self.assertIsNone(P._compact_gps_places_for_prompt({"trip_summary": "", "by_photo_id": {}}))
        self.assertIsNone(P._compact_gps_places_for_prompt(None))
        self.assertIsNone(P._compact_gps_places_for_prompt({}))
        self.assertIsNone(P._compact_gps_places_for_prompt("nie słownik"))

    def test_internal_dict_is_never_mutated(self):
        internal = self.internal()
        before = json.loads(dump(internal))
        P._compact_gps_places_for_prompt(internal)
        self.assertEqual(json.loads(dump(internal)), before)


class AliasModeTests(unittest.TestCase):
    def internal(self):
        return {
            "trip_summary": "Kraje: Oman.",
            "by_photo_id": {
                "000000000001": entry("Wadi Shab", altitude_m=300),
                "000000000002": entry("Iftalqoot Beach", fact="Plaża ma stały strumień."),
                "000000000003": {"user_disabled": True},
                "000000000004": entry("Jabal Samhan", altitude_m=1264),
                "000000000005": entry("Iftalqoot Beach", fact="Plaża ma stały strumień."),
            },
        }

    def test_round_trip_for_the_candidates_in_pool_order(self):
        internal = self.internal()
        amap = {"000000000004": "C01", "000000000002": "C02", "000000000003": "C03"}  # not in pool order on purpose
        compact = P._compact_gps_places_for_prompt(internal, photo_id_to_alias=amap)
        shown, disabled = expand_aliases(compact)
        self.assertEqual(shown["C01"]["place"], "Jabal Samhan")
        self.assertEqual(shown["C01"]["altitude_m"], 1264)
        self.assertEqual(shown["C02"]["fact"], "Plaża ma stały strumień.")
        self.assertEqual(disabled, {"C03"})
        self.assertEqual(list(shown), ["C01", "C02"])  # map order, and no pool photo outside the map

    def test_pool_members_outside_the_map_are_excluded_on_purpose(self):
        compact = P._compact_gps_places_for_prompt(self.internal(), photo_id_to_alias={"000000000001": "C01"})
        self.assertEqual(expand_aliases(compact)[0], {"C01": {"place": "Wadi Shab", "altitude_m": 300,
                                                              "category": "Plaża", "region": "Dhofar",
                                                              "country": "Oman"}})

    def test_empty_map_never_falls_back_to_photo_ids(self):
        compact = P._compact_gps_places_for_prompt(self.internal(), photo_id_to_alias={})
        self.assertEqual(compact, {"trip_summary": "Kraje: Oman."})
        self.assertNotIn("000000000001", dump(compact))
        self.assertIsNone(P._compact_gps_places_for_prompt(
            {"trip_summary": "", "by_photo_id": self.internal()["by_photo_id"]}, photo_id_to_alias={}))

    def test_no_raw_photo_id_in_the_alias_output(self):
        amap = {"000000000001": "C01", "000000000002": "C02", "000000000004": "C03"}
        text = dump(P._compact_gps_places_for_prompt(self.internal(), photo_id_to_alias=amap))
        for photo_id in self.internal()["by_photo_id"]:
            self.assertNotIn(photo_id, text)

    def test_disabled_candidate_is_listed_by_alias_only(self):
        compact = P._compact_gps_places_for_prompt(self.internal(), photo_id_to_alias={"000000000003": "C04"})
        self.assertEqual(compact, {"trip_summary": "Kraje: Oman.", "user_disabled_aliases": ["C04"]})


def _package(pairs):
    candidates = tuple(
        VisualCandidate(alias=alias, photo_id=pid, media_type="photo",
                        scene={"scene_type": "photo", "photo_id": pid, "scene_order": n + 1},
                        media={}, moment_id=None, vision_notes="Widok z ludźmi.", image_bytes=None)
        for n, (alias, pid) in enumerate(pairs)
    )
    return VisualReviewPackage(
        candidates=candidates,
        alias_to_photo_id={alias: pid for alias, pid in pairs},
        photo_id_to_alias={pid: alias for alias, pid in pairs},
        thumbnail_count=0, thumbnails_bytes=0, candidates_without_preview=len(pairs),
    )


def visual_text(package, gps):
    parts = P._storyboard_visual_review_contents(
        package, facts=FilmFacts("", frozenset(), None, None), topic="podróż", tone="rzeczowy", concept=None,
        stage_one={"title": "Wyjazd", "scenes": [c.scene for c in package.candidates]}, answers="",
        ordering_mode="auto", focus_person=None, narrator_mode="auto", narrator_voice="we", participants=None,
        pace="naturalne", narration_mode="voiceover", min_scenes=1, max_scenes=2, style_examples=[],
        gps_places=gps, story_style="documentary",
    )
    return "\n".join(part.text for part in parts if isinstance(getattr(part, "text", None), str))


class PromptBoundaryTests(unittest.TestCase):
    PLACE_FACT = {"trip_summary": "Kraje: Oman.", "by_photo_id": {
        "000000000001": {"place": "Jabal Samhan", "region": "Dhofar", "country": "Oman", "altitude_m": 1264,
                         "fact": "Wapienny płaskowyż wznosi się ponad 1700 m n.p.m."},
    }}

    def test_story_prompt_sends_places_not_by_photo_id(self):
        prompt = P._story_prompt("podróż", "ciepło", FilmFacts("", frozenset(), None, None), [], min_scenes=1,
                                 max_scenes=5, gps_places=self.PLACE_FACT, story_style="documentary")
        self.assertIn('"places"', prompt)
        self.assertNotIn("by_photo_id", prompt)
        self.assertIn(P.FACTS_STORYBOARD_RULE, prompt)

    def test_story_prompt_without_gps_has_no_gps_key_or_rules(self):
        prompt = P._story_prompt("podróż", "ciepło", FilmFacts("", frozenset(), None, None), [], min_scenes=1,
                                 max_scenes=5, gps_places=P._compact_gps_places_for_prompt(None),
                                 story_style="documentary")
        self.assertNotIn('"gps_places"', prompt)
        self.assertNotIn('"gps_places":null', prompt)
        self.assertNotIn(P.GPS_STORYBOARD_RULES, prompt)
        self.assertNotIn(P.FACTS_STORYBOARD_RULE, prompt)

    def test_visual_review_uses_aliases_and_no_raw_ids(self):
        package = _package([("C01", "000000000001")])
        gps = {"trip_summary": "Kraje: Oman.", "by_photo_id": {
            "000000000001": {"place": "Jabal Samhan", "altitude_m": 1264},
            "000000000009": {"place": "Poza pulą"}}}
        text = visual_text(package, gps)
        self.assertIn('"aliases"', text)
        self.assertNotIn("000000000001", text)
        self.assertNotIn("Poza pulą", text)
        self.assertIn("miejsce=Jabal Samhan", text)  # the labels still come from the original dict

    def test_facts_rule_follows_only_a_fact_on_a_candidate_in_the_pack(self):
        package = _package([("C01", "000000000001")])
        in_pack = {"by_photo_id": {"000000000001": {"place": "Jabal Samhan", "fact": "Fakt z paczki."}}}
        outside = {"by_photo_id": {
            "000000000001": {"place": "Jabal Samhan"},
            "000000000009": {"place": "Poza pulą", "fact": "Fakt spoza paczki."}}}
        self.assertIn(P.FACTS_VISUAL_REVIEW_RULE, visual_text(package, in_pack))
        text = visual_text(package, outside)
        self.assertNotIn(P.FACTS_VISUAL_REVIEW_RULE, text)
        self.assertNotIn("Fakt spoza paczki", text)

    def test_visual_review_without_gps_has_no_gps_key_or_rules(self):
        text = visual_text(_package([("C01", "000000000001")]), None)
        self.assertNotIn('"gps_places"', text)
        self.assertNotIn('"gps_places":null', text)
        self.assertNotIn(P.GPS_VISUAL_REVIEW_RULE, text)
        self.assertNotIn(P.FACTS_VISUAL_REVIEW_RULE, text)

    def test_visual_review_with_only_disabled_candidate_sends_no_gps_key(self):
        text = visual_text(_package([("C01", "000000000001")]),
                           {"by_photo_id": {"000000000001": {"user_disabled": True}}})
        self.assertIn('"user_disabled_aliases":["C01"]', text)
        self.assertNotIn("gps_places\":null", text)

    def test_patch_request_sends_compact_subset_only(self):
        seen = []

        class Boom:
            class models:  # noqa: N801 - mirrors the client attribute layout
                @staticmethod
                def generate_content(**kwargs):
                    seen.append(kwargs)
                    raise AiError("stop after capture")

        existing = {"title": "T", "scenes": [{"scene_order": 1, "photo_id": "000000000001", "caption": "A",
                                             "duration_s": 4.5, "facts_used": [], "uncertain": False},
                                            {"scene_order": 2, "photo_id": "000000000002", "caption": "B",
                                             "duration_s": 4.5, "facts_used": [], "uncertain": False}]}
        gps = {"trip_summary": "Oman.", "by_photo_id": {
            "000000000001": {"place": "Jabal Samhan", "fact": "Fakt o szczycie."},
            "000000000002": {"place": "Salalah", "altitude_m": 0}}}
        usage_log.set_sink(lambda line: None)
        self.addCleanup(usage_log.set_sink, None)
        root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        config_path = root / "config.yaml"
        config_path.write_text("model: models/test-model\nmax_retries: 0\nmin_scenes: 1\nmax_scenes: 35\n", encoding="utf-8")
        P._run_storyboard_patch(
            gemini=Boom(), config=load_ai_config(config_path),
            sleep=lambda _s: None, output=io.StringIO(), existing_storyboard=existing, targets=(1,),
            facts=FilmFacts("", frozenset(), None, None), vision_notes=[], gps_places=gps, feedback="Popraw",
            topic="t", tone="t", story_style="documentary", pace="naturalne", narrator_voice="we",
            narration_mode="voiceover", allowed_ids={"000000000001", "000000000002"},
            moments_document={}, include_videos=False, video_default_clip_s=4.5, ordering_mode="auto",
            concept_beats=None,
        )
        self.assertTrue(seen, "the patch request was not built")
        contents = str(seen[0]["contents"])
        self.assertIn('"places"', contents)
        self.assertNotIn("by_photo_id", contents)

    def test_concepts_request_sends_places_and_rule_only_with_gps(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        folder = root / "project"
        (folder / "previews").mkdir(parents=True)
        config = root / "config.yaml"
        config.write_text("model: models/test-model\nmax_retries: 0\nmin_scenes: 1\nmax_scenes: 35\n", encoding="utf-8")
        photos = [{"photo_id": f"{i:012x}", "relative_path": f"day/{i}.jpg", "preview_path": f"previews/{i}.jpg",
                   "taken_at": None, "folder_tags": [], "media_type": "photo", "place_label": ""} for i in range(1, 4)]
        (folder / "manifest.json").write_text(json.dumps({"schema_version": MANIFEST_SCHEMA, "project_id": "trip",
                                                          "source_root": "photos", "photos": photos}), encoding="utf-8")
        (folder / "vision_notes.json").write_text(json.dumps({"schema_version": VISION_NOTES_SCHEMA, "photos": [
            {"photo_id": p["photo_id"], "taken_at": None, "folder_tags": [], "place_label": "",
             "vision_notes": "Widok."} for p in photos]}), encoding="utf-8")
        (folder / "moments.json").write_text(json.dumps({"schema_version": MOMENTS_SCHEMA, "episodes": [],
                                                         "pinned_photo_ids": []}), encoding="utf-8")
        P._THINKING_REJECTED.clear()
        usage_log.set_sink(lambda line: None)
        self.addCleanup(usage_log.set_sink, None)
        seen = []

        def generate(**kwargs):
            seen.append(kwargs)
            raise AiError("stop after capture")

        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
        with_context = {"enabled": True, "trip_summary": "Kraje: Oman.", "by_item": {
            "day/1.jpg": {"place": "Jabal Samhan", "category": "", "region": "Dhofar", "country": "Oman",
                          "altitude_m": 1264, "user_disabled": False}}}

        def run(location_context):
            seen.clear()
            with patch("photo_inventory.ai.pipeline.load_api_key", return_value="k"):
                try:
                    P.run_concepts("trip", facts_path=None, config_path=config, project_dir=root / "project",
                                   execute=True, force=True, client=client, stream=io.StringIO(),
                                   location_context=location_context)
                except AiError:
                    pass
            return seen[0] if seen else None

        with_gps = run(with_context)
        self.assertIsNotNone(with_gps, "the concepts request was not built")
        self.assertIn('"places"', str(with_gps["contents"]))
        self.assertNotIn("by_photo_id", str(with_gps["contents"]))
        self.assertIn(P.GPS_CONCEPTS_RULE, str(with_gps["config"]))
        without_gps = run(None)
        self.assertIsNotNone(without_gps, "the concepts request was not built")
        self.assertNotIn("gps_places", str(without_gps["contents"]))
        self.assertNotIn(P.GPS_CONCEPTS_RULE, str(without_gps["config"]))


class RuleTextTests(unittest.TestCase):
    def test_rules_describe_the_new_shape_and_keep_required_phrases(self):
        for rule in (P.GPS_CONCEPTS_RULE, P.GPS_STORYBOARD_RULES):
            self.assertIn("places", rule)
            self.assertIn("user_disabled", rule)
            self.assertNotIn("by_photo_id", rule)
        self.assertIn("Pole fact w gps_places", P.FACTS_STORYBOARD_RULE)
        self.assertIn("Pole fact w gps_places", P.FACTS_VISUAL_REVIEW_RULE)
        self.assertNotIn("by_photo_id", P.FACTS_STORYBOARD_RULE + P.GPS_VISUAL_REVIEW_RULE)
        self.assertIn("user_disabled_aliases", P.GPS_STORYBOARD_RULES)
        self.assertIn("ZAKAZ NAZWY MIEJSCA", P.GPS_STORYBOARD_RULES)
        self.assertIn("TŁO-DEKORACJA", P.GPS_STORYBOARD_RULES)
        self.assertIn("obcych alfabetów", P.GPS_STORYBOARD_RULES)


class FactPresenceTests(unittest.TestCase):
    def test_both_forms_are_detected_and_blank_facts_are_not(self):
        internal = {"by_photo_id": {"a": {"place": "X", "fact": "Fakt."}}}
        compact = {"places": [{"place": "X", "fact": "Fakt.", "photo_ids": ["a"]}]}
        self.assertTrue(P._gps_has_facts(internal))
        self.assertTrue(P._gps_has_facts(compact))
        self.assertFalse(P._gps_has_facts({"by_photo_id": {"a": {"place": "X", "fact": "   "}}}))
        self.assertFalse(P._gps_has_facts({"places": [{"place": "X", "photo_ids": ["a"]}]}))
        self.assertFalse(P._gps_has_facts(None))


class SizeTests(unittest.TestCase):
    """Synthetic pool: 150 photos, 30 unique place profiles. Lengths are characters of the JSON text."""

    def build(self):
        ids = [f"{i:012x}" for i in range(1, 151)]
        profiles = []
        for k in range(30):
            profile = {"place": f"Miejsce testowe numer {k}", "category": "Atrakcja turystyczna" if k % 2 else "Plaża",
                       "region": f"Region Dhofar {k % 7}", "country": "Oman"}
            if k % 3 == 0:
                profile["fact"] = f"Zweryfikowany fakt o miejscu numer {k}, opisany jednym zdaniem w polskim tekście."
                profile["fact_scope"] = "place"
            if k % 4 == 0:
                profile["altitude_m"] = 300 + k
            profiles.append(profile)
        by_photo_id = {pid: dict(profiles[i % 30]) for i, pid in enumerate(ids)}
        full = {"trip_summary": "Kraje: Oman. Regiony: Dhofar. Trasa przez wadi, plaże i punkty widokowe.",
                "by_photo_id": by_photo_id}
        return ids, by_photo_id, full

    def test_stage_one_is_at_least_two_and_a_half_times_smaller(self):
        _ids, _by, full = self.build()
        before = len(dump(full))
        after = len(dump(P._compact_gps_places_for_prompt(full)))
        self.assertGreaterEqual(before / after, 2.5)

    def test_stage_two_with_realistic_candidates_is_at_least_five_times_smaller(self):
        ids, _by, full = self.build()
        candidates = random.Random(7).sample(ids, 30)  # 30 candidates drawn from the 150-photo pool
        amap = {pid: f"C{n + 1:02d}" for n, pid in enumerate(candidates)}
        before = len(dump(full))
        after = len(dump(P._compact_gps_places_for_prompt(full, photo_id_to_alias=amap)))
        self.assertGreaterEqual(before / after, 5.0)

    def test_stage_two_worst_case_one_candidate_per_profile_still_shrinks(self):
        # Worst case: 30 candidates that all have different profiles, so no group is shared.
        # This is measured and reported, and it is held to a lower floor than the 5x target on purpose.
        ids, _by, full = self.build()
        amap = {ids[k]: f"C{k + 1:02d}" for k in range(30)}
        before = len(dump(full))
        after = len(dump(P._compact_gps_places_for_prompt(full, photo_id_to_alias=amap)))
        self.assertGreaterEqual(before / after, 4.0)


if __name__ == "__main__":
    unittest.main()
