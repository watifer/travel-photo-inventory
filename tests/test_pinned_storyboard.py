"""Offline tests: user-pinned photos in a NEW storyboard (variant A: no synthesis, hard protection in the limit).

No network: Gemini is a fake client, the API key is patched, previews are generated locally.
"""
from __future__ import annotations

import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from photo_inventory.ai import pipeline as P
from photo_inventory.ai import usage_log
from photo_inventory.ai.client import AiError
from photo_inventory.ai.pipeline import MOMENTS_SCHEMA, VISION_NOTES_SCHEMA, run_storyboard
from photo_inventory.ai.visual_review import VisualCandidate, VisualReviewPackage, build_visual_review_package, evenly_spaced_indexes
from photo_inventory.project_scan import MANIFEST_SCHEMA


def scene(index, photo_id="p", **extra):
    return {"scene_order": index, "photo_id": photo_id, "caption": f"Podpis {index}", "duration_s": 4.5,
            "uncertain": False, "facts_used": [], **extra}


def candidate(alias, photo_id, scene_type="photo", media_type="photo"):
    return VisualCandidate(
        alias=alias, photo_id=photo_id, media_type=media_type,
        scene={"scene_type": scene_type, "photo_id": photo_id, "scene_order": int(alias[1:])},
        media={}, moment_id=None, vision_notes="", image_bytes=b"x",
    )


def package_of(count, protected=None):
    cands = tuple(candidate(f"C{i:02d}", f"{i:012x}") for i in range(1, count + 1))
    return VisualReviewPackage(
        candidates=cands,
        alias_to_photo_id={c.alias: c.photo_id for c in cands},
        photo_id_to_alias={c.photo_id: c.alias for c in cands},
        thumbnail_count=count, thumbnails_bytes=0, candidates_without_preview=0,
    )


class EvenlySpacedTests(unittest.TestCase):
    def test_keeps_all_when_keep_is_enough(self):
        self.assertEqual(evenly_spaced_indexes(3, 5), [0, 1, 2])

    def test_endpoints_and_order(self):
        self.assertEqual(evenly_spaced_indexes(5, 3), [0, 2, 4])
        self.assertEqual(evenly_spaced_indexes(10, 1), [0])
        self.assertEqual(evenly_spaced_indexes(4, 0), [])


class ErrorCodeRetryTests(unittest.TestCase):
    def test_pin_violation_uses_existing_merge_validation_retry(self):
        code = P._visual_review_error_code(AiError("Krok 2 pominął przypięty kadr."), phase="merge_validation")
        self.assertEqual(code, "merge_validation")
        self.assertIn(code, P.VISUAL_REVIEW_RETRY_REASON_CODES)


class SchemaTests(unittest.TestCase):
    def test_no_protection_is_identical_to_before(self):
        package = package_of(6)
        plain = P._visual_review_response_schema(package, min_items=2, max_items=5, min_drop=1)
        self.assertEqual(plain, P._visual_review_response_schema(package, min_items=2, max_items=5, min_drop=1, protected_aliases=None))
        self.assertEqual(plain, P._visual_review_response_schema(package, min_items=2, max_items=5, min_drop=1, protected_aliases=[]))
        self.assertEqual(plain["properties"]["dropped_aliases"]["items"]["enum"], [f"C{i:02d}" for i in range(1, 7)])

    def test_protected_alias_is_removed_from_drop_enum(self):
        schema = P._visual_review_response_schema(package_of(6), min_items=2, max_items=5, min_drop=1, protected_aliases=["C02", "C05"])
        dropped = schema["properties"]["dropped_aliases"]
        self.assertNotIn("C02", dropped["items"]["enum"])
        self.assertNotIn("C05", dropped["items"]["enum"])
        self.assertLessEqual(dropped["minItems"], dropped["maxItems"])
        self.assertGreaterEqual(schema["properties"]["scenes"]["minItems"], 2)

    def test_scenes_minimum_covers_all_protected(self):
        schema = P._visual_review_response_schema(package_of(6), min_items=1, max_items=5, min_drop=0, protected_aliases=["C01", "C02", "C03"])
        self.assertEqual(schema["properties"]["scenes"]["minItems"], 3)
        self.assertEqual(schema["properties"]["scenes"]["maxItems"], 5)

    def test_all_candidates_protected_never_gives_empty_enum(self):
        package = package_of(3)
        schema = P._visual_review_response_schema(package, min_items=1, max_items=3, min_drop=0, protected_aliases=["C01", "C02", "C03"])
        dropped = schema["properties"]["dropped_aliases"]
        self.assertEqual(dropped["maxItems"], 0)
        self.assertNotIn("enum", dropped["items"])

    def test_protected_count_above_max_is_rejected(self):
        with self.assertRaises(AiError):
            P._visual_review_response_schema(package_of(6), min_items=1, max_items=2, min_drop=0, protected_aliases=["C01", "C02", "C03"])


class MergeProtectionTests(unittest.TestCase):
    def setUp(self):
        self.package = package_of(4)
        self.stage_one = [scene(i, f"{i:012x}") for i in range(1, 5)]

    def merge(self, response, protected=None):
        return P._merge_visual_review_items(
            response, self.package, self.stage_one, min_items=1, max_items=4, protected_aliases=protected,
        )

    def scenes(self, aliases):
        return {"scenes": [{"alias": a, "caption": "x"} for a in aliases], "dropped_aliases": [], "silent_aliases": []}

    def test_dropping_a_protected_alias_is_rejected(self):
        response = self.scenes(["C01", "C03", "C04"])
        response["dropped_aliases"] = ["C02"]
        with self.assertRaises(AiError):
            self.merge(response, protected=["C02"])

    def test_omitting_a_protected_alias_from_scenes_is_rejected(self):
        with self.assertRaises(AiError):
            self.merge(self.scenes(["C01", "C03", "C04"]), protected=["C02"])

    def test_valid_response_keeps_protected_alias(self):
        merged = self.merge(self.scenes(["C01", "C02", "C04"]), protected=["C02"])
        self.assertEqual(len(merged), 3)

    def test_no_protection_behaves_as_before(self):
        self.assertEqual(len(self.merge(self.scenes(["C03"]))), 1)


class TrimFallbackTests(unittest.TestCase):
    def scenes(self, count):
        return {"title": "T", "scenes": [scene(i, f"{i:012x}") for i in range(1, count + 1)]}

    def ids(self, result):
        return [s["photo_id"] for s in result["scenes"]]

    def test_no_protection_is_unchanged(self):
        base = P._trim_storyboard_to_limit(self.scenes(10), 5)
        self.assertEqual(base, P._trim_storyboard_to_limit(self.scenes(10), 5, protected_photo_ids=None))
        self.assertEqual(base, P._trim_storyboard_to_limit(self.scenes(10), 5, protected_photo_ids=set()))

    def test_protected_middle_scene_is_kept_in_order(self):
        protected = {f"{5:012x}"}
        result = P._trim_storyboard_to_limit(self.scenes(10), 5, protected_photo_ids=protected)
        self.assertEqual(len(result["scenes"]), 5)
        self.assertIn(f"{5:012x}", self.ids(result))
        self.assertEqual([s["scene_order"] for s in result["scenes"]], [1, 2, 3, 4, 5])
        self.assertEqual(self.ids(result), sorted(self.ids(result), key=lambda pid: int(pid, 16)))

    def test_protected_fit_keeps_all_and_gives_free_slots_to_opening_and_finale(self):
        protected = {f"{4:012x}", f"{5:012x}"}
        result = P._trim_storyboard_to_limit(self.scenes(10), 4, protected_photo_ids=protected)
        ids = self.ids(result)
        self.assertEqual(len(ids), 4)
        self.assertTrue(protected <= set(ids))
        self.assertIn(f"{1:012x}", ids)
        self.assertIn(f"{10:012x}", ids)

    def test_protected_overflow_returns_exactly_max_evenly(self):
        protected = {f"{i:012x}" for i in range(1, 9)}
        result = P._trim_storyboard_to_limit(self.scenes(10), 4, protected_photo_ids=protected)
        self.assertEqual(len(result["scenes"]), 4)
        self.assertTrue(set(self.ids(result)) <= protected)

    def test_protected_ids_absent_from_draft_fall_back_to_old_behaviour(self):
        old = P._trim_storyboard_to_limit(self.scenes(10), 5)
        self.assertEqual(old, P._trim_storyboard_to_limit(self.scenes(10), 5, protected_photo_ids={"ffffffffffff"}))


class PackagePinTests(unittest.TestCase):
    def build(self, count, pins, max_candidates):
        scenes = [{"scene_type": "photo", "photo_id": f"{i:012x}", "scene_order": i} for i in range(1, count + 1)]
        media = {f"{i:012x}": {"photo_id": f"{i:012x}", "media_type": "photo"} for i in range(1, count + 1)}
        return build_visual_review_package(
            scenes, media, {}, max_candidates=max_candidates, thumbnail_px=64,
            photo_bytes_loader=lambda m: None, video_bytes_loader=lambda m: None,
            pinned_photo_ids=pins,
        )

    def test_no_pins_is_first_n_in_order(self):
        package = self.build(8, None, 3)
        self.assertEqual([c.photo_id for c in package.candidates], [f"{i:012x}" for i in range(1, 4)])

    def test_pins_are_kept_and_free_slots_filled_in_order(self):
        package = self.build(8, [f"{7:012x}"], 3)
        ids = [c.photo_id for c in package.candidates]
        self.assertIn(f"{7:012x}", ids)
        self.assertEqual(len(ids), 3)
        self.assertEqual(ids, [f"{1:012x}", f"{2:012x}", f"{7:012x}"])

    def test_pins_alone_over_limit_are_evenly_subsampled(self):
        pins = [f"{i:012x}" for i in range(1, 7)]
        package = self.build(8, pins, 3)
        ids = [c.photo_id for c in package.candidates]
        self.assertEqual(len(ids), 3)
        self.assertTrue(set(ids) <= set(pins))
        self.assertEqual(ids, sorted(ids))


# ---- run_storyboard integration (fake Gemini) -------------------------------------------------

class FakeModels:
    def __init__(self, generate):
        self._generate = generate

    def generate_content(self, **kwargs):
        return self._generate(kwargs)


class FakeClient:
    def __init__(self, generate):
        self.models = FakeModels(generate)


def reply(payload):
    return SimpleNamespace(text=json.dumps(payload))


class PinnedRunTests(unittest.TestCase):
    def setUp(self):
        P._THINKING_REJECTED.clear()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.folder = self.root / "project"
        (self.folder / "previews").mkdir(parents=True)
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "model: models/test-model\nstoryboard_visual_review: true\nstoryboard_visual_max_candidates: 40\n"
            "storyboard_oversample_extra: 1\nmax_retries: 0\nmin_scenes: 1\nmax_scenes: 35\n",
            encoding="utf-8",
        )
        self.ids = [f"{index:012x}" for index in range(1, 7)]
        photos = []
        for index, photo_id in enumerate(self.ids, start=1):
            Image.new("RGB", (40, 30), (index * 30, 90, 120)).save(self.folder / "previews" / f"{photo_id}.jpg")
            photos.append({"photo_id": photo_id, "relative_path": f"day/{index}.jpg", "preview_path": f"previews/{photo_id}.jpg",
                           "taken_at": None, "folder_tags": [], "media_type": "photo", "place_label": ""})
        (self.folder / "manifest.json").write_text(json.dumps({
            "schema_version": MANIFEST_SCHEMA, "project_id": "trip", "source_root": "photos", "photos": photos,
        }), encoding="utf-8")
        (self.folder / "vision_notes.json").write_text(json.dumps({
            "schema_version": VISION_NOTES_SCHEMA,
            "photos": [{"photo_id": pid, "taken_at": None, "folder_tags": [], "place_label": "",
                        "vision_notes": f"Widok nr {i} z ludźmi."} for i, pid in enumerate(self.ids, start=1)],
        }), encoding="utf-8")
        self.set_pins([])
        usage_log.set_sink(lambda line: None)
        usage_log.reset_session()
        self.addCleanup(usage_log.set_sink, None)
        self.stage_one_prompts: list[str] = []
        self.stage_two_contexts: list[str] = []

    def set_pins(self, pins):
        (self.folder / "moments.json").write_text(json.dumps({
            "schema_version": MOMENTS_SCHEMA, "episodes": [], "pinned_photo_ids": list(pins),
        }), encoding="utf-8")

    def run_with(self, *, stage_one_ids, stage_two, feedback=None):
        def generate(kwargs):
            contents = kwargs["contents"]
            if isinstance(contents, str):
                self.stage_one_prompts.append(contents)
                return reply({"title": "Wyjazd", "story_plan": [{"beat_index": 1, "title": "Start", "moment_ids": [], "note": "Początek."}],
                              "scenes": [{"scene_order": i, "photo_id": pid, "caption": f"Podpis {i}", "duration_s": 4.5,
                                          "uncertain": False, "facts_used": []} for i, pid in enumerate(stage_one_ids, start=1)]})
            text = contents[0].text
            self.stage_two_contexts.append(text)
            return reply(stage_two(text, len(stage_one_ids), len(self.stage_two_contexts)))

        self.output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="test-key"):
            return run_storyboard(
                "trip", config_path=self.config, facts_path=None, project_dir=self.folder, execute=True,
                client=FakeClient(generate), stream=self.output, location_context=None, feedback=feedback,
                min_scenes=1, max_scenes=35, force=True,
            )

    def stored(self):
        return json.loads((self.folder / "storyboard.json").read_text(encoding="utf-8"))

    @classmethod
    def all_kept(cls, text, count, dropped=()):
        """Keep every candidate except one unprotected alias: oversampling asks Step 2 to drop at least one."""
        pinned = set(cls.pinned_aliases(text))
        aliases = [f"C{i:02d}" for i in range(1, count + 1)]
        extra = [a for a in reversed(aliases) if a not in pinned and a not in dropped][:1]
        drop = list(dropped) + extra
        kept = [a for a in aliases if a not in drop]
        return {"dropped_aliases": drop, "story_threads": [], "silent_aliases": [],
                "scenes": [{"alias": a, "caption": "Opis"} for a in kept]}

    @staticmethod
    def pinned_aliases(text):
        match = re.search(r'"pinned_aliases":(\[[^\]]*\])', text)
        return json.loads(match.group(1)) if match else []

    def test_zero_pins_adds_no_pin_key_or_pin_diagnostics(self):
        self.run_with(stage_one_ids=self.ids, stage_two=lambda t, n, k: self.all_kept(t, n))
        self.assertNotIn("pinned_photo_ids", self.stage_one_prompts[0])
        self.assertNotIn("pinned_aliases", self.stage_two_contexts[0])
        visual = self.stored()["visual_review"]
        self.assertFalse([key for key in visual if key.startswith("pinned_")])

    def test_pins_reach_stage_one_payload_for_a_new_storyboard(self):
        self.set_pins([self.ids[1], self.ids[4]])
        self.run_with(stage_one_ids=self.ids, stage_two=lambda t, n, k: self.all_kept(t, n))
        payload = json.loads(re.search(r'JSON wejściowy:\n(.*)$', self.stage_one_prompts[0], re.S).group(1))
        self.assertEqual(payload["pinned_photo_ids"], [self.ids[1], self.ids[4]])
        self.assertIn("PRZYPIĘTE KADRY", self.stage_one_prompts[0])

    def test_feedback_edit_never_uses_pins(self):
        self.set_pins([self.ids[1]])
        (self.folder / "storyboard.json").write_text(json.dumps({
            "title": "Wyjazd", "scenes": [scene(i, pid) for i, pid in enumerate(self.ids, start=1)],
            "story_plan": [{"beat_index": 1, "title": "Start", "moment_ids": [], "note": "Początek."}],
            "pace": "naturalne", "ordering_mode": "auto", "narrator_mode": "auto", "narrator_voice": "impersonal",
        }), encoding="utf-8")
        with patch("photo_inventory.ai.pipeline.classify_feedback_edit", return_value=("full", None)):
            self.run_with(stage_one_ids=self.ids, stage_two=lambda t, n, k: self.all_kept(t, n), feedback="Zmień kolejność scen.")
        self.assertTrue(self.stage_one_prompts)
        for prompt in self.stage_one_prompts:
            self.assertNotIn("pinned_photo_ids", prompt)
            self.assertNotIn("PRZYPIĘTE KADRY", prompt)
        for context in self.stage_two_contexts:
            self.assertNotIn("pinned_aliases", context)
        self.assertFalse([key for key in self.stored().get("visual_review", {}) if key.startswith("pinned_")])

    def test_stage_one_omitting_a_pin_is_reported_and_never_synthesized(self):
        self.set_pins([self.ids[1], self.ids[4]])
        self.run_with(stage_one_ids=[pid for pid in self.ids if pid != self.ids[4]],
                      stage_two=lambda t, n, k: self.all_kept(t, n))
        visual = self.stored()["visual_review"]
        self.assertEqual(visual["pinned_in_pool_count"], 2)
        self.assertEqual(visual["pinned_missing_after_stage1"], 1)
        self.assertEqual(visual["pinned_kept_count"], 1)
        self.assertNotIn(self.ids[4], [s.get("photo_id") for s in self.stored()["scenes"]])

    def test_pin_dropped_by_stage_two_is_retried_once_and_then_kept(self):
        self.set_pins([self.ids[1], self.ids[4]])
        def stage_two(text, n, call):
            if call == 1:
                pinned = self.pinned_aliases(text)
                return self.all_kept(text, n, dropped=[pinned[0]])
            return self.all_kept(text, n)
        self.run_with(stage_one_ids=self.ids, stage_two=stage_two)
        visual = self.stored()["visual_review"]
        self.assertEqual(visual["retries"], 1)
        self.assertFalse(visual["fallback"])
        self.assertEqual(visual["pinned_protected_count"], 2)
        self.assertEqual(visual["pinned_kept_count"], 2)

    def test_pins_survive_fallback_when_stage_two_never_succeeds(self):
        self.set_pins([self.ids[1], self.ids[4]])
        def stage_two(text, n, call):
            pinned = self.pinned_aliases(text)
            return self.all_kept(text, n, dropped=[pinned[0]])
        self.run_with(stage_one_ids=self.ids, stage_two=stage_two)
        visual = self.stored()["visual_review"]
        self.assertTrue(visual["fallback"])
        self.assertEqual(visual["pinned_kept_count"], 2)
        self.assertIn(self.ids[1], [s.get("photo_id") for s in self.stored()["scenes"]])



if __name__ == "__main__":
    unittest.main()
