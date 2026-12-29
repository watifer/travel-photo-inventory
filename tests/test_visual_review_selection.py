"""Offline checks for Step 2 selection on an over-sampled pool (PR #62).

The selection limit is deterministic (no API call, no Python cut by moment_id). The model gets the budget in the
schema (dropped_aliases, scenes.maxItems) and in the prompt; scenes stay the only source of truth for the storyboard.
"""
from __future__ import annotations

import types
import unittest
from types import SimpleNamespace

from photo_inventory.ai import pipeline as P
from tests import test_project_ai as TPA
from tests.test_silence_budget import package_with


def candidate(index: int, *, moment_id: str | None, media_type: str = "photo"):
    alias = f"C{index:02d}"
    return SimpleNamespace(
        alias=alias, photo_id=f"{index:012x}", media_type=media_type, has_image=True,
        image_bytes=b"\xff\xd8\xff\xd9", moment_id=moment_id, vision_notes="",
        scene={"scene_type": media_type, "photo_id": f"{index:012x}", "scene_order": index, "caption": "x"},
        media={"taken_at": f"2026-06-0{1 + index % 8}T10:00:00", "place_label": ""},
    )


def package_from(candidates):
    candidates = tuple(candidates)
    return SimpleNamespace(
        candidates=candidates,
        photo_id_to_alias={c.photo_id: c.alias for c in candidates},
    )


class SelectionLimitsTests(unittest.TestCase):
    def limits(self, **kwargs):
        defaults = {"candidate_count": 0, "review_min_items": 1, "review_max_items": 1, "oversample_extra": 0, "oversampled": False}
        defaults.update(kwargs)
        return P._visual_review_selection_limits(**defaults)

    def test_no_oversampling_keeps_review_max_and_drops_only_the_excess(self):
        self.assertEqual(self.limits(candidate_count=10, review_min_items=4, review_max_items=10, oversample_extra=6, oversampled=False), (10, 0))
        self.assertEqual(self.limits(candidate_count=10, review_min_items=4, review_max_items=8, oversample_extra=0, oversampled=True), (8, 2))

    def test_pool_at_or_below_review_min_is_not_trimmed(self):
        self.assertEqual(self.limits(candidate_count=12, review_min_items=12, review_max_items=12, oversample_extra=6, oversampled=True), (12, 0))
        self.assertEqual(self.limits(candidate_count=9, review_min_items=12, review_max_items=9, oversample_extra=6, oversampled=True), (9, 0))

    def test_typical_oversampled_pool_spends_the_surplus(self):
        self.assertEqual(self.limits(candidate_count=24, review_min_items=12, review_max_items=24, oversample_extra=6, oversampled=True), (18, 6))

    def test_small_surplus_never_goes_below_review_min(self):
        self.assertEqual(self.limits(candidate_count=15, review_min_items=12, review_max_items=15, oversample_extra=6, oversampled=True), (12, 3))

    def test_review_max_below_pool_size_is_the_binding_ceiling(self):
        # target_max minus title cards is 16: the surplus alone would allow 18, but the ceiling wins.
        self.assertEqual(self.limits(candidate_count=24, review_min_items=10, review_max_items=16, oversample_extra=6, oversampled=True), (16, 8))
        self.assertEqual(self.limits(candidate_count=24, review_min_items=10, review_max_items=20, oversample_extra=6, oversampled=True), (18, 6))

    def test_guard_when_review_max_is_below_review_min(self):
        # The caller skips Step 2 in this case; the helper still returns a consistent pair.
        effective, drop = self.limits(candidate_count=10, review_min_items=12, review_max_items=9, oversample_extra=2, oversampled=True)
        self.assertEqual((effective, drop), (9, 1))

    def test_zero_or_negative_extra_is_not_oversampling(self):
        self.assertEqual(self.limits(candidate_count=24, review_min_items=12, review_max_items=24, oversample_extra=0, oversampled=True), (24, 0))


class SchemaSelectionTests(unittest.TestCase):
    def test_dropped_aliases_is_the_first_planning_field_with_bounds(self):
        package = package_with(24)
        schema = P._visual_review_response_schema(package, min_items=12, max_items=18, min_drop=6)
        self.assertEqual(schema["propertyOrdering"], ["dropped_aliases", "story_threads", "silent_aliases", "scenes"])
        self.assertEqual(schema["required"], ["dropped_aliases", "story_threads", "silent_aliases", "scenes"])
        dropped = schema["properties"]["dropped_aliases"]
        self.assertEqual(dropped["minItems"], 6)
        self.assertEqual(dropped["maxItems"], 12)  # 24 candidates minus min_items 12
        self.assertEqual(dropped["items"]["enum"], [f"C{i:02d}" for i in range(1, 25)])

    def test_scenes_are_narrowed_and_silence_cap_follows_the_narrowed_ceiling(self):
        schema = P._visual_review_response_schema(package_with(24), min_items=12, max_items=18, min_drop=6)
        self.assertEqual(schema["properties"]["scenes"]["minItems"], 12)
        self.assertEqual(schema["properties"]["scenes"]["maxItems"], 18)
        self.assertEqual(schema["properties"]["silent_aliases"]["maxItems"], 2)  # floor(18 * 0.15)

    def test_default_min_drop_keeps_old_callers_working(self):
        schema = P._visual_review_response_schema(package_with(8), min_items=2, max_items=8)
        self.assertEqual(schema["properties"]["dropped_aliases"]["minItems"], 0)
        self.assertEqual(schema["properties"]["dropped_aliases"]["maxItems"], 6)

    def test_video_pool_cannot_drop_below_minimum(self):
        schema = P._visual_review_response_schema(package_with(3, videos=5), min_items=4, max_items=6, min_drop=50)
        self.assertLessEqual(schema["properties"]["dropped_aliases"]["minItems"], 4)  # clamped to 8 - 4


class PromptSelectionTests(unittest.TestCase):
    LIMITS = {"candidates": 7, "min_keep": 3, "max_keep": 5, "min_drop": 2, "oversampled": True}

    def contents(self, candidates, limits=LIMITS):
        package = package_from(candidates)
        parts = P._storyboard_visual_review_contents(
            package, facts=SimpleNamespace(text="Fakty."), topic="podróż", tone="ciepło", concept=None,
            stage_one={"title": "Test", "scenes": []}, answers="", ordering_mode="auto", focus_person=None,
            narrator_mode="auto", narrator_voice="impersonal", participants=None, pace="naturalne",
            narration_mode="voiceover", min_scenes=3, max_scenes=5, style_examples=[], selection_limits=limits,
        )
        return [part.text for part in parts if isinstance(getattr(part, "text", None), str)]

    def test_budget_leads_the_prompt_and_is_in_the_context(self):
        texts = self.contents([candidate(i, moment_id="moment-001") for i in range(1, 8)])
        instructions = texts[0]
        self.assertTrue(instructions.startswith("BUDŻET SELEKCJI"))
        self.assertIn("pula 7 kandydatów jest celowo nadpróbkowana", instructions)
        self.assertIn("Zostaw od 3 do 5", instructions)
        self.assertIn("odrzuć co najmniej 2 (min_drop)", instructions)
        self.assertIn('"selection_budget":{"candidates":7,"min_keep":3,"max_keep":5,"min_drop":2}', instructions)

    def test_moment_counter_is_added_only_for_repeated_moments(self):
        candidates = [candidate(1, moment_id="moment-006"), candidate(2, moment_id="moment-006"), candidate(3, moment_id=None),
                      candidate(4, moment_id="moment-007")]
        text = "\n".join(self.contents(candidates))
        self.assertIn("[C01] data=", text)
        self.assertIn("moment=moment-006 (1/2)", text)
        self.assertIn("moment=moment-006 (2/2)", text)
        self.assertIn("moment=moment-007", text)
        self.assertNotIn("moment=moment-007 (1/1)", text)

    def test_selection_instruction_does_not_forbid_same_place_shots(self):
        instructions = self.contents([candidate(i, moment_id=None) for i in range(1, 8)])[0]
        self.assertIn("Sama zgodność nazwy miejsca nie jest powodem do odrzucenia", instructions)
        self.assertIn("nie ucinaj początku ani końca podróży", instructions)
        self.assertIn("Aliasów z dropped_aliases nie umieszczaj w scenes, story_threads ani silent_aliases", instructions)
        self.assertNotIn("zakazane", instructions.casefold())

    def test_without_limits_the_prompt_has_no_budget_block(self):
        texts = self.contents([candidate(i, moment_id=None) for i in range(1, 4)], limits=None)
        self.assertFalse(texts[0].startswith("BUDŻET SELEKCJI"))
        self.assertNotIn("selection_budget", texts[0])


class MergeSelectionTests(unittest.TestCase):
    def setUp(self):
        self.package = package_from([candidate(i, moment_id=None) for i in range(1, 5)])
        self.stage_one = [dict(c.scene, caption="Etap pierwszy") for c in self.package.candidates]

    def test_response_without_dropped_aliases_still_merges(self):
        response = {"story_threads": [], "silent_aliases": [], "scenes": [
            {"alias": "C01", "caption": "Pierwsze ujęcie."}, {"alias": "C03", "caption": "Trzecie ujęcie."},
            {"alias": "C04", "caption": "Ostatnie ujęcie."}]}
        merged = P._merge_visual_review_items(response, self.package, self.stage_one, min_items=3, max_items=3)
        self.assertEqual([scene["caption"] for scene in merged], ["Pierwsze ujęcie.", "Trzecie ujęcie.", "Ostatnie ujęcie."])

    def test_alias_listed_as_dropped_but_kept_in_scenes_is_not_an_error(self):
        response = {"dropped_aliases": ["C02"], "story_threads": [], "silent_aliases": [], "scenes": [
            {"alias": "C01", "caption": "Pierwsze ujęcie."}, {"alias": "C02", "caption": "Mimo listy zostaje."},
            {"alias": "C04", "caption": "Ostatnie ujęcie."}]}
        merged = P._merge_visual_review_items(response, self.package, self.stage_one, min_items=3, max_items=3)
        self.assertEqual([scene["photo_id"] for scene in merged], [self.package.candidates[i].photo_id for i in (0, 1, 3)])


class EndToEndSelectionSchemaTests(unittest.TestCase):
    """Real run_storyboard on the offline fixture: 5 photos, extra 2 -> review ceiling 3, drop 2."""

    HELPERS = ("write_project", "_run_step_two_responses", "_write_visual_review_config", "_valid_step_two_response", "_stage_one_visual_story")

    def setUp(self):
        P._THINKING_REJECTED.clear()
        TPA.AiPipelineTests.setUp(self)
        self.addCleanup(self.temporary.cleanup)
        for name in self.HELPERS:
            attr = TPA.AiPipelineTests.__dict__[name]
            setattr(self, name, attr.__func__ if isinstance(attr, staticmethod) else types.MethodType(attr, self))

    def test_schema_sent_to_the_model_carries_the_drop_budget(self):
        _result, client, _output = self._run_step_two_responses([self._valid_step_two_response()])
        review = next(call for call in client.models.calls if not isinstance(call["contents"], str))
        schema = review["config"].response_json_schema
        self.assertEqual(schema["properties"]["dropped_aliases"]["minItems"], 2)
        self.assertEqual(schema["properties"]["dropped_aliases"]["maxItems"], 3)
        self.assertEqual(schema["properties"]["scenes"]["maxItems"], 3)
        self.assertEqual(schema["properties"]["scenes"]["minItems"], 2)


if __name__ == "__main__":
    unittest.main()
