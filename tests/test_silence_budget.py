"""Offline checks for the Step 2 silence budget: instruction text, silent_aliases maxItems, style example ratio.

The silence cap matches plan_checks: 0-1 empty photo captions up to 12 photos, about 15% above that. Videos never count.
"""
from __future__ import annotations

import re
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

from photo_inventory.ai import pipeline as P
from photo_inventory.ai.config import load_storyboard_style_examples
from tests import test_project_ai as TPA

ROOT = Path(__file__).resolve().parents[1]


def package_with(photos: int, videos: int = 0):
    """Minimal stand-in for VisualReviewPackage: the schema only reads alias and media_type from candidates."""
    candidates = []
    for index in range(1, photos + videos + 1):
        media_type = "photo" if index <= photos else "video"
        alias = f"C{index:02d}"
        candidates.append(SimpleNamespace(
            alias=alias, media_type=media_type, has_image=True, photo_id=f"{index:012x}",
            scene={"scene_type": media_type, "photo_id": f"{index:012x}", "scene_order": index, "caption": "x"},
        ))
    return SimpleNamespace(candidates=tuple(candidates))


def silent_max(photos: int, videos: int = 0, max_items: int | None = None) -> int:
    package = package_with(photos, videos)
    total = len(package.candidates)
    schema = P._visual_review_response_schema(package, min_items=1, max_items=max_items or max(1, total))
    return schema["properties"]["silent_aliases"]["maxItems"]


class SilentAliasesSchemaTests(unittest.TestCase):
    def test_max_items_follows_photo_pool_size(self):
        self.assertEqual(silent_max(0, videos=3, max_items=3), 0, "video-only pool has no photo to silence")
        self.assertEqual(silent_max(2), 0, "first and last photo must keep captions, so two photos allow no silence")
        self.assertEqual(silent_max(8), 1)
        self.assertEqual(silent_max(12), 1)
        self.assertEqual(silent_max(25), 3)
        self.assertEqual(silent_max(35), 5)

    def test_videos_do_not_inflate_silent_limit(self):
        self.assertEqual(silent_max(8, videos=6, max_items=14), 1, "6 videos must not raise the photo-based limit")
        self.assertEqual(silent_max(2, videos=20, max_items=12), 0, "20 videos must not create a silence slot")
        self.assertEqual(silent_max(12, videos=10, max_items=12), 1)

    def test_scene_cap_bounds_the_photo_count_used_for_the_limit(self):
        # 25 photos but at most 3 scenes: plan_checks sees at most 3 kept photos, so the cap is 1, not 3.
        self.assertEqual(silent_max(25, max_items=3), 1)

    def test_helper_matches_the_documented_formula_for_every_pool_size(self):
        for photos in range(0, 80):
            if photos <= 2:
                expected = 0
            elif photos <= 12:
                expected = 1
            else:
                expected = max(1, (photos * 15) // 100)
            self.assertEqual(P._silent_aliases_max_items(photos, photos), expected, photos)


class StepTwoInstructionTests(unittest.TestCase):
    """Reuses the offline Step 2 fixture of test_project_ai (bound helpers, its test methods are not re-run)."""

    HELPERS = ("write_project", "_run_step_two_responses", "_write_visual_review_config", "_valid_step_two_response", "_stage_one_visual_story")

    def setUp(self):
        P._THINKING_REJECTED.clear()
        TPA.AiPipelineTests.setUp(self)
        self.addCleanup(self.temporary.cleanup)
        for name in self.HELPERS:
            attr = TPA.AiPipelineTests.__dict__[name]
            setattr(self, name, attr.__func__ if isinstance(attr, staticmethod) else types.MethodType(attr, self))

    def test_step_two_instruction_asks_for_10_to_15_percent_and_rare_pause(self):
        _result, client, _output = self._run_step_two_responses([self._valid_step_two_response()])
        review_call = next(call for call in client.models.calls if not isinstance(call["contents"], str))
        text = "\n".join(part.text for part in review_call["contents"] if isinstance(getattr(part, "text", None), str))
        self.assertIn("około 10–15% zachowanych zdjęć", text)
        self.assertIn("a przy najwyżej 12 zdjęciach 0–1", text)
        self.assertIn("niezależnie od liczby scen video", text)
        self.assertIn("Wyciszenie to rzadki oddech montażowy", text)
        self.assertIn("Samodzielnych kadrów widokowych nie wyciszaj rutynowo", text)
        self.assertNotIn("25–35%", text)
        self.assertNotIn("oraz samodzielny kadr widokowy", text)
        self.assertIn("nie wybieraj dwóch sąsiadujących zdjęć", text)
        self.assertIn("nie wyciszaj pierwszego ani ostatniego photo", text)
        self.assertIn("Nie wpisuj video do silent_aliases", text)
        self.assertIn("Nie wyciszaj photo niosącego kluczowy fakt", text)
        schema = review_call["config"].response_json_schema
        self.assertEqual(schema["properties"]["silent_aliases"]["maxItems"], 1)  # 5 photos, scenes cap 3


class EmptyCaptionContractTests(unittest.TestCase):
    def test_empty_caption_outside_silent_aliases_stays_empty_and_is_not_generated(self):
        package = package_with(3)
        stage_one = [dict(candidate.scene, caption="Podpis z etapu pierwszego") for candidate in package.candidates]
        response = {
            "story_threads": [],
            "silent_aliases": [],
            "scenes": [
                {"alias": "C01", "caption": "Pierwsze zdjęcie ma podpis."},
                {"alias": "C02", "caption": ""},  # model ignored the rule: no silent alias, empty caption
                {"alias": "C03", "caption": "Ostatnie zdjęcie ma podpis."},
            ],
        }
        merged = P._merge_visual_review_items(response, package, stage_one, min_items=1, max_items=3)
        captions = [scene["caption"] for scene in merged]
        self.assertEqual(captions, ["Pierwsze zdjęcie ma podpis.", "", "Ostatnie zdjęcie ma podpis."])


class StylePackageRatioTests(unittest.TestCase):
    def test_packaged_examples_load_and_keep_one_silent_frame_within_15_percent(self):
        examples = load_storyboard_style_examples(None)  # the packaged file, validated by config.py's loader
        frames = [frame for example in examples for frame in example["frames"]]
        silent = [frame for frame in frames if frame["silent"]]
        self.assertGreaterEqual(len(silent), 1, "keep one silent frame as the breathing-pause example")
        self.assertLessEqual(len(silent) / len(frames), 0.15)
        for frame in frames:
            if not frame["silent"]:
                self.assertTrue(frame["caption"].strip(), "non-silent example frames must carry a caption")
                self.assertTrue(re.search(r"[.!?]$", frame["caption"]), "captions must be closed sentences")
            else:
                self.assertEqual(frame["caption"], "")

    def test_source_file_has_no_stale_silence_share_text(self):
        source = (ROOT / "photo_inventory" / "ai" / "style_examples.yaml").read_text(encoding="utf-8")
        self.assertNotIn("25–35%", source)
        self.assertEqual(source.count("silent: true"), 1)


if __name__ == "__main__":
    unittest.main()
