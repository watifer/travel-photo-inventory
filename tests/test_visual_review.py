from __future__ import annotations

import re
import tempfile
import unittest
import warnings
from pathlib import Path

from PIL import Image

from photo_inventory.ai.client import AiError
from photo_inventory.ai.config import load_ai_config, load_storyboard_style_examples
from photo_inventory.ai.pipeline import VISUAL_REVIEW_ANSWERS_MAX_CHARS, VISUAL_REVIEW_FACTS_MAX_CHARS
from photo_inventory.ai.style_metrics import CATALOG_PHRASES, caption_stems
from photo_inventory.ai.visual_review import (
    _encode_thumbnail_jpeg,
    build_visual_review_package,
)


def _jpeg_bytes(size: tuple[int, int], *, orientation: int | None = None) -> bytes:
    from io import BytesIO

    image = Image.new("RGB", size, (120, 80, 40))
    try:
        exif = Image.Exif()
        if orientation is not None:
            exif[274] = orientation
        buffer = BytesIO()
        image.save(buffer, format="JPEG", exif=exif)
        return buffer.getvalue()
    finally:
        image.close()


class StoryboardVisualConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = self.root / "config.yaml"

    def tearDown(self):
        self.temp.cleanup()

    def write_config(self, additions: str = "") -> None:
        self.config.write_text("model: models/mock-model\n" + additions, encoding="utf-8")

    def test_visual_review_settings_have_requested_defaults(self):
        self.write_config()
        config = load_ai_config(self.config)
        self.assertTrue(config.storyboard_visual_review)
        self.assertEqual(config.storyboard_visual_max_candidates, 40)
        self.assertEqual(config.storyboard_visual_thumbnail_px, 512)
        self.assertEqual(config.storyboard_oversample_extra, 6)

    def test_visual_review_prompt_input_limits_are_named_and_explicit(self):
        self.assertEqual(VISUAL_REVIEW_FACTS_MAX_CHARS, 8000)
        self.assertEqual(VISUAL_REVIEW_ANSWERS_MAX_CHARS, 1200)

    def test_visual_review_boolean_requires_a_yaml_boolean(self):
        for invalid in ("storyboard_visual_review: 1\n", "storyboard_visual_review: 'true'\n"):
            with self.subTest(invalid=invalid):
                self.write_config(invalid)
                with self.assertRaisesRegex(AiError, "storyboard_visual_review"):
                    load_ai_config(self.config)
        self.write_config("storyboard_visual_review: false\n")
        self.assertFalse(load_ai_config(self.config).storyboard_visual_review)

    def test_visual_integer_settings_reject_bool_wrong_type_and_values_below_one(self):
        for name in (
            "storyboard_visual_max_candidates",
            "storyboard_visual_thumbnail_px",
            "storyboard_oversample_extra",
        ):
            for value in ("true", "0", "-1", "1.5", "'2'"):
                with self.subTest(name=name, value=value):
                    self.write_config(f"{name}: {value}\n")
                    with self.assertRaisesRegex(AiError, name):
                        load_ai_config(self.config)

    def test_thumbnail_setting_cannot_exceed_the_512px_privacy_and_cost_ceiling(self):
        self.write_config("storyboard_visual_thumbnail_px: 513\n")
        with self.assertRaisesRegex(AiError, "storyboard_visual_thumbnail_px"):
            load_ai_config(self.config)

    def test_visual_integer_settings_accept_positive_integers(self):
        self.write_config(
            "storyboard_visual_max_candidates: 41\n"
            "storyboard_visual_thumbnail_px: 320\n"
            "storyboard_oversample_extra: 7\n"
        )
        config = load_ai_config(self.config)
        self.assertEqual(config.storyboard_visual_max_candidates, 41)
        self.assertEqual(config.storyboard_visual_thumbnail_px, 320)
        self.assertEqual(config.storyboard_oversample_extra, 7)

    def test_packaged_style_examples_are_neutral_grounded_varied_and_silence_balanced(self):
        self.write_config()
        config = load_ai_config(self.config)
        self.assertIsNone(config.storyboard_style_examples_path)
        examples = load_storyboard_style_examples(config.storyboard_style_examples_path)
        self.assertEqual(len(examples), 3)
        frame_counts = [len(example["frames"]) for example in examples]
        self.assertTrue(all(3 <= count <= 4 for count in frame_counts))
        frame_count = sum(frame_counts)
        self.assertTrue(9 <= frame_count <= 11)
        silent_positions = [
            tuple(index for index, frame in enumerate(example["frames"]) if frame["silent"])
            for example in examples
        ]
        silent_count = sum(len(positions) for positions in silent_positions)
        silent_ratio = silent_count / frame_count
        self.assertEqual(silent_count, 1, "one silent frame (about 10%) teaches the rare breathing pause")
        self.assertLessEqual(silent_ratio, 0.15, f"silent frame ratio was {silent_ratio:.3f}")
        self.assertGreater(len(set(silent_positions)), 1, "silence must not occupy the same position in every example")
        note_count = sum("user_note" in example for example in examples)
        self.assertGreaterEqual(note_count, 1)
        self.assertLess(note_count, len(examples))
        self.assertEqual(examples[0]["label"], "Przesiadka przed promem")
        self.assertEqual(
            examples[0]["user_note"],
            "Przesiadka o piątej rano; na pierwszy prom czekaliśmy prawie godzinę w mżawce.",
        )
        self.assertEqual(examples[1]["label"], "Przejście przez wąwóz")
        self.assertNotIn("user_note", examples[1])

        captions = []
        text_values = []
        frame_overlaps = []
        for example in examples:
            text_values.append(example["label"])
            if "user_note" in example:
                text_values.append(example["user_note"])
            for frame in example["frames"]:
                self.assertLess(list(frame).index("silent"), list(frame).index("caption"))
                self.assertEqual(frame["caption"] == "", frame["silent"])
                text_values.append(frame["visual_context"])
                caption = frame["caption"]
                if not caption:
                    continue
                captions.append(caption)
                text_values.append(caption)
                caption_tokens = set(caption_stems(caption))
                context_tokens = set(caption_stems(frame["visual_context"]))
                frame_overlaps.append(len(caption_tokens & context_tokens) / len(caption_tokens))

        self.assertTrue(all(4 <= len(caption.split()) <= 8 for caption in captions))
        self.assertEqual(len({caption.casefold() for caption in captions}), len(captions))
        self.assertEqual(len({caption.split()[0].casefold() for caption in captions}), len(captions))
        self.assertTrue(frame_overlaps)
        self.assertLessEqual(sum(frame_overlaps) / len(frame_overlaps), 0.25)
        self.assertTrue(all(overlap <= 0.35 for overlap in frame_overlaps))

        for value in text_values:
            for sentence in re.split(r"(?<=[.!?])\s+", value.strip()):
                words = re.findall(r"\b[^\W\d_]+\b", sentence, flags=re.UNICODE)
                self.assertFalse(
                    any(word[0].isupper() for word in words[1:]),
                    f"unexpected proper-name capitalization in: {sentence!r}",
                )

        source = (Path(__file__).parents[1] / "photo_inventory" / "ai" / "style_examples.yaml").read_text(encoding="utf-8")
        self.assertNotRegex(
            source,
            r"(?i)\b(?:oman|muscat|masqat|nizwa|salalah|pustyn|wielbł|baobab|wrak|4x4|offroad|kokos|bugenwill|polar)",
        )
        self.assertNotRegex(source, r"(?i)\b(?:światł|świetl|drog[aęiąu]|drodz|cisz[aęyu]|wytchnien)")
        for phrase in CATALOG_PHRASES:
            self.assertNotIn(phrase.casefold(), source.casefold())

    def test_style_example_override_resolves_relative_to_config_and_loads(self):
        custom = self.root / "custom-style.yaml"
        custom.write_text(
            "version: 1\nexamples:\n"
            "  - label: Ręczne\n    user_note: Spokojny spacer.\n    frames:\n"
            "      - visual_context: Jasna fasada przy ulicy.\n        silent: false\n        caption: Fasada odbija poranne światło.\n"
            "      - visual_context: Cień na chodniku.\n        silent: true\n        caption: ''\n",
            encoding="utf-8",
        )
        self.write_config("storyboard_style_examples_path: custom-style.yaml\n")
        config = load_ai_config(self.config)
        self.assertEqual(config.storyboard_style_examples_path, str(custom.resolve()))
        examples = load_storyboard_style_examples(config.storyboard_style_examples_path)
        self.assertEqual([item["label"] for item in examples], ["Ręczne"])
        self.assertEqual(examples[0]["user_note"], "Spokojny spacer.")
        self.assertEqual(examples[0]["frames"][1]["caption"], "")

    def test_missing_style_example_override_warns_and_falls_back_to_package_default(self):
        default = load_storyboard_style_examples()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            fallback = load_storyboard_style_examples(self.root / "missing-style.yaml")
        self.assertEqual(fallback, default)
        self.assertTrue(any("używam wbudowanych przykładów" in str(item.message) for item in seen))


class VisualReviewPackageTests(unittest.TestCase):
    def _build(self, scenes, media, *, photo_loader=None, video_loader=None, notes=None, limit=40, px=512, moments=None):
        photo_loader = photo_loader or (lambda _media: _jpeg_bytes((1200, 800)))
        video_loader = video_loader or (lambda _media: _jpeg_bytes((900, 400)))
        return build_visual_review_package(
            scenes,
            media,
            notes or {},
            max_candidates=limit,
            thumbnail_px=px,
            photo_bytes_loader=photo_loader,
            video_bytes_loader=video_loader,
            moment_by_photo_id=moments,
        )

    def test_aliases_are_deterministic_and_title_cards_do_not_consume_slots(self):
        ids = ["000000000001", "000000000002", "000000000003"]
        media = {
            photo_id: {"photo_id": photo_id, "media_type": "photo"}
            for photo_id in ids
        }
        scenes = [
            {"scene_order": 1, "scene_type": "title_card", "photo_id": None},
            {"scene_order": 2, "scene_type": "photo", "photo_id": ids[0]},
            {"scene_order": 3, "scene_type": "photo", "photo_id": ids[1]},
            {"scene_order": 4, "scene_type": "photo", "photo_id": ids[2]},
        ]
        package = self._build(scenes, media, limit=2, moments={ids[0]: "moment-1"})
        self.assertEqual([candidate.alias for candidate in package.candidates], ["C01", "C02"])
        self.assertEqual(package.alias_to_photo_id, {"C01": ids[0], "C02": ids[1]})
        self.assertEqual(package.photo_id_to_alias, {ids[0]: "C01", ids[1]: "C02"})
        self.assertEqual(package.candidates[0].moment_id, "moment-1")
        self.assertEqual(package.thumbnail_count, 2)
        self.assertEqual(package.candidates_without_preview, 0)

    def test_exif_rotation_precedes_resize_and_jpeg_has_no_metadata(self):
        oriented = _encode_thumbnail_jpeg(_jpeg_bytes((1200, 600), orientation=6), 512)
        from io import BytesIO

        with Image.open(BytesIO(oriented)) as thumbnail:
            self.assertEqual(thumbnail.format, "JPEG")
            self.assertEqual(thumbnail.size, (256, 512))
            self.assertLessEqual(max(thumbnail.size), 512)
            self.assertEqual(dict(thumbnail.getexif()), {})
            thumbnail.verify()

    def test_thumbnail_builders_reject_limits_above_512px(self):
        with self.assertRaisesRegex(ValueError, "1–512"):
            _encode_thumbnail_jpeg(_jpeg_bytes((1200, 800)), 513)
        with self.assertRaisesRegex(ValueError, "1–512"):
            self._build([], {}, px=513)

    def test_package_keeps_thumbnail_bytes_in_memory_without_creating_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "previews").mkdir()
            before = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
            photo_id = "000000000001"
            package = self._build(
                [{"scene_type": "photo", "photo_id": photo_id}],
                {photo_id: {"photo_id": photo_id, "media_type": "photo"}},
            )
            after = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
            self.assertEqual(before, after)
            self.assertIsInstance(package.candidates[0].image_bytes, bytes)
            self.assertGreater(package.thumbnails_bytes, 0)
            self.assertGreater(package.thumbnails_kb, 0)

    def test_missing_photo_preview_is_a_text_only_candidate(self):
        photo_id = "000000000001"
        package = self._build(
            [{"scene_type": "photo", "photo_id": photo_id}],
            {photo_id: {"photo_id": photo_id, "media_type": "photo"}},
            photo_loader=lambda _media: (_ for _ in ()).throw(FileNotFoundError()),
            notes={photo_id: "Ścieżka biegnie wzdłuż jasnego muru."},
        )
        self.assertFalse(package.candidates[0].has_image)
        self.assertEqual(package.candidates[0].vision_notes, "Ścieżka biegnie wzdłuż jasnego muru.")
        self.assertEqual(package.thumbnail_count, 0)
        self.assertEqual(package.candidates_without_preview, 1)

    def test_unavailable_video_extractor_is_a_text_only_candidate(self):
        video_id = "0000000000ab"
        package = self._build(
            [{"scene_type": "video", "photo_id": video_id}],
            {video_id: {"photo_id": video_id, "media_type": "video"}},
            video_loader=lambda _media: None,
            notes={video_id: "Widać krótki przejazd między budynkami."},
        )
        self.assertFalse(package.candidates[0].has_image)
        self.assertEqual(package.candidates[0].media_type, "video")
        self.assertEqual(package.candidates[0].vision_notes, "Widać krótki przejazd między budynkami.")
        self.assertEqual(package.candidates_without_preview, 1)

    def test_loader_and_decode_failures_are_nonfatal(self):
        photo_id = "000000000001"
        package = self._build(
            [{"scene_type": "photo", "photo_id": photo_id}],
            {photo_id: {"photo_id": photo_id, "media_type": "photo"}},
            photo_loader=lambda _media: b"not an image",
        )
        self.assertFalse(package.candidates[0].has_image)
        self.assertEqual(package.candidates_without_preview, 1)


if __name__ == "__main__":
    unittest.main()
