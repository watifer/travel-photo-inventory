from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from photo_inventory.ai.client import AiError
from photo_inventory.ai.config import load_ai_config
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
