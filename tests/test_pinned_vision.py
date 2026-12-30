"""Offline tests for durable Vision pins (pinned_photo_ids in moments.json).

No network and no real Gemini calls. Technical scores are patched so MMR scenarios are deterministic.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from photo_inventory import candidates as candidates_module
from photo_inventory.ai.client import AiError
from photo_inventory.ai.pipeline import (
    MAX_PINNED_VISION_PHOTOS,
    _THINKING_REJECTED,
    get_pinned_photo_ids,
    run_describe,
    set_pinned_photo_ids,
)
from photo_inventory.candidates import select_vision_candidates, _legacy_select_vision_candidates
from photo_inventory.project_scan import MANIFEST_SCHEMA, MOMENTS_SCHEMA, scan_project


DIMENSIONS = 16


def photo(photo_id: str, index: int, *, media_type: str = "photo") -> dict:
    record = {
        "photo_id": photo_id,
        "relative_path": f"Dzień 1/plik_{index:03d}.{'mp4' if media_type == 'video' else 'jpg'}",
        "folder_tags": ["Dzień podróży"],
        "taken_at": f"2026-04-05T{index // 60:02d}:{index % 60:02d}:00+03:00",
        "dimensions": {"width": 80, "height": 40},
        "orientation": 1,
        "display_orientation": "landscape",
        "gps": {"latitude_decimal_degrees": 23.1, "longitude_decimal_degrees": 56.6, "status": "obecne"},
        "place_label": "Muttrah, Oman",
        "preview_path": f"previews/{photo_id}.jpg",
        "preview_status": "ready",
    }
    if media_type == "video":
        record.update({"media_type": "video", "duration_s": 12.5, "has_audio": True})
    return record


def unit_vector(index: int) -> list[float]:
    """Orthogonal basis vectors: distinct photos have similarity 0 unless the test makes them equal."""
    values = [0.0] * DIMENSIONS
    values[index % DIMENSIONS] = 1.0
    return values


def write_jpeg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 40), (190, 90, 30)).save(path, format="JPEG")


def valid_response(kwargs: dict) -> SimpleNamespace:
    photos = []
    for part in kwargs["contents"]:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.startswith("PHOTO_METADATA "):
            alias = json.loads(text.removeprefix("PHOTO_METADATA "))["alias"]
            photos.append({
                "alias": alias,
                "vision_notes": f"Ujęcie {alias} pokazuje osobną scenę nad wodą, ludzi i światło wieczoru.",
            })
    return SimpleNamespace(text=json.dumps({"photos": photos}))


class FakeModels:
    def __init__(self):
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return valid_response(kwargs)


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


class PinTestCase(unittest.TestCase):
    def setUp(self):
        self._saved_rejected = set(_THINKING_REJECTED)
        _THINKING_REJECTED.clear()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "model: models/mock-model\n"
            "batch_size: 10\n"
            "max_retries: 0\n"
            "describe_max_workers: 1\n"
            "retry_initial_delay_s: 0.1\n"
            "retry_max_delay_s: 0.2\n",
            encoding="utf-8",
        )

    def tearDown(self):
        _THINKING_REJECTED.clear()
        _THINKING_REJECTED.update(self._saved_rejected)
        self.temporary.cleanup()

    def write_manifest(self, photos: list[dict], source: Path | None = None) -> None:
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "project_id": "test-project",
            "source_root": str(source or (self.root / "source")),
            "photos": photos,
        }
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def write_moments(self, document: dict) -> None:
        base = {"schema_version": MOMENTS_SCHEMA, "episodes": [], "vision_photo_ids": []}
        base.update(document)
        (self.project / "moments.json").write_text(json.dumps(base), encoding="utf-8")

    def read_moments(self) -> dict:
        return json.loads((self.project / "moments.json").read_text(encoding="utf-8"))

    def manifest_photos(self) -> list[dict]:
        return json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]

    def run_describe_with(self, client: FakeClient, **kwargs) -> dict:
        arguments = {"execute": True, "client": client, "sleep": lambda _delay: None, "stream": io.StringIO()}
        arguments.update(kwargs)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            return run_describe("test-project", config_path=self.config, project_dir=self.project, **arguments)


class PinApiTests(PinTestCase):
    def setUp(self):
        super().setUp()
        self.photos = [photo(f"{i:012x}", i) for i in range(1, 6)]
        self.video = photo("abcdef000001", 9, media_type="video")
        self.write_manifest([*self.photos, self.video])
        self.all_photos = [*self.photos, self.video]

    def test_set_deduplicates_in_input_order_and_accepts_clips(self):
        self.write_moments({"vision_photo_ids": [self.photos[0]["photo_id"]]})
        ids = [self.photos[3]["photo_id"], self.video["photo_id"], self.photos[3]["photo_id"], self.photos[0]["photo_id"]]
        saved = set_pinned_photo_ids(self.project, self.all_photos, ids)
        self.assertEqual(saved, [self.photos[3]["photo_id"], self.video["photo_id"], self.photos[0]["photo_id"]])
        self.assertEqual(get_pinned_photo_ids(self.project, self.all_photos), saved)

    def test_set_rejects_unknown_id_and_non_string_values(self):
        self.write_moments({})
        with self.assertRaises(AiError):
            set_pinned_photo_ids(self.project, self.all_photos, ["ffffffffffff"])
        for bad in ([True], [1], "abc"):
            with self.subTest(value=bad), self.assertRaises(AiError):
                set_pinned_photo_ids(self.project, self.all_photos, bad)

    def test_limit_is_forty_unique_ids(self):
        many = [photo(f"{i:012x}", i) for i in range(100, 100 + MAX_PINNED_VISION_PHOTOS + 1)]
        self.write_manifest(many)
        self.write_moments({})
        ids = [item["photo_id"] for item in many]
        self.assertEqual(len(set_pinned_photo_ids(self.project, many, ids[:MAX_PINNED_VISION_PHOTOS])), MAX_PINNED_VISION_PHOTOS)
        with self.assertRaises(AiError):
            set_pinned_photo_ids(self.project, many, ids)

    def test_set_never_touches_vision_photo_ids(self):
        chosen = [self.photos[1]["photo_id"], self.photos[2]["photo_id"]]
        self.write_moments({"vision_photo_ids": chosen, "moment_gap_minutes": 42})
        set_pinned_photo_ids(self.project, self.all_photos, [self.photos[4]["photo_id"]])
        document = self.read_moments()
        self.assertEqual(document["vision_photo_ids"], chosen)
        self.assertEqual(document["moment_gap_minutes"], 42)
        self.assertEqual(document["pinned_photo_ids"], [self.photos[4]["photo_id"]])

    def test_set_requires_existing_moments_file(self):
        with self.assertRaises(AiError):
            set_pinned_photo_ids(self.project, self.all_photos, [self.photos[0]["photo_id"]])

    def test_older_moments_without_pin_key_read_as_empty(self):
        self.write_moments({"vision_photo_ids": []})
        self.assertEqual(get_pinned_photo_ids(self.project, self.all_photos), [])

    def test_malformed_pin_list_in_file_is_rejected(self):
        self.write_moments({"pinned_photo_ids": [self.photos[0]["photo_id"], self.photos[0]["photo_id"]]})
        with self.assertRaises(AiError):
            get_pinned_photo_ids(self.project, self.all_photos)


class MmrPinTests(unittest.TestCase):
    """Deterministic MMR scenarios: technical scores and vectors are controlled directly."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.preview_root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def select(self, photos, scores, *, max_photos, moments=None, embeddings=None, pinned_ids=None, threshold=0.94):
        def fake_score(path: Path) -> float:
            return scores[path.stem]

        with patch.object(candidates_module, "_technical_photo_score", side_effect=fake_score):
            return select_vision_candidates(
                photos, moments, max_photos=max_photos, preview_root=self.preview_root,
                embeddings=embeddings, duplicate_threshold=threshold, pinned_ids=pinned_ids,
            )

    @staticmethod
    def ids(items) -> list[str]:
        return [item["photo_id"] for item in items]

    def test_weak_pinned_photo_always_returned_and_size_formula_holds(self):
        photos = [photo(f"{i:012x}", i) for i in range(1, 9)]
        scores = {item["photo_id"]: float(10 + index) for index, item in enumerate(photos)}
        pinned = photos[0]["photo_id"]
        scores[pinned] = -50.0
        embeddings = {item["photo_id"]: unit_vector(index) for index, item in enumerate(photos)}
        result = self.select(photos, scores, max_photos=3, embeddings=embeddings, pinned_ids=[pinned])
        self.assertIn(pinned, self.ids(result))
        self.assertEqual(len(result), 1 + min(3, len(photos) - 1))
        self.assertEqual(len(set(self.ids(result))), len(result))

    def test_near_duplicate_of_pin_is_suppressed_by_similarity(self):
        pin, duplicate, other = photo("000000000001", 1), photo("000000000002", 2), photo("000000000003", 3)
        scores = {pin["photo_id"]: 0.0, duplicate["photo_id"]: 100.0, other["photo_id"]: 1.0}
        shared = unit_vector(0)
        embeddings = {
            pin["photo_id"]: shared,
            duplicate["photo_id"]: shared,
            other["photo_id"]: unit_vector(5),
        }
        result = self.select([pin, duplicate, other], scores, max_photos=1, embeddings=embeddings, pinned_ids=[pin["photo_id"]])
        self.assertEqual(self.ids(result), [pin["photo_id"], other["photo_id"]])

    def test_pins_do_not_consume_episode_quota(self):
        # Same unpinned pool, pins placed either in the same episode as unpinned frames (E1)
        # or in an unrelated episode (E3). Unpinned choices must be identical.
        unpinned = [photo(f"{i:012x}", i) for i in (1, 2, 3)]
        pins_same = [photo(f"{i:012x}", i) for i in range(10, 18)]
        pins_other = [photo(f"{i:012x}", i) for i in range(20, 28)]
        scores = {item["photo_id"]: 5.0 for item in unpinned}
        scores[unpinned[0]["photo_id"]] = 9.0
        scores[unpinned[1]["photo_id"]] = 8.0
        scores[unpinned[2]["photo_id"]] = 7.0
        for item in pins_same + pins_other:
            scores[item["photo_id"]] = 5.0
        embeddings = {item["photo_id"]: unit_vector(index) for index, item in enumerate([*unpinned, *pins_same, *pins_other])}

        def moments_for(pins, episode_id):
            return {"episodes": [
                {"moment_id": "E1", "photo_ids": [u["photo_id"] for u in unpinned[:2]], "bursts": []},
                {"moment_id": "E2", "photo_ids": [unpinned[2]["photo_id"]], "bursts": []},
                {"moment_id": episode_id, "photo_ids": [p["photo_id"] for p in pins], "bursts": []},
            ]}

        pin_ids_same = [p["photo_id"] for p in pins_same]
        pin_ids_other = [p["photo_id"] for p in pins_other]
        same = self.select(
            [*unpinned, *pins_same], scores, max_photos=2, embeddings=embeddings,
            moments=moments_for(pins_same, "E1"), pinned_ids=pin_ids_same,
        )
        other = self.select(
            [*unpinned, *pins_other], scores, max_photos=2, embeddings=embeddings,
            moments=moments_for(pins_other, "E3"), pinned_ids=pin_ids_other,
        )
        unpinned_ids = {item["photo_id"] for item in unpinned}
        same_unpinned = [pid for pid in self.ids(same) if pid in unpinned_ids]
        other_unpinned = [pid for pid in self.ids(other) if pid in unpinned_ids]
        self.assertEqual(same_unpinned, other_unpinned)
        self.assertEqual(len(same_unpinned), 2)

    def test_pinned_photo_without_embedding_is_kept_without_error(self):
        pin, first, second = photo("000000000001", 1), photo("000000000002", 2), photo("000000000003", 3)
        scores = {pin["photo_id"]: 0.0, first["photo_id"]: 3.0, second["photo_id"]: 2.0}
        embeddings = {first["photo_id"]: unit_vector(1), second["photo_id"]: unit_vector(2), pin["photo_id"]: None}
        result = self.select([pin, first, second], scores, max_photos=1, embeddings=embeddings, pinned_ids=[pin["photo_id"]])
        self.assertIn(pin["photo_id"], self.ids(result))
        self.assertEqual(len(result), 2)

    def test_none_or_empty_pins_match_original_output(self):
        photos = [photo(f"{i:012x}", i) for i in range(1, 9)]
        scores = {item["photo_id"]: float((index * 7) % 5) for index, item in enumerate(photos)}
        embeddings = {item["photo_id"]: unit_vector(index % 3) for index, item in enumerate(photos)}
        baseline = self.ids(self.select(photos, scores, max_photos=3, embeddings=embeddings))
        self.assertEqual(self.ids(self.select(photos, scores, max_photos=3, embeddings=embeddings, pinned_ids=None)), baseline)
        self.assertEqual(self.ids(self.select(photos, scores, max_photos=3, embeddings=embeddings, pinned_ids=[])), baseline)

    def test_legacy_path_keeps_pins_and_fills_budget_without_duplicates(self):
        photos = [photo(f"{i:012x}", i) for i in range(1, 11)]
        scores = {item["photo_id"]: float(index) for index, item in enumerate(photos)}
        episodes = {"episodes": [{"moment_id": "E1", "photo_ids": [p["photo_id"] for p in photos[:5]], "bursts": []}]}
        pins = [photos[0]["photo_id"], photos[7]["photo_id"]]
        with patch.object(candidates_module, "_technical_photo_score", side_effect=lambda path: scores[path.stem]):
            result = _legacy_select_vision_candidates(
                photos, episodes, max_photos=4, preview_root=self.preview_root, pinned_ids=pins,
            )
        ids = self.ids(result)
        self.assertTrue(set(pins) <= set(ids))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), len(pins) + 4)

    def test_legacy_pins_do_not_consume_episode_turns(self):
        photos = [photo(f"{i:012x}", i) for i in range(1, 7)]
        scores = {item["photo_id"]: float(10 - index) for index, item in enumerate(photos)}
        episodes = {"episodes": [{"moment_id": "E1", "photo_ids": [p["photo_id"] for p in photos], "bursts": []}]}
        pins = [photos[0]["photo_id"], photos[1]["photo_id"]]
        with patch.object(candidates_module, "_technical_photo_score", side_effect=lambda path: scores[path.stem]):
            result = _legacy_select_vision_candidates(
                photos, episodes, max_photos=2, preview_root=self.preview_root, pinned_ids=pins,
            )
        self.assertEqual(self.ids(result), [*pins, photos[2]["photo_id"], photos[3]["photo_id"]])


class RunDescribePinTests(PinTestCase):
    def setUp(self):
        super().setUp()
        self.source = self.root / "source"
        self.source.mkdir()
        self.photos = [photo(f"{i:012x}", i) for i in range(1, 13)]
        for item in self.photos:
            write_jpeg(self.project / item["preview_path"])
        self.write_manifest(self.photos, self.source)

    def test_pinned_photos_join_outside_budget_and_batches_stay_chronological(self):
        late = [self.photos[10]["photo_id"], self.photos[11]["photo_id"]]
        self.write_moments({"pinned_photo_ids": late})
        client = FakeClient()
        result = self.run_describe_with(client, max_vision_photos=3)
        self.assertEqual(result["completed_count"], 5)
        document = self.read_moments()
        self.assertTrue(set(late) <= set(document["vision_photo_ids"]))
        self.assertEqual(len(document["vision_photo_ids"]), 3 + len(late))
        self.assertEqual(document["pinned_photo_ids"], late)
        sent_times = []
        for call in client.models.calls:
            for part in call["contents"]:
                text = getattr(part, "text", None)
                if isinstance(text, str) and text.startswith("PHOTO_METADATA "):
                    sent_times.append(json.loads(text.removeprefix("PHOTO_METADATA "))["taken_at"])
        self.assertEqual(sent_times, sorted(sent_times), "API batches must not be pin-first")

    def test_two_full_runs_keep_both_pins(self):
        pins = [self.photos[0]["photo_id"], self.photos[11]["photo_id"]]
        self.write_moments({"pinned_photo_ids": pins})
        self.run_describe_with(FakeClient(), max_vision_photos=3)
        self.assertEqual(self.read_moments()["pinned_photo_ids"], pins)
        self.run_describe_with(FakeClient(), max_vision_photos=3)
        document = self.read_moments()
        self.assertEqual(document["pinned_photo_ids"], pins)
        self.assertTrue(set(pins) <= set(document["vision_photo_ids"]))

    def test_explicit_photo_ids_run_does_not_pin_or_drop_pins(self):
        pins = [self.photos[2]["photo_id"]]
        self.write_moments({"pinned_photo_ids": pins})
        temporary = self.photos[5]["photo_id"]
        self.run_describe_with(FakeClient(), photo_ids=[temporary], max_vision_photos=3)
        document = self.read_moments()
        self.assertEqual(document["pinned_photo_ids"], pins)
        self.assertNotIn(temporary, document["pinned_photo_ids"])
        self.assertIn(pins[0], document["vision_photo_ids"] or [])


class RunDescribeVideoPinTests(PinTestCase):
    def setUp(self):
        super().setUp()
        self.source = self.root / "source"
        self.source.mkdir()
        self.photos = [photo(f"{i:012x}", i) for i in range(1, 7)]
        self.videos = [photo(f"abcdef{i:06x}", 20 + i, media_type="video") for i in range(1, 4)]
        for item in self.photos:
            write_jpeg(self.project / item["preview_path"])
        for index, item in enumerate(self.videos):
            (self.source / f"trip-{index}.mp4").write_bytes(b"offline fake media")
            write_jpeg(self.project / item["preview_path"])
        self.write_manifest([*self.photos, *self.videos], self.source)

    def test_pinned_clip_is_included_with_include_videos_and_ignored_without(self):
        pinned_video = self.videos[0]["photo_id"]
        self.write_moments({"pinned_photo_ids": [pinned_video]})
        with patch("photo_inventory.ai.pipeline._video_contact_sheet_bytes", return_value=b"sheet"):
            self.run_describe_with(FakeClient(), max_vision_photos=4, include_videos=True)
            with_videos = self.read_moments()
            self.assertIn(pinned_video, with_videos["vision_photo_ids"])
            self.assertEqual(with_videos["pinned_photo_ids"], [pinned_video])

            self.run_describe_with(FakeClient(), max_vision_photos=4, include_videos=False)
            without_videos = self.read_moments()
            self.assertNotIn(pinned_video, without_videos["vision_photo_ids"])
            self.assertEqual(without_videos["pinned_photo_ids"], [pinned_video], "pin must survive a photo-only run")

    def test_unavailable_pinned_clip_is_skipped_with_warning_and_stays_pinned(self):
        missing = photo("abcdef0000ff", 40, media_type="video")
        missing["preview_status"] = "missing"
        self.write_manifest([*self.photos, *self.videos, missing], self.source)
        self.write_moments({"pinned_photo_ids": [missing["photo_id"]]})
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline._video_contact_sheet_bytes", return_value=b"sheet"):
            result = self.run_describe_with(FakeClient(), max_vision_photos=4, include_videos=True, stream=output)
        self.assertNotIn("Traceback", output.getvalue())
        self.assertIn("przypięty klip", output.getvalue())
        self.assertEqual(self.read_moments()["pinned_photo_ids"], [missing["photo_id"]])
        self.assertNotIn(missing["photo_id"], self.read_moments()["vision_photo_ids"])
        self.assertIn("completed_count", result)


class ScanPinTests(PinTestCase):
    def setUp(self):
        super().setUp()
        self.source = self.root / "scan-source"
        self.source.mkdir()
        # Scan rejects identical content (photo_id is content-based), so the two frames must differ.
        Image.new("RGB", (80, 40), (190, 90, 30)).save(self.source / "IMG_0001.jpg", format="JPEG")
        Image.new("RGB", (80, 40), (30, 90, 190)).save(self.source / "IMG_0002.jpg", format="JPEG")
        self.metadata = {
            "dimensions": {"width_px": 80, "height_px": 40},
            "exif_orientation": 1,
            "orientation": "landscape",
            "exif_datetime": {"value": "2026:04:05 12:30:00", "timezone": "+03:00"},
            "gps": {"latitude_decimal_degrees": 23.1, "longitude_decimal_degrees": 56.6, "status": "obecne"},
            "read_status": "ok",
            "read_error": None,
        }

    def scan(self, **kwargs):
        with patch("photo_inventory.project_scan.core._inspect_photo", return_value=self.metadata):
            return scan_project(self.source, "pins-scan", project_dir=self.project, **kwargs)

    def test_rescan_keeps_pins_passed_by_caller_and_drops_missing_ids(self):
        first = self.scan()
        kept = first["photos"][0]["photo_id"]
        self.scan(pinned_photo_ids=[kept, "ffffffffffff", kept])
        self.assertEqual(json.loads((self.project / "moments.json").read_text(encoding="utf-8"))["pinned_photo_ids"], [kept])

    def test_rescan_without_argument_preserves_existing_pins(self):
        first = self.scan()
        kept = first["photos"][0]["photo_id"]
        self.write_moments({"pinned_photo_ids": [kept, "ffffffffffff"]})
        self.scan()
        self.assertEqual(json.loads((self.project / "moments.json").read_text(encoding="utf-8"))["pinned_photo_ids"], [kept])

    def test_rescan_preserves_pinned_clip_when_record_is_kept(self):
        first = self.scan()
        photo_id = first["photos"][0]["photo_id"]
        video = photo("abcdef000777", 30, media_type="video")
        existing = {**first, "photos": [*first["photos"], video]}
        self.scan(
            pinned_photo_ids=[video["photo_id"], photo_id],
            existing_manifest=existing,
            preserve_missing_ids={video["photo_id"]},
        )
        pins = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))["pinned_photo_ids"]
        self.assertEqual(pins, [video["photo_id"], photo_id])

    def test_rescan_drops_pins_for_deleted_files(self):
        first = self.scan()
        kept = first["photos"][0]["photo_id"]
        gone = first["photos"][1]["photo_id"]
        (self.source / "IMG_0002.jpg").unlink()
        self.scan(pinned_photo_ids=[kept, gone])
        self.assertEqual(json.loads((self.project / "moments.json").read_text(encoding="utf-8"))["pinned_photo_ids"], [kept])


if __name__ == "__main__":
    unittest.main()
