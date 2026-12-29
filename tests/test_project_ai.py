from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from datetime import datetime
from contextlib import redirect_stdout
from itertools import count
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from PIL import Image

from photo_inventory.ai.client import AiError, call_with_retry
from photo_inventory.ai.schemas import STORYBOARD_RESPONSE_SCHEMA, STORY_CONCEPTS_RESPONSE_SCHEMA, VISION_RESPONSE_SCHEMA
from photo_inventory.ai.config import load_ai_config, load_api_key, load_film_facts, resolve_topic_tone
from photo_inventory.ai.visual_review import VisualCandidate, VisualReviewPackage
from photo_inventory.ai.style_metrics import CATALOG_PHRASES
from photo_inventory.cli import _configure_utf8_streams, main
from photo_inventory.candidates import select_vision_candidates
from photo_inventory.ai.pipeline import (
    CONCEPTS_SYSTEM_INSTRUCTION,
    EDIT_STYLE_OVERRIDE_RULE,
    NARRATION_STYLE_RULES,
    STORYBOARD_SYSTEM_INSTRUCTION,
    STORYBOARD_SCHEMA,
    VISUAL_REVIEW_ANSWERS_MAX_CHARS,
    VISUAL_REVIEW_FACTS_MAX_CHARS,
    STORY_STYLE_DIRECTIVES,
    VISUAL_REVIEW_SYSTEM_INSTRUCTION,
    VISION_NOTES_SCHEMA,
    AiInvalidJsonError,
    FilmFacts,
    MIN_DUPLICATE_GUARD_WORDS,
    _parse_vision_response,
    _response_finish_reason,
    _response_json,
    filter_creator_models,
    _story_prompt,
    _sort_chronological_scenes,
    _build_plan_checks,
    _concept_history,
    _generate_config,
    _merge_visual_review_items,
    _story_photo_pool,
    _storyboard_visual_review_contents,
    _validate_concepts,
    _validate_storyboard,
    api_metadata,
    run_concepts,
    run_describe,
    run_list_models,
    run_storyboard,
)
from photo_inventory.project_scan import (
    MANIFEST_SCHEMA,
    MOMENTS_SCHEMA,
    build_moments,
    FILENAME_TIME_WARN_SECONDS,
    _video_time_warning_summary,
    _VideoTimeCandidate,
    _apply_video_time_postpass,
    _probe_video,
    _resolve_aware_video_time,
    _video_metadata_time_candidate,
    _video_taken_at,
    scan_project,
)

_DESCRIBE_RESPONSE_SEQUENCE = count(1)


class FakeHttpError(Exception):
    def __init__(self, code: int, response=None):
        super().__init__(f"synthetic HTTP {code}")
        self.code = code
        self.response = response


class FakeModels:
    def __init__(self, generate):
        self._generate = generate
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._generate(kwargs, len(self.calls))


class FakeClient:
    def __init__(self, generate):
        self.models = FakeModels(generate)


def _write_jpeg(path: Path, *, size: tuple[int, int] = (40, 20), orientation: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (190, 90, 30))
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    image.save(path, format="JPEG", exif=exif)
    image.close()


def _project_file_hashes(project_dir: Path) -> dict[str, str]:
    return {
        path.relative_to(project_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(project_dir.rglob("*"))
        if path.is_file()
    }


def _photo(photo_id: str, *, index: int = 1) -> dict:
    return {
        "photo_id": photo_id,
        "relative_path": f"Dzień {index}/wycieczka_{index}.jpg",
        "folder_tags": ["Dzień podróży", f"Album {index}"],
        "taken_at": "2026-04-05T12:30:00+03:00",
        "dimensions": {"width": 40, "height": 20},
        "orientation": 1,
        "display_orientation": "landscape",
        "gps": {
            "latitude_decimal_degrees": 23.123456,
            "longitude_decimal_degrees": 56.654321,
            "status": "obecne",
        },
        "place_label": "Muttrah, Oman",
        "preview_path": f"previews/{photo_id}.jpg",
        "preview_status": "ready",
    }


class ProjectScanTests(unittest.TestCase):
    def test_storyboard_validator_accepts_105_scenes_above_preset(self):
        response = {"title": "Długa opowieść", "scenes": [
            {"scene_order": index, "scene_type": "title_card", "photo_id": None, "caption": f"Rozdział {index}", "duration_s": 2.5}
            for index in range(1, 106)
        ]}
        result = _validate_storyboard(
            response, allowed_photo_ids=set(), allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=105,
            existing_storyboard_to_revise={"scenes": [{"scene_type": "title_card", "photo_id": None}]},
        )
        self.assertEqual(len(result["scenes"]), 105)

    def test_manifest_hash_tags_private_gps_and_exif_oriented_preview(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            project = root / "private-project"
            image_path = source / "Oman" / "Dzień 1" / "IMG_0001.jpg"
            _write_jpeg(image_path, size=(40, 20), orientation=6)
            original_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()

            metadata = {
                "dimensions": {"width_px": 20, "height_px": 40},
                "exif_orientation": 6,
                "orientation": "portrait",
                "exif_datetime": {
                    "value": "2026:04:05 12:30:00",
                    "timezone": "+03:00",
                },
                "gps": {
                    "latitude_decimal_degrees": 23.123456,
                    "longitude_decimal_degrees": 56.654321,
                    "status": "obecne",
                },
                "read_status": "ok",
                "read_error": None,
            }
            with patch("photo_inventory.project_scan.core._inspect_photo", return_value=metadata):
                manifest = scan_project(source, "oman-2026", project_dir=project)

            record = manifest["photos"][0]
            self.assertEqual(record["photo_id"], original_hash[:12])
            self.assertEqual(record["relative_path"], "Oman/Dzień 1/IMG_0001.jpg")
            self.assertEqual(record["folder_tags"], ["Oman", "Dzień 1"])
            self.assertEqual(record["taken_at"], "2026-04-05T12:30:00+03:00")
            self.assertEqual(record["dimensions"], {"width": 20, "height": 40})
            self.assertEqual(record["orientation"], 6)
            self.assertEqual(record["display_orientation"], "portrait")
            self.assertEqual(record["gps"]["latitude_decimal_degrees"], 23.123456)
            self.assertEqual(record["preview_status"], "ready")

            preview_path = project / record["preview_path"]
            with Image.open(preview_path) as preview:
                self.assertEqual(preview.format, "JPEG")
                self.assertEqual(preview.size, (20, 40), "EXIF 6 must rotate before scaling")
                self.assertLessEqual(max(preview.size), 1024)
                self.assertEqual(dict(preview.getexif()), {})
                preview.verify()

            self.assertEqual(hashlib.sha256(image_path.read_bytes()).hexdigest(), original_hash)
            saved_manifest = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["schema_version"], MANIFEST_SCHEMA)
            self.assertEqual(saved_manifest["photos"][0]["gps"]["longitude_decimal_degrees"], 56.654321)

    def test_missing_pillow_heif_has_actionable_scan_message(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            project = root / "project"
            _write_jpeg(source / "normal.jpg")
            (source / "phone.heic").write_bytes(b"synthetic heic placeholder")
            output = io.StringIO()
            with patch("photo_inventory.project_scan.core._enable_heif", return_value=(False, None)):
                with redirect_stdout(output):
                    exit_code = main([
                        "scan",
                        "--source", str(source),
                        "--project-id", "heif-test",
                        "--project-dir", str(project),
                    ])
            self.assertEqual(exit_code, 0)
            self.assertIn("pillow-heif", output.getvalue())
            self.assertIn("HEIC/HEIF bez podglądu: 1", output.getvalue())
            manifest = json.loads((project / "manifest.json").read_text(encoding="utf-8"))
            heic = next(photo for photo in manifest["photos"] if photo["relative_path"].endswith(".heic"))
            self.assertEqual(heic["preview_status"], "unsupported")

    def test_mixed_media_scan_probes_video_rotation_audio_dates_and_skips_without_tools(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            _write_jpeg(source / "day" / "photo.jpg")
            (source / "day" / "phone.MOV").parent.mkdir(parents=True, exist_ok=True)
            (source / "day" / "phone.MOV").write_bytes(b"video-90")
            (source / "day" / "second.mp4").write_bytes(b"video-270")

            def fake_run(command, **kwargs):
                if command[0] == "/mock/ffprobe":
                    name = Path(command[-1]).name
                    rotation = 90 if name.endswith("MOV") else 270
                    payload = {
                        "streams": [{"codec_type": "video", "width": 1920, "height": 1080,
                                     "avg_frame_rate": "30000/1001", "side_data_list": [{"rotation": rotation}]},
                                    *([{"codec_type": "audio"}] if rotation == 90 else [])],
                        "format": {"duration": "12.25", "tags": {
                            "com.apple.quicktime.creationdate": "2026-06-01T09:15:00+02:00" if rotation == 90 else "",
                            "creation_time": "2026-06-01T10:00:00Z" if rotation == 270 else "",
                        }},
                    }
                    return __import__("subprocess").CompletedProcess(command, 0, json.dumps(payload), "")
                target = Path(command[-1])
                image = Image.new("RGB", (32, 18), (20, 80, 130))
                image.save(target, "JPEG")
                image.close()
                return __import__("subprocess").CompletedProcess(command, 0, "", "")

            with patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),                  patch("photo_inventory.project_scan.subprocess.run", side_effect=fake_run):
                manifest = scan_project(source, "mixed", project_dir=project)
            by_path = {item["relative_path"]: item for item in manifest["photos"]}
            first = by_path["day/phone.MOV"]
            second = by_path["day/second.mp4"]
            self.assertEqual(first["media_type"], "video")
            self.assertEqual((first["width"], first["height"]), (1080, 1920))
            self.assertTrue(first["has_audio"])
            self.assertAlmostEqual(first["fps"], 30000 / 1001)
            self.assertEqual(first["taken_at"], "2026-06-01T09:15:00")
            self.assertEqual(first["taken_at_provenance"], {
                "source": "com.apple.quicktime.creationdate",
                "raw_value": "2026-06-01T09:15:00+02:00",
                "resolution": "quicktime_wallclock_naive",
                "applied_offset": None,
                "evidence_photo_id": None,
                "filename_delta_s": None,
                "filename_check": "n/d",
            })
            self.assertEqual((second["width"], second["height"]), (1080, 1920))
            self.assertFalse(second["has_audio"])
            self.assertEqual(second["taken_at"], "2026-06-01T10:00:00+00:00")
            self.assertEqual(second["taken_at_provenance"], {
                "source": "creation_time",
                "raw_value": "2026-06-01T10:00:00Z",
                "resolution": "utc_fallback",
                "applied_offset": "+00:00",
                "evidence_photo_id": None,
                "filename_delta_s": None,
                "filename_check": "n/d",
            })
            self.assertEqual(set(second), {
                "photo_id", "media_type", "relative_path", "folder_tags", "taken_at",
                "duration_s", "width", "height", "fps", "has_audio", "dimensions",
                "orientation", "display_orientation", "gps", "place_label", "read_status",
                "read_error", "preview_path", "preview_status", "preview_error",
                "taken_at_provenance",
            })
            self.assertTrue(all(item["preview_status"] == "ready" for item in (first, second)))
            moments = json.loads((project / "moments.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(len(episode["photo_ids"]) for episode in moments["episodes"]), 3)

            photo_only = root / "photo-only"
            _write_jpeg(photo_only / "photo.jpg")
            (photo_only / "skip.mp4").write_bytes(b"video")
            with patch("photo_inventory.project_scan.shutil.which", return_value=None):
                skipped = scan_project(photo_only, "without-ffmpeg", project_dir=root / "no-tools")
            self.assertEqual(len(skipped["photos"]), 1)
            self.assertTrue(any("ffmpeg i ffprobe" in warning for warning in skipped["warnings"]))
            self.assertEqual(skipped["photos"][0].get("media_type"), "photo")

    def test_video_metadata_time_candidate_is_pure_and_classifies_timestamp_sources(self):
        aware_metadata = {"format": {"tags": {"Creation_Time": "2026-06-01T10:00:00Z"}}}
        unchanged = json.loads(json.dumps(aware_metadata))
        aware = _video_metadata_time_candidate(aware_metadata)
        self.assertEqual(aware_metadata, unchanged)
        self.assertEqual(aware.value, datetime.fromisoformat("2026-06-01T10:00:00+00:00"))
        self.assertEqual((aware.source, aware.resolution), ("creation_time", "aware_creation_time"))

        naive = _video_metadata_time_candidate({"format": {"tags": {"creation_time": "2026-06-01T10:00:00"}}})
        self.assertEqual(naive.value.isoformat(), "2026-06-01T10:00:00")
        self.assertEqual((naive.source, naive.resolution), ("creation_time", "naive_unconverted"))

        quicktime = _video_metadata_time_candidate({"format": {"tags": {
            "com.apple.quicktime.creationdate": "2026-06-01T12:00:00+02:00",
            "creation_time": "2026-06-01T10:00:00Z",
        }}})
        self.assertEqual(quicktime.value.isoformat(), "2026-06-01T12:00:00")
        self.assertEqual((quicktime.source, quicktime.resolution), (
            "com.apple.quicktime.creationdate", "quicktime_wallclock_naive",
        ))

        invalid_metadata = {"format": {"tags": {"creation_time": "not-a-timestamp"}}}
        self.assertIsNone(_video_metadata_time_candidate(invalid_metadata))
        with tempfile.TemporaryDirectory() as temporary:
            video_path = Path(temporary) / "invalid-creation-time.mp4"
            video_path.write_bytes(b"synthetic video")
            fixed_mtime = datetime.fromisoformat("2026-06-01T03:04:05+00:00").timestamp()
            os.utime(video_path, (fixed_mtime, fixed_mtime))
            ffprobe_document = {
                "streams": [{"codec_type": "video", "width": 640, "height": 360}],
                "format": {"duration": "4", "tags": {"creation_time": "not-a-timestamp"}},
            }
            with patch("photo_inventory.project_scan.subprocess.run", return_value=SimpleNamespace(
                returncode=0, stdout=json.dumps(ffprobe_document), stderr="",
            )):
                probed = _probe_video(video_path, "synthetic-ffprobe")
            self.assertEqual(probed["taken_at"], _video_taken_at({}, video_path))
            self.assertEqual(probed["_time_candidate"].source, "file_mtime")
            self.assertEqual(probed["_time_candidate"].resolution, "file_mtime_host_local")
            self.assertIsNone(probed["_time_candidate"].raw_value)

    def test_aware_video_time_resolver_uses_window_then_project_then_utc(self):
        candidate = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00Z"), "creation_time", "aware_creation_time",
        )
        near_and_ambiguous = [
            {"photo_id": "p-near", "media_type": "photo", "relative_path": "near.jpg",
             "taken_at": "2026-06-01T11:01:00+01:00"},
            {"photo_id": "p-far", "media_type": "photo", "relative_path": "far.jpg",
             "taken_at": "2026-06-01T13:00:00+02:00"},
            {"photo_id": "p-naive", "media_type": "photo", "relative_path": "naive.jpg",
             "taken_at": "2026-06-01T10:00:00"},
            {"photo_id": "v-offset", "media_type": "video", "relative_path": "other.mp4",
             "taken_at": "2026-06-01T12:00:00+02:00"},
        ]
        resolved, provenance = _resolve_aware_video_time(candidate, near_and_ambiguous)
        self.assertEqual(resolved, "2026-06-01T11:00:00+01:00")
        self.assertEqual(provenance, {
            "source": "creation_time", "raw_value": None, "resolution": "window_photo_offset",
            "applied_offset": "+01:00", "evidence_photo_id": "p-near",
        })
        self.assertEqual(
            datetime.fromisoformat(resolved).timestamp(),
            candidate.value.timestamp(),
            "offset inference must preserve the ffprobe instant to seconds",
        )

        project_photos = [
            {"photo_id": "p-old-a", "media_type": "photo", "relative_path": "old-a.jpg",
             "taken_at": "2026-06-03T12:00:00+02:00"},
            {"photo_id": "p-old-b", "media_type": "photo", "relative_path": "old-b.jpg",
             "taken_at": "2026-06-04T12:00:00+02:00"},
            {"photo_id": "p-old-c", "media_type": "photo", "relative_path": "old-c.jpg",
             "taken_at": "2026-06-05T12:00:00+01:00"},
            {"photo_id": "p-undated", "media_type": "photo", "relative_path": "undated-offset.jpg",
             "taken_at": "not-a-timestamp"},
        ]
        resolved, provenance = _resolve_aware_video_time(candidate, project_photos)
        self.assertEqual(resolved, "2026-06-01T12:00:00+02:00")
        self.assertEqual(provenance["resolution"], "project_photo_offset")
        self.assertEqual(provenance["applied_offset"], "+02:00")
        self.assertEqual(provenance["evidence_photo_id"], "p-old-a")

        resolved, provenance = _resolve_aware_video_time(candidate, [
            {"media_type": "photo", "relative_path": "naive.jpg", "taken_at": "2026-06-01T12:00:00"},
            {"media_type": "video", "relative_path": "other.mp4", "taken_at": "2026-06-01T13:00:00+03:00"},
        ])
        self.assertEqual(resolved, "2026-06-01T10:00:00+00:00")
        self.assertEqual(provenance["resolution"], "utc_fallback")
        self.assertEqual(provenance["applied_offset"], "+00:00")
        self.assertIsNone(provenance["evidence_photo_id"])

    def test_window_offset_uses_mode_then_nearest_and_lexical_offset_ties(self):
        candidate = _video_metadata_time_candidate({"format": {"tags": {
            "creation_time": "2026-06-01T10:00:00Z",
        }}})
        three_local_photos = [
            {"photo_id": "p-01-near", "media_type": "photo", "relative_path": "one-near.jpg",
             "taken_at": "2026-06-01T19:00:00+01:00"},
            {"photo_id": "p-01-mid", "media_type": "photo", "relative_path": "one-mid.jpg",
             "taken_at": "2026-06-01T21:00:00+01:00"},
            {"photo_id": "p-01-far", "media_type": "photo", "relative_path": "one-far.jpg",
             "taken_at": "2026-06-01T22:00:00+01:00"},
            {"photo_id": "p-04-closest", "media_type": "photo", "relative_path": "four-closest.jpg",
             "taken_at": "2026-06-01T14:01:00+04:00"},
        ]
        _resolved, provenance = _resolve_aware_video_time(candidate, three_local_photos)
        self.assertEqual(provenance["applied_offset"], "+01:00")
        self.assertEqual(provenance["evidence_photo_id"], "p-01-near")

        tied_counts = [
            {"photo_id": "p-01-far", "media_type": "photo", "relative_path": "one-far.jpg",
             "taken_at": "2026-06-01T12:00:00+01:00"},
            {"photo_id": "p-04-near", "media_type": "photo", "relative_path": "four-near.jpg",
             "taken_at": "2026-06-01T14:01:00+04:00"},
        ]
        _resolved, provenance = _resolve_aware_video_time(candidate, tied_counts)
        self.assertEqual(provenance["applied_offset"], "+04:00", "a modal tie uses the nearest photo")
        self.assertEqual(provenance["evidence_photo_id"], "p-04-near")

        equal_distance = [
            {"photo_id": "p-04-lexically-first-path", "media_type": "photo", "relative_path": "a-four.jpg",
             "taken_at": "2026-06-01T14:00:00+04:00"},
            {"photo_id": "p-01-lexically-later-path", "media_type": "photo", "relative_path": "z-one.jpg",
             "taken_at": "2026-06-01T11:00:00+01:00"},
        ]
        _resolved, provenance = _resolve_aware_video_time(candidate, equal_distance)
        self.assertEqual(provenance["applied_offset"], "+01:00", "equal-distance offsets use lexical offset order")
        self.assertEqual(provenance["evidence_photo_id"], "p-01-lexically-later-path")

    def test_project_offset_tie_uses_earliest_photo_instead_of_smallest_offset(self):
        candidate = _video_metadata_time_candidate({"format": {"tags": {
            "creation_time": "2026-06-01T10:00:00Z",
        }}})
        photos = [
            {"photo_id": "p-earliest-04", "media_type": "photo", "relative_path": "earliest.jpg",
             "taken_at": "2026-06-02T03:00:00+04:00"},
            {"photo_id": "p-later-01", "media_type": "photo", "relative_path": "later.jpg",
             "taken_at": "2026-06-02T10:00:00+01:00"},
        ]
        resolved, provenance = _resolve_aware_video_time(candidate, photos)
        self.assertEqual(resolved, "2026-06-01T14:00:00+04:00")
        self.assertEqual(provenance["applied_offset"], "+04:00")
        self.assertEqual(provenance["evidence_photo_id"], "p-earliest-04")

    def test_creation_time_accepts_lowercase_z_and_fractional_seconds(self):
        lowercase = _video_metadata_time_candidate({"format": {"tags": {
            "creation_time": "2026-06-01T10:00:00.123456z",
        }}})
        uppercase = _video_metadata_time_candidate({"format": {"tags": {
            "creation_time": "2026-06-01T10:00:00.123456Z",
        }}})
        self.assertIsNotNone(lowercase)
        self.assertIsNotNone(uppercase)
        self.assertEqual(lowercase.value, uppercase.value)
        self.assertEqual(lowercase.value.microsecond, 123456)
        offset_value = "2026-06-01T10:00:00.987654+05:45"
        offset_candidate = _video_metadata_time_candidate({"format": {"tags": {
            "creation_time": offset_value,
        }}})
        self.assertEqual(offset_candidate.value, datetime.fromisoformat(offset_value))
        self.assertEqual(offset_candidate.raw_value, offset_value)

    def test_taken_at_provenance_has_c1_schema_and_raw_evidence_for_every_path(self):
        c1_keys = {"source", "raw_value", "resolution", "applied_offset", "evidence_photo_id"}
        raw_aware = "2026-06-01T10:00:00Z"
        aware = _video_metadata_time_candidate({"format": {"tags": {"creation_time": raw_aware}}})
        near_photo = {
            "photo_id": "photo-window", "media_type": "photo", "relative_path": "window.jpg",
            "taken_at": "2026-06-01T11:00:00+01:00",
        }
        _resolved, resolver_provenance = _resolve_aware_video_time(aware, [near_photo])
        self.assertEqual(set(resolver_provenance), c1_keys)

        def apply_one(candidate, photos, photo_id, taken_at):
            video = {
                "photo_id": photo_id, "media_type": "video", "relative_path": f"{photo_id}.mp4",
                "taken_at": taken_at,
            }
            records = [*photos, video]
            _apply_video_time_postpass(records, {photo_id: candidate})
            provenance = video["taken_at_provenance"]
            return {key: provenance.get(key) for key in c1_keys}

        self.assertEqual(apply_one(aware, [near_photo], "v-window", "legacy"), {
            "source": "creation_time", "raw_value": raw_aware, "resolution": "window_photo_offset",
            "applied_offset": "+01:00", "evidence_photo_id": "photo-window",
        })
        project_photo = {
            "photo_id": "photo-project", "media_type": "photo", "relative_path": "project.jpg",
            "taken_at": "2026-06-02T01:00:00+02:00",
        }
        self.assertEqual(apply_one(aware, [project_photo], "v-project", "legacy"), {
            "source": "creation_time", "raw_value": raw_aware, "resolution": "project_photo_offset",
            "applied_offset": "+02:00", "evidence_photo_id": "photo-project",
        })
        self.assertEqual(apply_one(aware, [], "v-utc", "legacy"), {
            "source": "creation_time", "raw_value": raw_aware, "resolution": "utc_fallback",
            "applied_offset": "+00:00", "evidence_photo_id": None,
        })

        raw_naive = "2026-06-01T10:00:00"
        naive = _video_metadata_time_candidate({"format": {"tags": {"creation_time": raw_naive}}})
        self.assertEqual(apply_one(naive, [], "v-naive", raw_naive), {
            "source": "creation_time", "raw_value": raw_naive, "resolution": "naive_unconverted",
            "applied_offset": None, "evidence_photo_id": None,
        })
        raw_quicktime = "2026-06-01T12:00:00+02:00"
        quicktime = _video_metadata_time_candidate({"format": {"tags": {
            "com.apple.quicktime.creationdate": raw_quicktime,
        }}})
        self.assertEqual(apply_one(quicktime, [], "v-quicktime", "2026-06-01T12:00:00"), {
            "source": "com.apple.quicktime.creationdate", "raw_value": raw_quicktime,
            "resolution": "quicktime_wallclock_naive", "applied_offset": None, "evidence_photo_id": None,
        })
        file_mtime = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00"), "file_mtime", "file_mtime_host_local",
        )
        self.assertEqual(apply_one(file_mtime, [], "v-mtime", "2026-06-01T10:00:00"), {
            "source": "file_mtime", "raw_value": None, "resolution": "file_mtime_host_local",
            "applied_offset": None, "evidence_photo_id": None,
        })

    def test_aware_video_postpass_uses_resolver_value_for_every_offset_path(self):
        candidate = _video_metadata_time_candidate({"format": {"tags": {
            "creation_time": "2026-06-01T10:00:00Z",
        }}})
        cases = [
            ("window", [{
                "photo_id": "photo-window", "media_type": "photo", "relative_path": "window.jpg",
                "taken_at": "2026-06-01T11:00:00+01:00",
            }], "window_photo_offset"),
            ("project", [{
                "photo_id": "photo-project", "media_type": "photo", "relative_path": "project.jpg",
                "taken_at": "2026-06-02T01:00:00+02:00",
            }], "project_photo_offset"),
            ("utc", [], "utc_fallback"),
        ]
        for label, photos, resolution in cases:
            expected_taken_at, expected_provenance = _resolve_aware_video_time(candidate, photos)
            video = {
                "photo_id": f"video-{label}", "media_type": "video", "relative_path": f"{label}.mp4",
                "taken_at": "host-local temporary value",
            }
            records = [*photos, video]
            _apply_video_time_postpass(records, {video["photo_id"]: candidate})
            self.assertEqual(video["taken_at"], expected_taken_at)
            self.assertEqual(
                {key: video["taken_at_provenance"][key] for key in expected_provenance},
                expected_provenance,
            )

    @unittest.skipUnless(hasattr(time, "tzset"), "time.tzset() is not available on this platform")
    def test_aware_video_postpass_is_independent_of_host_timezone(self):
        candidate = _VideoTimeCandidate(
            datetime.fromisoformat("2026-01-15T12:00:00Z"), "creation_time", "aware_creation_time",
        )
        photo = {
            "photo_id": "photo-evidence", "media_type": "photo", "relative_path": "evidence.jpg",
            "taken_at": "2026-01-15T13:00:00+01:00",
        }
        expected, _provenance = _resolve_aware_video_time(candidate, [photo])
        original_tz = os.environ.get("TZ")
        local_offsets = []
        results = []
        try:
            for zone in ("EST5EDT", "JST-9"):
                os.environ["TZ"] = zone
                time.tzset()
                local = time.localtime(candidate.value.timestamp())
                local_offset = getattr(local, "tm_gmtoff", None)
                if local_offset is None:
                    local_offset = -time.altzone if local.tm_isdst > 0 else -time.timezone
                local_offsets.append(local_offset)

                legacy_local_wallclock = candidate.value.astimezone().replace(tzinfo=None).isoformat(timespec="seconds")
                records = [dict(photo), {
                    "photo_id": "video", "media_type": "video", "relative_path": "clip.mp4",
                    "taken_at": legacy_local_wallclock,
                }]
                _apply_video_time_postpass(records, {"video": candidate})
                results.append(records[1]["taken_at"])

            if local_offsets[0] == local_offsets[1]:
                self.skipTest("EST5EDT and JST-9 produced the same local offset; host-zone contrast was not exercised")
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0], expected)
        finally:
            if original_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original_tz
            time.tzset()

    def test_video_naive_quicktime_and_mtime_taken_at_values_remain_unchanged(self):
        quicktime_metadata = {"format": {"tags": {
            "com.apple.quicktime.creationdate": "2024-01-02T12:30:45+03:00",
        }}}
        naive_metadata = {"format": {"tags": {"creation_time": "2024-01-02T12:30:45"}}}
        quicktime_taken_at = _video_taken_at(quicktime_metadata, Path("quicktime.mov"))
        naive_taken_at = _video_taken_at(naive_metadata, Path("naive.mp4"))
        quicktime_candidate = _video_metadata_time_candidate(quicktime_metadata)
        naive_candidate = _video_metadata_time_candidate(naive_metadata)

        with tempfile.TemporaryDirectory() as temporary:
            mtime_path = Path(temporary) / "mtime.mp4"
            mtime_path.write_bytes(b"synthetic video")
            fixed_mtime = datetime.fromisoformat("2024-01-02T03:04:05+00:00").timestamp()
            os.utime(mtime_path, (fixed_mtime, fixed_mtime))
            mtime_taken_at = _video_taken_at({}, mtime_path)
            mtime_candidate = _VideoTimeCandidate(
                datetime.fromisoformat(mtime_taken_at), "file_mtime", "file_mtime_host_local",
            )

        records = [
            {"photo_id": "quicktime", "media_type": "video", "relative_path": "quicktime.mov", "taken_at": quicktime_taken_at},
            {"photo_id": "naive", "media_type": "video", "relative_path": "naive.mp4", "taken_at": naive_taken_at},
            {"photo_id": "mtime", "media_type": "video", "relative_path": "mtime.mp4", "taken_at": mtime_taken_at},
        ]
        _apply_video_time_postpass(records, {
            "quicktime": quicktime_candidate,
            "naive": naive_candidate,
            "mtime": mtime_candidate,
        })
        self.assertEqual([record["taken_at"] for record in records], [
            "2024-01-02T12:30:45", "2024-01-02T12:30:45", mtime_taken_at,
        ])
        self.assertEqual([record["taken_at_provenance"]["resolution"] for record in records], [
            "quicktime_wallclock_naive", "naive_unconverted", "file_mtime_host_local",
        ])
        self.assertEqual([record["taken_at_provenance"]["filename_delta_s"] for record in records], [None, None, None])
        self.assertEqual([record["taken_at_provenance"]["filename_check"] for record in records], ["n/d", "n/d", "n/d"])

    def test_video_filename_check_uses_structured_prefix_and_preserves_naive_behavior(self):
        self.assertEqual(FILENAME_TIME_WARN_SECONDS, 1800)
        quicktime = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00"),
            "com.apple.quicktime.creationdate", "quicktime_wallclock_naive",
        )
        aware = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00Z"), "creation_time", "aware_creation_time",
        )
        naive = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00"), "creation_time", "naive_unconverted",
        )
        mtime = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00"), "file_mtime", "file_mtime_host_local",
        )
        records = [
            {"photo_id": "ok", "media_type": "video", "relative_path": "20260601_103000.mp4",
             "taken_at": "2026-06-01T10:00:00"},
            {"photo_id": "warn", "media_type": "video", "relative_path": "20260601_110001.mp4",
             "taken_at": "2026-06-01T10:00:00"},
            {"photo_id": "n-d", "media_type": "video", "relative_path": "prefix_20260601_100000.mp4",
             "taken_at": "2026-06-01T10:00:00"},
            {"photo_id": "legacy-naive", "media_type": "video", "relative_path": "20260601_100100.mp4",
             "taken_at": "2026-06-01T10:00:00"},
        ]
        _apply_video_time_postpass(records, {
            "ok": quicktime, "warn": aware, "n-d": mtime, "legacy-naive": naive,
        })
        by_id = {record["photo_id"]: record for record in records}
        self.assertEqual(by_id["ok"]["taken_at_provenance"]["filename_delta_s"], 1800)
        self.assertEqual(by_id["ok"]["taken_at_provenance"]["filename_check"], "ok")
        self.assertEqual(by_id["warn"]["taken_at"], "2026-06-01T10:00:00+00:00")
        self.assertEqual(by_id["warn"]["taken_at_provenance"]["filename_delta_s"], 3601)
        self.assertEqual(by_id["warn"]["taken_at_provenance"]["filename_check"], "warn")
        self.assertIsNone(by_id["n-d"]["taken_at_provenance"]["filename_delta_s"])
        self.assertEqual(by_id["n-d"]["taken_at_provenance"]["filename_check"], "n/d")
        self.assertEqual(by_id["legacy-naive"]["taken_at"], "2026-06-01T10:00:00")
        self.assertEqual(by_id["legacy-naive"]["taken_at_provenance"]["resolution"], "naive_unconverted")
        self.assertEqual(by_id["legacy-naive"]["taken_at_provenance"]["filename_delta_s"], 60)
        self.assertEqual(by_id["legacy-naive"]["taken_at_provenance"]["filename_check"], "ok")

    def test_video_filename_invalid_calendar_datetime_is_not_a_match(self):
        candidate = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00"), "creation_time", "naive_unconverted",
        )
        record = {
            "photo_id": "invalid-date", "media_type": "video",
            "relative_path": "20261340_250000.mp4",
            "taken_at": "2026-06-01T10:00:00",
        }
        _apply_video_time_postpass([record], {"invalid-date": candidate})
        self.assertIsNone(record["taken_at_provenance"]["filename_delta_s"])
        self.assertEqual(record["taken_at_provenance"]["filename_check"], "n/d")
        self.assertIsNone(_video_time_warning_summary([record]), "invalid dates are not counted as filename warnings")

    def test_video_provenance_has_exactly_seven_keys_after_filename_check(self):
        raw_value = "2026-06-01T10:00:00Z"
        candidate = _video_metadata_time_candidate({"format": {"tags": {"creation_time": raw_value}}})
        photo = {
            "photo_id": "photo-evidence", "media_type": "photo", "relative_path": "evidence.jpg",
            "taken_at": "2026-06-01T11:00:00+01:00",
        }
        video = {
            "photo_id": "video-schema", "media_type": "video", "relative_path": "20260601_100000.mp4",
            "taken_at": "temporary host-local value",
        }
        _apply_video_time_postpass([photo, video], {video["photo_id"]: candidate})
        provenance = video["taken_at_provenance"]
        self.assertEqual(set(provenance), {
            "source", "raw_value", "resolution", "applied_offset", "evidence_photo_id",
            "filename_delta_s", "filename_check",
        })
        self.assertEqual(provenance, {
            "source": "creation_time", "raw_value": raw_value, "resolution": "window_photo_offset",
            "applied_offset": "+01:00", "evidence_photo_id": "photo-evidence",
            "filename_delta_s": -3600, "filename_check": "warn",
        })

    def test_video_without_time_candidate_is_left_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            (source / "legacy.mp4").parent.mkdir(parents=True, exist_ok=True)
            (source / "legacy.mp4").write_bytes(b"synthetic legacy mock video")
            old_probe_shape = {
                "duration_s": 4.0, "width": 640, "height": 360, "fps": 30.0,
                "has_audio": False, "taken_at": "2024-01-02T10:00:00",
            }
            with (
                patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),
                patch("photo_inventory.project_scan._probe_video", return_value=old_probe_shape),
                patch("photo_inventory.project_scan._write_video_preview", return_value=("ready", None)),
            ):
                manifest = scan_project(
                    source, "legacy-candidate", project_dir=project, gallery_state_path=root / "gallery.json",
                )
            record = manifest["photos"][0]
            self.assertEqual(record["taken_at"], "2024-01-02T10:00:00")
            self.assertNotIn("taken_at_provenance", record)
            self.assertFalse(any(key.startswith("_") for key in record))

    def test_preserved_missing_photo_is_not_used_as_video_offset_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            (source / "clip.mp4").parent.mkdir(parents=True, exist_ok=True)
            (source / "clip.mp4").write_bytes(b"synthetic video")
            preserved_photo = {
                "photo_id": "abcdef123456", "media_type": "photo", "relative_path": "missing.jpg",
                "taken_at": "2026-06-01T11:00:00+01:00", "legacy_marker": "preserve exactly",
            }
            candidate = _VideoTimeCandidate(
                datetime.fromisoformat("2026-06-01T10:00:00Z"), "creation_time", "aware_creation_time",
            )
            probe_result = {
                "duration_s": 4.0, "width": 640, "height": 360, "fps": 30.0,
                "has_audio": False, "taken_at": "2026-06-01T10:00:00",
                "_time_candidate": candidate,
            }
            with (
                patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),
                patch("photo_inventory.project_scan._probe_video", return_value=probe_result),
                patch("photo_inventory.project_scan._write_video_preview", return_value=("ready", None)),
            ):
                manifest = scan_project(
                    source, "preserved-evidence", project_dir=project,
                    gallery_state_path=root / "gallery.json",
                    existing_manifest={"photos": [preserved_photo]},
                    preserve_missing_ids={preserved_photo["photo_id"]},
                )
            video = next(record for record in manifest["photos"] if record.get("media_type") == "video")
            preserved = next(record for record in manifest["photos"] if record.get("photo_id") == preserved_photo["photo_id"])
            self.assertEqual(video["taken_at"], "2026-06-01T10:00:00+00:00")
            self.assertEqual(video["taken_at_provenance"]["resolution"], "utc_fallback")
            self.assertEqual(preserved, preserved_photo)

    def test_scan_video_timestamp_warning_summary_is_conditional_and_counts_warn_and_fallback(self):
        candidate = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00Z"), "creation_time", "aware_creation_time",
        )

        def scan_fixture(root: Path, label: str, *, filename: str, with_photo: bool):
            source, project = root / f"source-{label}", root / f"project-{label}"
            video_path = source / "day" / filename
            video_path.parent.mkdir(parents=True, exist_ok=True)
            video_path.write_bytes(b"synthetic video bytes")
            if with_photo:
                _write_jpeg(source / "day" / "offset.jpg")

            def inspect_photo(path, *_args):
                has_offset = path.name == "offset.jpg"
                return {
                    "dimensions": {"width_px": 80, "height_px": 50},
                    "exif_orientation": 1,
                    "orientation": "landscape",
                    "exif_datetime": {
                        "value": "2026:06:01 11:00:00" if has_offset else None,
                        "timezone": "+01:00" if has_offset else None,
                    },
                    "gps": {"status": "brak"},
                    "read_status": "ok",
                    "read_error": None,
                }

            with (
                patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),
                patch("photo_inventory.project_scan.core._inspect_photo", side_effect=inspect_photo),
                patch("photo_inventory.project_scan._probe_video", return_value={
                    "duration_s": 4.0, "width": 640, "height": 360, "fps": 30.0,
                    "has_audio": False, "taken_at": "2026-06-01T10:00:00",
                    "_time_candidate": candidate,
                }),
                patch("photo_inventory.project_scan._write_video_preview", return_value=("ready", None)),
            ):
                return scan_project(
                    source, f"warning-{label}", project_dir=project,
                    gallery_state_path=root / f"gallery-{label}.json",
                )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clean = scan_fixture(root, "clean", filename="clip.mp4", with_photo=True)
            warned = scan_fixture(root, "warn", filename="20260601_120001.mp4", with_photo=True)
            fallback = scan_fixture(root, "fallback", filename="random.mp4", with_photo=False)

        timestamp_warning = lambda manifest: [
            warning for warning in manifest["warnings"]
            if warning.startswith("Kontrola czasu klipów:")
        ]
        clean_video = next(item for item in clean["photos"] if item.get("media_type") == "video")
        warned_video = next(item for item in warned["photos"] if item.get("media_type") == "video")
        fallback_video = next(item for item in fallback["photos"] if item.get("media_type") == "video")
        self.assertEqual(clean_video["taken_at_provenance"]["filename_check"], "n/d")
        self.assertEqual(timestamp_warning(clean), [])
        self.assertEqual(warned_video["taken_at_provenance"]["filename_delta_s"], 3601)
        self.assertEqual(warned_video["taken_at_provenance"]["filename_check"], "warn")
        self.assertEqual(timestamp_warning(warned), [
            "Kontrola czasu klipów: warn=1, utc_fallback=0 (próg warn: 1800 s).",
        ])
        self.assertEqual(fallback_video["taken_at_provenance"]["filename_check"], "n/d")
        self.assertEqual(timestamp_warning(fallback), [
            "Kontrola czasu klipów: warn=0, utc_fallback=1 (próg warn: 1800 s).",
        ])

    def test_place_label_rejects_coordinates_and_absolute_paths(self):
        from photo_inventory.project_scan import _safe_place_label

        self.assertEqual(_safe_place_label("Muttrah, Oman"), "Muttrah, Oman")
        self.assertIsNone(_safe_place_label("23.12345, 56.65432"))
        self.assertIsNone(_safe_place_label(r"C:\Photos\Oman"))

    def test_flat_scan_groups_timestamps_bursts_and_undated_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "flat", root / "project"
            source.mkdir()
            dates = {
                "IMG_001.jpg": "2026:07:01 10:00:00",
                "IMG_002.jpg": "2026:07:01 10:00:30",
                "IMG_003.jpg": "2026:07:01 12:00:00",
                "IMG_004.jpg": None,
            }
            for index, name in enumerate(dates):
                image = Image.new("RGB", (40 + index, 25), (index * 40, 70, 120))
                image.save(source / name, format="JPEG")
                image.close()

            def metadata(path, *_args):
                return {
                    "dimensions": {"width_px": 40, "height_px": 25},
                    "exif_orientation": 1,
                    "orientation": "landscape",
                    "exif_datetime": {"value": dates[path.name], "timezone": None},
                    "gps": {"status": "brak"},
                    "read_status": "ok",
                    "read_error": None,
                }

            with patch("photo_inventory.project_scan.core._inspect_photo", side_effect=metadata):
                manifest = scan_project(source, "flat-trip", project_dir=project, moment_gap_minutes=60)
            moments = json.loads((project / "moments.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["summary"]["moment_count"], 3)
            self.assertEqual(len(moments["episodes"]), 3)
            first_burst_ids = moments["episodes"][0]["bursts"][0]["photo_ids"]
            self.assertEqual(len(first_burst_ids), 2)
            self.assertEqual(len(moments["episodes"][0]["alternatives"][first_burst_ids[0]]), 1)
            self.assertEqual(moments["episodes"][-1]["kind"], "undated")
            self.assertEqual(len(moments["episodes"][-1]["photo_ids"]), 1)


class AiPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "model: models/mock-model\n"
            "batch_size: 10\n"
            "max_retries: 1\n"
            "describe_max_workers: 1\n"
            "retry_initial_delay_s: 0.1\n"
            "retry_max_delay_s: 0.2\n"
            "min_scenes: 3\n"
            "max_scenes: 8\n"
            "storyboard_visual_review: false\n",
            encoding="utf-8",
        )
        self.facts = self.root / "fakty.md"
        self.facts.write_text(
            "## Kontekst filmu\n"
            "- Temat: rodzinna podróż\n"
            "- Ton: ciepły i rzeczowy\n\n"
            "## Mapowanie folderów\n"
            "- Dzień 1 — spacer po mieście\n\n"
            "## Potwierdzone fakty\n"
            "- [F1] Podróż rozpoczęła się w kwietniu 2026 roku.\n\n"
            "## Zakazy\n"
            "- Nie wymyślaj nazw miejsc ani osób.\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_large_candidate_pool_is_balanced_across_moments_and_bursts(self):
        photos = []
        episodes = []
        for episode_index in range(6):
            ids = []
            bursts = []
            for burst_index in range(5):
                burst_ids = []
                for frame_index in range(10):
                    index = episode_index * 50 + burst_index * 10 + frame_index + 1
                    photo_id = f"{index:012x}"
                    ids.append(photo_id)
                    burst_ids.append(photo_id)
                    photos.append({"photo_id": photo_id, "relative_path": f"IMG_{index:04d}.jpg"})
                bursts.append({"burst_id": f"m{episode_index}-b{burst_index}", "photo_ids": burst_ids})
            episodes.append({"moment_id": f"m{episode_index}", "photo_ids": ids, "bursts": bursts})
        with patch("photo_inventory.candidates._technical_photo_score", side_effect=lambda path: float(int(path.stem, 16) % 97)):
            selected = select_vision_candidates(photos, {"episodes": episodes}, max_photos=60, preview_root=self.project / "previews")
        selected_ids = {photo["photo_id"] for photo in selected}
        self.assertEqual(len(selected), 60)
        self.assertEqual(len(selected_ids), 60)
        per_episode = [sum(photo_id in selected_ids for photo_id in episode["photo_ids"]) for episode in episodes]
        self.assertEqual(per_episode, [10] * 6)
        for episode in episodes:
            burst_counts = [sum(photo_id in selected_ids for photo_id in burst["photo_ids"]) for burst in episode["bursts"]]
            self.assertTrue(all(count > 0 for count in burst_counts))

        one_photo_moments = [{"moment_id": f"one-{i}", "photo_ids": [photo["photo_id"]], "bursts": [{"photo_ids": [photo["photo_id"]]}]} for i, photo in enumerate(photos)]
        with patch("photo_inventory.candidates._technical_photo_score", return_value=1.0):
            spread = select_vision_candidates(photos, {"episodes": one_photo_moments}, max_photos=10, preview_root=self.project / "previews")
        spread_indexes = [int(photo["photo_id"], 16) for photo in spread]
        self.assertEqual(len(spread), 10)
        self.assertGreater(spread_indexes[0], 1)
        self.assertLess(spread_indexes[-1], 300)
        self.assertTrue(all(right - left >= 20 for left, right in zip(spread_indexes, spread_indexes[1:])))

    def test_facts_are_optional_and_plain_notes_do_not_require_fact_tags(self):
        # An unrelated global facts file must not leak into a project that did
        # not explicitly opt in with --facts.
        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as cwd:
            try:
                os.chdir(cwd)
                Path("fakty.md").write_text(
                    "# Prywatne fakty do storyboardu\n\n## Kontekst\n- Temat: poprzednia podróż\n- [F1] Stary fakt.\n",
                    encoding="utf-8",
                )
                empty = load_film_facts()
            finally:
                os.chdir(previous_cwd)
        self.assertEqual(empty.text, "")
        self.assertEqual(empty.ids, frozenset())
        blank_file = self.root / "blank-facts.md"
        blank_file.write_text("\n", encoding="utf-8")
        self.assertEqual(load_film_facts(blank_file).text, "")
        self.assertEqual(resolve_topic_tone(empty, None, None), ("osobista opowieść z podróży", "naturalny, lekki i rzeczowy"))
        notes = self.root / "ordinary-notes.txt"
        notes.write_text("W drodze zgubiliśmy parasol.\nPogoda zmieniała się co godzinę.", encoding="utf-8")
        loose = load_film_facts(notes)
        self.assertEqual(loose.text, "W drodze zgubiliśmy parasol.\nPogoda zmieniała się co godzinę.")
        self.assertEqual(loose.ids, frozenset())

    def test_cli_streams_are_reconfigured_to_utf8_when_supported(self):
        class FakeStream:
            def __init__(self):
                self.calls = []

            def reconfigure(self, **kwargs):
                self.calls.append(kwargs)

        stdout, stderr = FakeStream(), FakeStream()
        with patch("photo_inventory.cli.sys.stdout", stdout), patch("photo_inventory.cli.sys.stderr", stderr):
            _configure_utf8_streams()
        self.assertEqual(stdout.calls, [{"encoding": "utf-8", "errors": "replace"}])
        self.assertEqual(stderr.calls, [{"encoding": "utf-8", "errors": "replace"}])

    def test_local_dotenv_key_precedes_environment_and_environment_is_fallback(self):
        dotenv_path = self.root / ".env"
        dotenv_path.write_text("GEMINI_API_KEY=local-dotenv-key\n", encoding="utf-8")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "process-environment-key"}):
            self.assertEqual(load_api_key(dotenv_path), "local-dotenv-key")

        dotenv_path.unlink()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "process-environment-key"}):
            self.assertEqual(load_api_key(dotenv_path), "process-environment-key")

    def test_creator_secret_is_fallback_when_environment_and_dotenv_are_absent(self):
        secret_root = self.root / "repo"
        (secret_root / "data").mkdir(parents=True)
        (secret_root / "data" / "creator_secrets.json").write_text(
            json.dumps({"GEMINI_API_KEY": "creator-local-key"}), encoding="utf-8"
        )
        absent_env = self.root / "missing.env"
        with patch("photo_inventory.ai.config.repository_root", return_value=secret_root), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(load_api_key(absent_env), "creator-local-key")

    def test_facts_parser_accepts_heading_levels_suffixes_and_unique_ids(self):
        path = self.root / "flexible-fakty.md"
        path.write_text(
            "## Kontekst filmu\n- Temat: podróż\n- Ton: lekki\n"
            "### Potwierdzone fakty — Oman\n"
            "- [F1] Pierwszy potwierdzony fakt.\n"
            "##### Szczegóły\n* [F2] Drugi potwierdzony fakt.\n"
            "## Uwagi niezwiązane z faktami\n- [F9] Ten identyfikator nie jest faktem.\n"
            "# Potwierdzone fakty (uzupełnienie)\n"
            "+ [F1] Powtórzony identyfikator jest liczony tylko raz.\n"
            "- [F3] Trzeci potwierdzony fakt.\n"
            "## Zakazy\n- Nie dopowiadaj nazw.\n",
            encoding="utf-8",
        )
        facts = load_film_facts(path)
        self.assertEqual(facts.ids, frozenset({"F1", "F2", "F3"}))

        no_heading = self.root / "no-facts-heading.md"
        no_heading.write_text(
            "## Kontekst filmu\n- Temat: podróż\n- Ton: lekki\n"
            "- [F4] Fakt z pliku bez osobnego nagłówka.\n",
            encoding="utf-8",
        )
        self.assertEqual(load_film_facts(no_heading).ids, frozenset({"F4"}))

    def test_scene_count_settings_are_loaded_and_order_checked(self):
        config = load_ai_config(self.config)
        self.assertEqual((config.min_scenes, config.max_scenes), (3, 8))
        defaults_path = self.root / "default-scene-counts.yaml"
        defaults_path.write_text("model: models/mock-model\n", encoding="utf-8")
        defaults = load_ai_config(defaults_path)
        self.assertEqual((defaults.min_scenes, defaults.max_scenes), (15, 35))
        self.assertEqual((config.max_vision_photos, config.pace), (150, "naturalne"))
        self.assertFalse(config.use_folder_tags)
        self.assertIsNone(config.vision_model, "legacy config without vision_model falls back to model")
        vision_config = self.root / "vision-model-config.yaml"
        vision_config.write_text(
            "model: models/main-flash\nvision_model: models/gemini-3.5-flash-lite\n",
            encoding="utf-8",
        )
        self.assertEqual(load_ai_config(vision_config).vision_model, "gemini-3.5-flash-lite")
        folder_context = self.root / "folder-context.yaml"
        folder_context.write_text("model: models/mock-model\nai:\n  use_folder_tags: true\n", encoding="utf-8")
        self.assertTrue(load_ai_config(folder_context).use_folder_tags)
        invalid = self.root / "invalid-scene-config.yaml"
        invalid.write_text("model: models/mock-model\nmin_scenes: 9\nmax_scenes: 8\n", encoding="utf-8")
        with self.assertRaisesRegex(AiError, "min_scenes.*max_scenes"):
            load_ai_config(invalid)
        unsafe = self.root / "unsafe-scene-config.yaml"
        unsafe.write_text("model: models/mock-model\nmax_scenes: 1001\n", encoding="utf-8")
        with self.assertRaisesRegex(AiError, "max_scenes.*1000"):
            load_ai_config(unsafe)

    def write_project(self, count: int = 1, *, with_vision_notes: bool = False) -> list[str]:
        previews = self.project / "previews"
        previews.mkdir(exist_ok=True)
        photos = []
        ids = []
        for index in range(1, count + 1):
            photo_id = f"{index:012x}"
            ids.append(photo_id)
            _write_jpeg(previews / f"{photo_id}.jpg", size=(80, 40))
            photos.append(_photo(photo_id, index=index))
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "project_id": "test-project",
            "source_root": "C:/private/photos",
            "photos": photos,
        }
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if with_vision_notes:
            notes = {
                "schema_version": VISION_NOTES_SCHEMA,
                "photos": [
                    {
                        "photo_id": photo_id,
                        "taken_at": photos[index].get("taken_at"),
                        "folder_tags": photos[index]["folder_tags"],
                        "place_label": photos[index]["place_label"],
                        "vision_notes": "Widać zabudowę miejską i ludzi spacerujących ulicą.",
                    }
                    for index, photo_id in enumerate(ids)
                ],
            }
            (self.project / "vision_notes.json").write_text(json.dumps(notes), encoding="utf-8")
        return ids

    @staticmethod
    def describe_response(kwargs: dict) -> SimpleNamespace:
        aliases = []
        for part in kwargs["contents"]:
            text = getattr(part, "text", None)
            if isinstance(text, str) and text.startswith("PHOTO_METADATA "):
                aliases.append(json.loads(text.removeprefix("PHOTO_METADATA "))["alias"])
        return SimpleNamespace(text=json.dumps({
            "photos": [
                {
                    "alias": alias,
                    "vision_notes": (
                        f"W testowym materiale widnieje kadrzero{next(_DESCRIBE_RESPONSE_SEQUENCE)} "
                        f"detaljeden{next(_DESCRIBE_RESPONSE_SEQUENCE)} formajeden{next(_DESCRIBE_RESPONSE_SEQUENCE)}."
                    ),
                }
                for alias in aliases
            ]
        }))

    def test_vision_response_guards_strong_markers_only_for_multi_item_photos(self):
        response_item_schema = VISION_RESPONSE_SCHEMA["properties"]["photos"]["items"]
        self.assertEqual(set(response_item_schema["properties"]), {"alias", "vision_notes"})
        self.assertEqual(set(response_item_schema["required"]), {"alias", "vision_notes"})
        self.assertEqual(MIN_DUPLICATE_GUARD_WORDS, 5)
        photo_batch = [{"photo_id": "photo-strong"}, {"photo_id": "photo-weak"}]
        response = {"photos": [
            {"alias": "D01", "vision_notes": "Klip prezentuje osobę stojącą przy jasnej ścianie."},
            {"alias": " d02 ", "vision_notes": "Kamera wideo stoi obok drewnianych drzwi."},
        ]}
        notes, missing, diagnostics = _parse_vision_response(response, photo_batch)
        self.assertEqual(missing, ["photo-strong"])
        self.assertEqual(set(notes), {"photo-weak"})
        self.assertTrue(any("STRONG marker" in message for message in diagnostics))

        video_batch = [{"photo_id": "video-1", "media_type": "video"}, {"photo_id": "video-2", "media_type": "video"}]
        video_response = {"photos": [
            {"alias": "D01", "vision_notes": "Klip prezentuje fale przechodzące przez kadr."},
            {"alias": "D02", "vision_notes": "Na łodzi porusza się jasny żagiel."},
        ]}
        video_notes, video_missing, _ = _parse_vision_response(video_response, video_batch)
        self.assertEqual(set(video_notes), {"video-1", "video-2"})
        self.assertEqual(video_missing, [])

        single_notes, single_missing, single_diagnostics = _parse_vision_response(
            {"photos": [{"alias": "D01", "vision_notes": response["photos"][0]["vision_notes"]}]},
            [photo_batch[0]],
        )
        self.assertEqual(set(single_notes), {"photo-strong"}, "a one-item initial request is not rejected by the batch guard")
        self.assertEqual(single_missing, [])
        self.assertFalse(any(message.startswith("type_marker_warning:") for message in single_diagnostics))

        retry_notes, retry_missing, retry_diagnostics = _parse_vision_response(
            {"photos": [{"alias": " D99 ", "vision_notes": response["photos"][0]["vision_notes"]}]},
            [photo_batch[0]],
            individual_retry=True,
        )
        self.assertEqual(retry_notes["photo-strong"], response["photos"][0]["vision_notes"])
        self.assertEqual(retry_missing, [])
        self.assertTrue(any(message.startswith("type_marker_warning:") for message in retry_diagnostics))
        self.assertTrue(any("skorygowano przekręcony alias" in message for message in retry_diagnostics))

    def test_vision_response_duplicate_guard_threshold_and_single_item_retry(self):
        long_description = "Na jasnej plaży stoi stary samochód obok wysokich palm."
        batch = [{"photo_id": "photo-1"}, {"photo_id": "photo-2"}, {"photo_id": "photo-3"}]
        notes, missing, diagnostics = _parse_vision_response({"photos": [
            {"alias": "D01", "vision_notes": long_description},
            {"alias": "D02", "vision_notes": long_description.lower()},
            {"alias": "D03", "vision_notes": "Zielona łódź płynie wzdłuż skalistego brzegu."},
        ]}, batch)
        self.assertEqual(set(missing), {"photo-1", "photo-2"})
        self.assertEqual(set(notes), {"photo-3"})
        self.assertTrue(any("długie zduplikowane opisy" in message for message in diagnostics))

        short = "Plaża morska."
        short_notes, short_missing, short_diagnostics = _parse_vision_response({"photos": [
            {"alias": "D01", "vision_notes": short},
            {"alias": "D02", "vision_notes": short.lower()},
        ]}, batch[:2])
        self.assertEqual(set(short_notes), {"photo-1", "photo-2"})
        self.assertEqual(short_missing, [])
        self.assertTrue(any("krótkie zduplikowane opisy" in message for message in short_diagnostics))

        retry_notes, retry_missing, retry_diagnostics = _parse_vision_response(
            {"photos": [{"alias": "D01", "vision_notes": long_description}]},
            [batch[0]],
            individual_retry=True,
        )
        self.assertEqual(retry_notes, {"photo-1": long_description})
        self.assertEqual(retry_missing, [])
        self.assertFalse(any("zduplikowane opisy" in message for message in retry_diagnostics))

    def test_vision_response_unknown_and_repeated_aliases_retry_multielement_targets(self):
        batch = [{"photo_id": "photo-1"}, {"photo_id": "photo-2"}, {"photo_id": "photo-3"}]
        repeated_notes, repeated_missing, repeated_diagnostics = _parse_vision_response({"photos": [
            {"alias": "D01", "vision_notes": "Pierwszy kadr przedstawia czerwony samochód."},
            {"alias": "d01", "vision_notes": "Druga wersja opisu tego samego aliasu."},
            {"alias": "D03", "vision_notes": "Zielona łódź płynie obok skalistego brzegu."},
        ]}, batch)
        self.assertEqual(repeated_missing, ["photo-1", "photo-2"])
        self.assertEqual(set(repeated_notes), {"photo-3"})
        self.assertTrue(any("powtórzone aliasy" in message for message in repeated_diagnostics))

        unknown_notes, unknown_missing, unknown_diagnostics = _parse_vision_response({"photos": [
            {"alias": "D01", "vision_notes": "Pierwszy kadr przedstawia czerwony samochód."},
            {"alias": "D02", "vision_notes": "Nad jasną plażą płyną chmury."},
            {"alias": "D99", "vision_notes": "Nieznany element przedstawia zieloną łódź."},
        ]}, batch)
        self.assertEqual(unknown_notes, {})
        self.assertEqual(unknown_missing, ["photo-1", "photo-2", "photo-3"])
        self.assertTrue(any("nieznany alias w wieloelementowej partii" in message for message in unknown_diagnostics))

        corrected_notes, corrected_missing, corrected_diagnostics = _parse_vision_response(
            {"photos": [{"alias": "D1", "vision_notes": "Jasna plaża i skalisty brzeg."}]},
            [batch[0]],
            individual_retry=True,
        )
        self.assertEqual(corrected_notes, {"photo-1": "Jasna plaża i skalisty brzeg."})
        self.assertEqual(corrected_missing, [])
        self.assertTrue(any("skorygowano przekręcony alias" in message for message in corrected_diagnostics))

    def test_describe_aggregates_persistent_type_markers_from_single_retries(self):
        self.write_project(10)
        manifest_photos = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]
        selected_order = sorted(manifest_photos, key=lambda photo: (photo.get("taken_at") or "", photo["relative_path"]))
        target_id = selected_order[4]["photo_id"]
        target_alias = "D05"
        marker_description = "Klip prezentuje osobę przy kamiennej ścianie obok zielonych roślin."

        def persistent_marker(kwargs, call_number):
            response = json.loads(self.describe_response(kwargs).text)
            expected_alias = target_alias if call_number == 1 else "D01"
            for item in response["photos"]:
                if item["alias"] == expected_alias:
                    item["vision_notes"] = marker_description
            return SimpleNamespace(text=json.dumps(response))

        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=FakeClient(persistent_marker), sleep=lambda _delay: None, stream=output,
            )
        self.assertEqual(result["completed_count"], 10)
        self.assertEqual(result["api_calls"], 2)
        self.assertEqual(result["type_marker_warning_ids"], [target_id])
        self.assertIn(f"type_marker_warning — STRONG marker utrzymał się po indywidualnym ponowieniu dla photo_id: {target_id}", output.getvalue())
        saved = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        saved_target = next(item for item in saved["photos"] if item["photo_id"] == target_id)
        self.assertEqual(saved_target["vision_notes"], marker_description)

    def test_describe_retries_long_exact_duplicates_but_only_warns_on_short_duplicates(self):
        self.write_project(10)
        manifest_photos = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]
        selected_order = sorted(manifest_photos, key=lambda photo: (photo.get("taken_at") or "", photo["relative_path"]))
        long_duplicate_ids = {photo["photo_id"] for photo in selected_order[:2]}
        long_duplicate_aliases = {"D01", "D02"}
        long_description = "Na jasnej plaży stoi stary samochód obok wysokich palm."

        def long_duplicate_response(kwargs, call_number):
            response = json.loads(self.describe_response(kwargs).text)
            for item in response["photos"]:
                if (call_number == 1 and item["alias"] in long_duplicate_aliases) or call_number in (2, 3):
                    item["vision_notes"] = long_description
            return SimpleNamespace(text=json.dumps(response))

        long_output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            long_result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=FakeClient(long_duplicate_response), sleep=lambda _delay: None,
                stream=long_output,
            )
        self.assertEqual(long_result["completed_count"], 10)
        self.assertEqual(long_result["api_calls"], 3)
        self.assertIn("długie zduplikowane opisy", long_output.getvalue())
        saved = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        duplicate_notes = [item["vision_notes"] for item in saved["photos"] if item["photo_id"] in long_duplicate_ids]
        self.assertEqual(duplicate_notes, [long_description, long_description])

        self.write_project(10)
        notes_path = self.project / "vision_notes.json"
        if notes_path.exists():
            notes_path.unlink()
        short_manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]
        short_order = sorted(short_manifest, key=lambda photo: (photo.get("taken_at") or "", photo["relative_path"]))
        short_duplicate_ids = {photo["photo_id"] for photo in short_order[:2]}
        short_duplicate_aliases = {"D01", "D02"}
        short_description = "Plaża morska."

        def short_duplicate_response(kwargs, _call):
            response = json.loads(self.describe_response(kwargs).text)
            for item in response["photos"]:
                if item["alias"] in short_duplicate_aliases:
                    item["vision_notes"] = short_description
            return SimpleNamespace(text=json.dumps(response))

        short_output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            short_result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=FakeClient(short_duplicate_response), sleep=lambda _delay: None,
                stream=short_output,
            )
        self.assertEqual(short_result["completed_count"], 10)
        self.assertEqual(short_result["api_calls"], 1)
        self.assertIn("Ostrzeżenie: odpowiedź partii 1 —", short_output.getvalue())
        self.assertIn("krótkie zduplikowane opisy", short_output.getvalue())
        saved = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        duplicate_notes = [item["vision_notes"] for item in saved["photos"] if item["photo_id"] in short_duplicate_ids]
        self.assertEqual(duplicate_notes, [short_description, short_description])

    def test_dry_run_prints_plan_without_calling_mock_sdk(self):
        self.write_project(11)
        fake = FakeClient(lambda _kwargs, _call: self.fail("dry-run must not call the SDK"))
        output = io.StringIO()

        result = run_describe(
            "test-project",
            config_path=self.config,
            project_dir=self.project,
            client=fake,
            stream=output,
        )

        self.assertTrue(result["dry_run"])
        self.assertEqual(result["pending_count"], 11)
        self.assertEqual(result["batches"], 2)
        self.assertEqual(result["type_marker_warning_ids"], [])
        self.assertIsNone(result["audit_summary"])
        self.assertEqual(fake.models.calls, [])
        self.assertIn("TRYB DRY-RUN", output.getvalue())
        self.assertIn("model Vision z config.yaml: mock-model", output.getvalue())
        self.assertIn("Partie: 2", output.getvalue())
        self.assertIn("Pola metadanych wysyłane dla każdego zdjęcia: alias, taken_at, place_label.", output.getvalue())
        self.assertNotIn("latitude_decimal_degrees", output.getvalue())
        self.assertIn("Obraz D01:", output.getvalue())
        self.assertNotIn('"photo_id":', output.getvalue())

    def test_describe_dry_run_leaves_every_project_file_unchanged_and_keeps_plan(self):
        def write_synthetic_project(project_dir: Path, *, photo_count: int, video_count: int = 0):
            preview_dir = project_dir / "previews"
            preview_dir.mkdir(parents=True)
            records = []
            photo_ids = []
            for index in range(photo_count):
                photo_id = f"{index + 1:012x}"
                photo_ids.append(photo_id)
                _write_jpeg(preview_dir / f"{photo_id}.jpg", size=(80, 40))
                records.append(_photo(photo_id, index=index + 1))
            for index in range(video_count):
                video_id = f"{0xabc0 + index:012x}"
                _write_jpeg(preview_dir / f"{video_id}.jpg", size=(80, 40))
                records.append({
                    **_photo(video_id, index=photo_count + index + 1),
                    "relative_path": f"clips/clip-{index}.mp4",
                    "media_type": "video",
                    "duration_s": 8.0 + index,
                    "has_audio": False,
                })
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA,
                "project_id": "test-project",
                "source_root": str(project_dir / "source"),
                "photos": records,
            }), encoding="utf-8")
            return photo_ids

        cases = (
            ("default", 4, 0, {}, 4, 0, 1, 0),
            ("video-budget", 4, 4, {"max_vision_photos": 3, "include_videos": True}, 2, 1, 1, 1),
            ("explicit-photo-ids", 4, 0, {"photo_ids": "first-two"}, 2, 0, 1, 0),
        )
        for name, photo_count, video_count, options, expected_photos, expected_videos, expected_photo_batches, expected_video_batches in cases:
            with self.subTest(case=name):
                project_dir = self.root / f"dry-run-{name}"
                photo_ids = write_synthetic_project(
                    project_dir, photo_count=photo_count, video_count=video_count,
                )
                run_options = dict(options)
                if run_options.get("photo_ids") == "first-two":
                    run_options["photo_ids"] = photo_ids[:2]
                expected_pending = expected_photos + expected_videos
                expected_result = {
                    "dry_run": True,
                    "model": "mock-model",
                    "pending_count": expected_pending,
                    "batches": expected_photo_batches + expected_video_batches,
                    "photo_batches": expected_photo_batches,
                    "video_batches": expected_video_batches,
                    "audit_summary": None,
                    "type_marker_warning_ids": [],
                }
                before = _project_file_hashes(project_dir)
                output = io.StringIO()
                result = run_describe(
                    "test-project", config_path=self.config, project_dir=project_dir,
                    stream=output, **run_options,
                )
                after = _project_file_hashes(project_dir)
                self.assertEqual(after, before, "dry-run must not add or alter any project file")
                self.assertEqual(result, expected_result)
                plan = output.getvalue()
                self.assertIn("TRYB DRY-RUN", plan)
                self.assertIn(
                    f"Do opisania: {expected_photos} zdjęć i {expected_videos} klipów; 0 już zapisanych i pominiętych.",
                    plan,
                )
                self.assertIn(
                    f"Partie: {expected_photo_batches + expected_video_batches} "
                    f"(zdjęcia {expected_photo_batches} + klipy {expected_video_batches}, "
                    "rozmiar każdej partii maks. 10).",
                    plan,
                )

    def test_describe_dry_run_keeps_run_concepts_on_the_preexisting_pool(self):
        photo_ids = self.write_project(8, with_vision_notes=True)
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        moments = build_moments(manifest["photos"])
        prior_pool = photo_ids[:2]
        moments["vision_photo_ids"] = prior_pool
        (self.project / "moments.json").write_text(json.dumps(moments), encoding="utf-8")
        without_dry_run = self.root / "without-dry-run"
        shutil.copytree(self.project, without_dry_run)

        dry = run_describe(
            "test-project", config_path=self.config, project_dir=self.project,
            max_vision_photos=3, stream=io.StringIO(),
        )
        after_pool = [photo["photo_id"] for photo in _story_photo_pool(self.project, manifest["photos"])]
        control_pool = [photo["photo_id"] for photo in _story_photo_pool(without_dry_run, manifest["photos"])]
        after_concepts = run_concepts(
            "test-project", config_path=self.config, facts_path=self.facts,
            project_dir=self.project, execute=False, stream=io.StringIO(),
        )
        control_concepts = run_concepts(
            "test-project", config_path=self.config, facts_path=self.facts,
            project_dir=without_dry_run, execute=False, stream=io.StringIO(),
        )

        self.assertEqual(dry["pending_count"], 0, "the selected candidates already have synthetic notes")
        self.assertEqual(control_pool, prior_pool)
        self.assertEqual(after_pool, control_pool)
        self.assertEqual(after_concepts["photo_count"], control_concepts["photo_count"])
        self.assertEqual(control_concepts["photo_count"], len(prior_pool))

    def test_dry_run_then_execute_matches_execute_only_for_pool_alternatives_and_notes(self):
        photo_ids = self.write_project(8)
        execute_only = self.root / "execute-only"
        shutil.copytree(self.project, execute_only)
        requested_ids = [photo_ids[-1]]

        def fixed_response(kwargs, _call):
            aliases = [
                json.loads(part.text.removeprefix("PHOTO_METADATA "))["alias"]
                for part in kwargs["contents"]
                if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
            ]
            return SimpleNamespace(text=json.dumps({
                "photos": [
                    {"alias": alias, "vision_notes": "W kadrze widać jasną fasadę, przechodniów oraz autobus."}
                    for alias in aliases
                ]
            }))

        dry = run_describe(
            "test-project", config_path=self.config, project_dir=self.project,
            max_vision_photos=3, stream=io.StringIO(),
        )
        self.assertEqual(dry["pending_count"], 3)

        results = []
        for project_dir in (self.project, execute_only):
            with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
                "photo_inventory.vision_index.model_status", return_value={"ready": False},
            ), patch(
                "photo_inventory.candidates._technical_photo_score",
                side_effect=lambda path: float(int(path.stem, 16)),
            ):
                results.append(run_describe(
                    "test-project", config_path=self.config, project_dir=project_dir,
                    max_vision_photos=3, photo_ids=requested_ids, execute=True,
                    client=FakeClient(fixed_response), sleep=lambda _delay: None, stream=io.StringIO(),
                ))

        snapshots = []
        for project_dir in (self.project, execute_only):
            moments = json.loads((project_dir / "moments.json").read_text(encoding="utf-8"))
            notes = json.loads((project_dir / "vision_notes.json").read_text(encoding="utf-8"))
            snapshots.append((
                moments["vision_photo_ids"],
                [episode["alternatives"] for episode in moments["episodes"]],
                notes,
            ))
        self.assertTrue(all(result["completed_count"] == 1 for result in results))
        self.assertEqual(snapshots[0][0], snapshots[1][0], "vision_photo_ids differ after a dry-run prefix")
        self.assertEqual(snapshots[0][1], snapshots[1][1], "alternatives differ after a dry-run prefix")
        self.assertEqual(snapshots[0][2], snapshots[1][2], "vision_notes.json differs after a dry-run prefix")

    def test_execute_persists_vision_pool_before_first_api_failure(self):
        self.write_project(8)
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        photos = manifest["photos"]
        expected = select_vision_candidates(
            photos, build_moments(photos), max_photos=3, preview_root=self.project / "previews",
        )
        expected.sort(key=lambda photo: (photo.get("taken_at") or "", photo.get("relative_path") or ""))
        expected_ids = [photo["photo_id"] for photo in expected]

        def fail_first_batch(_kwargs, _call):
            raise FakeHttpError(400)

        fake = FakeClient(fail_first_batch)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.vision_index.model_status", return_value={"ready": False},
        ):
            with self.assertRaises(AiError):
                run_describe(
                    "test-project", config_path=self.config, project_dir=self.project,
                    max_vision_photos=3, execute=True, client=fake,
                    sleep=lambda _delay: None, stream=io.StringIO(),
                )
        saved = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["vision_photo_ids"], expected_ids)
        # One budgeted attempt, then one retry without thinking_config (any 400 on a budgeted call is retried once).
        self.assertEqual(len(fake.models.calls), 2)
        self.assertIsNone(fake.models.calls[1]["config"].thinking_config)

    def test_execute_persists_pool_even_when_no_media_is_pending(self):
        photo_ids = self.write_project(8, with_vision_notes=True)
        fake = FakeClient(lambda _kwargs, _call: self.fail("completed media must not call the fake client"))
        with patch("photo_inventory.vision_index.model_status", return_value={"ready": False}):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                max_vision_photos=0, execute=True, client=fake, stream=io.StringIO(),
            )
        moments = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))
        self.assertEqual(result["completed_count"], 8)
        self.assertEqual(result["api_calls"], 0)
        self.assertEqual(moments["vision_photo_ids"], photo_ids)
        self.assertEqual(fake.models.calls, [])

    def test_describe_audits_saved_notes_and_returns_lightweight_summary(self):
        self.write_project(2)
        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=fake, sleep=lambda _delay: None, stream=output,
            )
        self.assertEqual(result["completed_count"], 2)
        self.assertEqual(result["audit_summary"]["entries"], 2)
        self.assertEqual(result["audit_summary"]["strong"], 0)
        self.assertEqual(result["audit_summary"]["exact"], 0)
        self.assertNotIn("Ostrzeżenie: audyt vision_notes.json", output.getvalue())
        saved = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        self.assertEqual(len(saved["photos"]), 2)

    def test_describe_audit_error_is_reported_without_undoing_saved_notes(self):
        self.write_project(2)
        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.ai.pipeline.audit_vision_notes", side_effect=OSError("synthetic audit failure"),
        ):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=fake, sleep=lambda _delay: None, stream=output,
            )
        self.assertEqual(result["completed_count"], 2)
        self.assertIn("error", result["audit_summary"])
        self.assertIn("synthetic audit failure", output.getvalue())
        self.assertEqual(len(json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))["photos"]), 2)

    def test_describe_preselects_large_pool_and_persists_same_moment_alternatives(self):
        ids = self.write_project(12)
        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        output = io.StringIO()
        sent_ids = []

        def capture_preview(_folder, photo):
            sent_ids.append(photo["photo_id"])
            return b"synthetic-preview"

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.candidates._technical_photo_score", side_effect=lambda path: float(int(path.stem, 16))
        ), patch("photo_inventory.ai.pipeline._read_preview_bytes", side_effect=capture_preview):
            result = run_describe(
                "test-project",
                config_path=self.config,
                project_dir=self.project,
                max_vision_photos=4,
                execute=True,
                client=fake,
                sleep=lambda _delay: None,
                stream=output,
            )
        sent_aliases = [
            json.loads(part.text.removeprefix("PHOTO_METADATA "))["alias"]
            for part in fake.models.calls[0]["contents"]
            if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
        ]
        self.assertEqual(sent_aliases, ["D01", "D02", "D03", "D04"])
        self.assertEqual(len(sent_ids), 4)
        self.assertEqual(result["completed_count"], 4)
        self.assertIn("4/4 wybranych zdjęć; w projekcie: 12", output.getvalue())
        moments = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))
        self.assertEqual(moments["vision_photo_ids"], sent_ids)
        alternatives = moments["episodes"][0]["alternatives"]
        self.assertTrue(alternatives[sent_ids[0]])
        self.assertEqual(len(alternatives[sent_ids[0]]), 11)

    def test_describe_uses_optional_vision_model_with_legacy_fallback(self):
        self.write_project(1)
        requested_models = []

        def record_model(kwargs, _call):
            requested_models.append(kwargs["model"])
            return self.describe_response(kwargs)

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=FakeClient(record_model), sleep=lambda _delay: None,
                stream=io.StringIO(),
            )
            (self.project / "vision_notes.json").unlink()
            vision_config = self.root / "vision-model-config.yaml"
            vision_config.write_text(
                "model: models/main-flash\nvision_model: models/gemini-3.5-flash-lite\n",
                encoding="utf-8",
            )
            run_describe(
                "test-project", config_path=vision_config, project_dir=self.project,
                execute=True, client=FakeClient(record_model), sleep=lambda _delay: None,
                stream=io.StringIO(),
            )
        self.assertEqual(requested_models, ["mock-model", "gemini-3.5-flash-lite"])

    def test_narration_style_rules_are_compact_and_fact_grounded(self):
        lines = [line for line in NARRATION_STYLE_RULES.splitlines() if line.strip()]
        self.assertLessEqual(len(lines), 16)
        self.assertIn("PRIORYTET:", lines[0])
        for marker in (
            "Wszystkie przykłady", "Na zdjęciu widać", "place_label", "taken_at",
            "vision_notes", "nie są autorytatywne", "nigdy nie zmyślaj",
            "Poranek w Omanie, jeszcze w miękkim świetle", "caption photo",
            "Pusty caption photo to rzadki wyjątek montażowy", "Nigdy dwa puste zdjęcia pod rząd",
            "Captiony photo prowadzą wspólny wątek", "pełnym, gramatycznie domkniętym",
            "urwanych zawieszeń/wielokropków", "powtarzanych otwarć",
            "2–3 sąsiednich photo", "0–3 na film", "1 na ok. 15 scen",
            "video/title_card", "3–7 słów", "czasu lektury",
            "video zachowuje caption=\"\"", "title_card", "Zaskocz mnie",
        ):
            self.assertIn(marker, NARRATION_STYLE_RULES)
        self.assertEqual(STORYBOARD_RESPONSE_SCHEMA["properties"]["scenes"]["items"]["properties"]["caption"]["minLength"], 0)
        for marker in ("pierwszeństwo", "Nigdy nie znosi", "vision_notes", "video/title_card", "formatu odpowiedzi"):
            self.assertIn(marker, EDIT_STYLE_OVERRIDE_RULE)
        self.assertNotIn(EDIT_STYLE_OVERRIDE_RULE, CONCEPTS_SYSTEM_INSTRUCTION)
        self.assertNotIn(EDIT_STYLE_OVERRIDE_RULE, STORYBOARD_SYSTEM_INSTRUCTION)

    def test_short_storyboard_above_new_default_minimum_passes_validation(self):
        photo_ids = [f"{index:012x}" for index in range(1, 17)]
        result = _validate_storyboard(
            {"title": "Zwięzła historia", "scenes": [
                {"scene_order": index, "photo_id": photo_id, "caption": f"Kadr {index}.",
                 "duration_s": 4.5, "uncertain": False, "facts_used": []}
                for index, photo_id in enumerate(photo_ids, start=1)
            ]},
            allowed_photo_ids=set(photo_ids), allowed_fact_ids=frozenset(),
            min_scenes=15, max_scenes=35,
        )
        self.assertEqual(len(result["scenes"]), 16)
        self.assertEqual([scene["duration_s"] for scene in result["scenes"]], [4.5] * 16)

    def test_story_prompt_prefers_quality_over_fillers_within_requested_range(self):
        prompt = _story_prompt(
            "podróż", "naturalny", FilmFacts("", frozenset(), None, None), [],
            min_scenes=15, max_scenes=35, pace="dynamiczne",
        )
        self.assertIn("jakość, konkretność i spójność z koncepcją są ważniejsze", prompt)
        self.assertIn("nigdy nie dodawaj scen-wypełniaczy", prompt)
        self.assertIn("jawnie ustawiony zakres 15–35 scen", prompt)
        self.assertIn("Tempo dynamiczne", prompt)
        self.assertIn("podpisane 3.5–4.2 s", prompt)

    def test_concepts_beats_schema_validation_and_moment_id_filtering(self):
        concept_schema = STORY_CONCEPTS_RESPONSE_SCHEMA["properties"]["concepts"]["items"]
        beats_schema = concept_schema["properties"]["beats"]
        self.assertEqual((beats_schema["minItems"], beats_schema["maxItems"]), (3, 5))
        beat_schema = beats_schema["items"]
        self.assertEqual(set(beat_schema["required"]), {"beat_index", "title", "summary", "moment_ids", "anchor_photo_ids"})
        self.assertIn("beats", concept_schema["required"])
        self.assertEqual(concept_schema["properties"]["beats"]["minItems"], 3)
        response = {"questions": [], "concepts": [
            {"id": index, "working_title": f"Plan {index}", "narrative_approach": "Początek. Rozwinięcie. Finał.",
             "beats": [{"beat_index": beat, "title": f"Etap {beat}", "summary": "Rola zakotwiczona w materiale.",
                        "moment_ids": ["moment-real", "moment-fake"],
                        "anchor_photo_ids": ["photo-real", "photo-fake"]} for beat in (1, 2, 3)]}
            for index in (1, 2, 3)
        ]}
        diagnostics = []
        cleaned = _validate_concepts(
            response, allowed_moment_ids={"moment-real"}, allowed_photo_ids={"photo-real"},
            beat_diagnostics=diagnostics,
        )
        self.assertEqual(cleaned["concepts"][0]["beats"][0]["moment_ids"], ["moment-real"])
        self.assertEqual(cleaned["concepts"][0]["beats"][0]["anchor_photo_ids"], ["photo-real"])
        self.assertEqual(diagnostics[0]["filtered_ids_count"], 6)
        self.assertFalse(diagnostics[0]["retry_needed"], "one invalid ID must not invalidate an otherwise grounded beat")
        legacy = _validate_concepts({"questions": [], "concepts": [
            {"id": index, "working_title": f"Legacy {index}", "narrative_approach": "Początek. Środek. Koniec."}
            for index in (1, 2, 3)
        ]})
        self.assertNotIn("beats", legacy["concepts"][0])

    def test_previous_concept_history_deduplicates_and_keeps_last_nine(self):
        history = [
            {"working_title": f"Pomysł {index}", "summary": f"Opis {index}. Druga myśl."}
            for index in range(1, 11)
        ]
        document = {
            "previous_concepts": [history[0], history[1], *history],
            "concepts": [
                {"working_title": "Pomysł 10", "narrative_approach": "Opis 10. Dalszy opis."},
                {"working_title": "Nowy tytuł", "narrative_approach": "Nowy opis. Dalszy opis."},
            ],
        }
        saved = _concept_history(document)
        self.assertEqual(len(saved), 9)
        self.assertEqual([item["working_title"] for item in saved][-2:], ["Pomysł 10", "Nowy tytuł"])
        self.assertEqual(len({(item["working_title"], item["summary"]) for item in saved}), 9)

    def test_regenerating_concepts_sends_history_and_answers_and_saves_cumulative_history(self):
        ids = self.write_project(2, with_vision_notes=True)
        old_doc = {
            "schema_version": "story-concepts-v1",
            "questions": [],
            "concepts": [
                {"id": index, "working_title": f"Stary pomysł {index}",
                 "narrative_approach": f"Streszczenie {index}. Rozwinięcie. Zakończenie."}
                for index in (1, 2, 3)
            ],
            "previous_concepts": [{"working_title": "Jeszcze starszy", "summary": "Dawny pomysł."}],
        }
        path = self.project / "story_concepts.json"
        path.write_text(json.dumps(old_doc), encoding="utf-8")
        observed = {}

        def response(kwargs, _call):
            observed["payload"] = json.loads(kwargs["contents"].split("danych JSON:\n", 1)[1])
            return SimpleNamespace(text=json.dumps({
                "questions": [],
                "concepts": [
                    {"id": index, "working_title": f"Nowy pomysł {index}",
                     "narrative_approach": "Konkretna nazwa Omanu prowadzi opowieść. Druga myśl. Trzecia myśl."}
                    for index in (1, 2, 3)
                ],
            }))

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_concepts(
                "test-project", facts_path=self.facts, config_path=self.config, project_dir=self.project,
                answers="Gdzie rozpoczął się spacer?: W Muttrah.", execute=True, force=True,
                client=FakeClient(response), stream=io.StringIO(),
            )
        self.assertEqual(observed["payload"]["answers_to_questions"], "Gdzie rozpoczął się spacer?: W Muttrah.")
        history = observed["payload"]["previous_concepts_to_avoid"]
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0]["working_title"], "Jeszcze starszy")
        self.assertEqual(history[-1]["working_title"], "Stary pomysł 3")
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["previous_concepts"], history)
        self.assertEqual(len(ids), 2)

    def test_failed_concept_regeneration_preserves_old_file_and_history(self):
        self.write_project(1, with_vision_notes=True)
        path = self.project / "story_concepts.json"
        original = {
            "schema_version": "story-concepts-v1", "questions": [],
            "concepts": [{"id": index, "working_title": f"Old {index}", "narrative_approach": "A. B. C."} for index in (1, 2, 3)],
            "previous_concepts": [{"working_title": "Archive", "summary": "Stored summary."}],
        }
        original_bytes = json.dumps(original).encode()
        path.write_bytes(original_bytes)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            with self.assertRaises(AiError):
                run_concepts(
                    "test-project", config_path=self.config, project_dir=self.project,
                    execute=True, force=True,
                    client=FakeClient(lambda _kwargs, _call: (_ for _ in ()).throw(RuntimeError("model failed"))),
                    sleep=lambda _delay: None, stream=io.StringIO(),
                )
        self.assertEqual(path.read_bytes(), original_bytes)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["previous_concepts"], original["previous_concepts"])

    def test_empty_concept_beats_retry_then_fall_back_to_remaining_grounded_beats(self):
        ids = self.write_project(1, with_vision_notes=True)
        calls = []

        def response(_kwargs, call):
            calls.append(call)
            concepts = []
            for concept_id in (1, 2, 3):
                item = {
                    "id": concept_id,
                    "working_title": f"Etap {concept_id}",
                    "narrative_approach": "Początek. Rozwinięcie. Zakończenie.",
                }
                if call > 1:
                    item["beats"] = [
                        {"beat_index": 1, "title": "Prawdziwy etap", "summary": "Widać istotny kadr.",
                         "moment_ids": ["moment-001"], "anchor_photo_ids": [ids[0]]},
                        {"beat_index": 2, "title": "Nieosiągalny etap", "summary": "Brak powiązanego kadru.",
                         "moment_ids": ["nieistniejacy-moment"], "anchor_photo_ids": ["nieistniejace-id"]},
                        {"beat_index": 3, "title": "Kolejny brak", "summary": "Brak drugiego powiązania.",
                         "moment_ids": ["inny-nieistniejacy-moment"], "anchor_photo_ids": ["inne-nieistniejace-id"]},
                    ]
                concepts.append(item)
            return SimpleNamespace(text=json.dumps({"questions": [], "concepts": concepts}))

        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_concepts(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=FakeClient(response), sleep=lambda _delay: None, stream=output,
            )
        self.assertEqual(calls, [1, 2])
        self.assertEqual(result["attempts_used"], 2)
        self.assertEqual(result["filtered_ids_count"], 12)
        self.assertIn("ponawiam generowanie", output.getvalue())
        self.assertIn("zachowuję koncepcje i dostępne poprawne beaty", output.getvalue())
        saved = json.loads((self.project / "story_concepts.json").read_text(encoding="utf-8"))
        self.assertEqual([len(item.get("beats", [])) for item in saved["concepts"]], [1, 1, 1])
        self.assertEqual(saved["concepts"][0]["beats"][0]["anchor_photo_ids"], ids)

    def test_story_prompt_treats_beat_photo_anchors_as_optional_hints(self):
        prompt = _story_prompt(
            "podróż", "ciepły ton", FilmFacts("", frozenset(), None, None), [],
            min_scenes=1, max_scenes=3,
            concept={"id": 1, "working_title": "Szlak", "beats": [{
                "beat_index": 1, "title": "Początek", "summary": "Pierwszy moment.",
                "moment_ids": ["moment-001"], "anchor_photo_ids": ["ph-abc"],
            }]},
        )
        payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
        self.assertEqual(payload["selected_concept_beats"][0]["anchor_photo_ids"], ["ph-abc"])
        self.assertIn("podpowiedziami/kandydatami", prompt)
        self.assertIn("nie wciskaj ich na siłę", prompt)

    def test_user_facts_priority_is_in_concept_and_storyboard_prompts(self):
        self.assertIn("PRIORYTET KONTEKSTU UŻYTKOWNIKA", CONCEPTS_SYSTEM_INSTRUCTION)
        self.assertIn("odpowiedzi na pytania pomocnicze", CONCEPTS_SYSTEM_INSTRUCTION)
        self.assertIn("facts_md/user_notes", CONCEPTS_SYSTEM_INSTRUCTION)
        self.assertIn("PRIORYTET KONTEKSTU UŻYTKOWNIKA", STORYBOARD_SYSTEM_INSTRUCTION)
        self.assertIn("konkretnych nazw własnych", STORYBOARD_SYSTEM_INSTRUCTION)

    def test_generate_config_preserves_camelcase_property_ordering(self):
        story_plan_schema = STORYBOARD_RESPONSE_SCHEMA["properties"]["story_plan"]
        self.assertEqual(story_plan_schema["items"]["required"], ["beat_index", "title", "moment_ids", "note"])
        self.assertIn("beat_index", STORYBOARD_RESPONSE_SCHEMA["properties"]["scenes"]["items"]["properties"])
        google_module = ModuleType("google")
        genai_module = ModuleType("google.genai")
        genai_module.types = SimpleNamespace(
            GenerateContentConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        google_module.genai = genai_module
        with patch.dict(sys.modules, {"google": google_module, "google.genai": genai_module}):
            config = _generate_config(STORYBOARD_RESPONSE_SCHEMA, "test", 100)
        self.assertEqual(config.response_json_schema["propertyOrdering"], ["title", "story_plan", "scenes"])
        self.assertLess(list(config.response_json_schema["properties"]).index("story_plan"), list(config.response_json_schema["properties"]).index("scenes"))
        self.assertNotIn("property_ordering", config.response_json_schema)
        nested_plan = config.response_json_schema["properties"]["story_plan"]["items"]
        nested_scene = config.response_json_schema["properties"]["scenes"]["items"]
        self.assertEqual(nested_plan["propertyOrdering"], ["beat_index", "title", "moment_ids", "note"])
        self.assertIn("beat_index", nested_scene["propertyOrdering"])

    def test_real_google_genai_accepts_property_ordering_when_installed(self):
        try:
            from google.genai import types
        except ImportError:
            self.skipTest("google-genai SDK is not installed in this offline environment")
        config = types.GenerateContentConfig(
            system_instruction="test", response_mime_type="application/json",
            response_json_schema=STORYBOARD_RESPONSE_SCHEMA, max_output_tokens=100,
        )
        self.assertEqual(config.response_json_schema["propertyOrdering"], ["title", "story_plan", "scenes"])
        self.assertEqual(config.response_json_schema["properties"]["story_plan"]["items"]["propertyOrdering"], ["beat_index", "title", "moment_ids", "note"])
        self.assertIn("beat_index", config.response_json_schema["properties"]["scenes"]["items"]["propertyOrdering"])

    def test_plan_checks_cover_beats_chronology_and_narration_offline(self):
        storyboard = {
            "story_plan": [
                {"beat_index": 1, "title": "Start", "moment_ids": [], "note": "Start"},
                {"beat_index": 2, "title": "Finish", "moment_ids": [], "note": "Finish"},
                {"beat_index": 7, "title": "Unused", "moment_ids": [], "note": "No supported beat index"},
            ],
            "scenes": [
                {"scene_type": "photo", "photo_id": "late", "beat_index": 2, "caption": "Ujęcie kończy się…"},
                {"scene_type": "video", "photo_id": "early", "beat_index": 1, "caption": ""},
                {"scene_type": "photo", "photo_id": "undated", "beat_index": 9, "caption": ""},
                {"scene_type": "photo", "photo_id": "last", "caption": ""},
            ],
        }
        media = {
            "late": {"taken_at": "2026-04-03T10:00:00Z"},
            "early": {"taken_at": "2026-04-01T10:00:00Z"},
            "undated": {"taken_at": None},
            "last": {"taken_at": "not-a-timestamp"},
        }
        auto_checks = _build_plan_checks(storyboard, ordering_mode="auto", media_by_id=media)
        self.assertTrue(any("beat_index cofa" in warning for warning in auto_checks["warnings"]))
        self.assertTrue(any("poza zakresem" in warning for warning in auto_checks["warnings"]))
        self.assertTrue(any("Etap 7: nie ma przypisanej sceny" in warning for warning in auto_checks["warnings"]))
        self.assertTrue(any("wielokropkiem" in warning for warning in auto_checks["warnings"]))
        self.assertTrue(any("pusty podpis" in warning for warning in auto_checks["warnings"]))
        for index, scene in enumerate(storyboard["scenes"], start=1):
            scene["scene_order"] = index
        chronological_checks = _build_plan_checks(storyboard, ordering_mode="chronological", media_by_id=media)
        chronologically_sorted = _sort_chronological_scenes(storyboard["scenes"], media)
        self.assertEqual([scene["photo_id"] for scene in chronologically_sorted if scene["scene_type"] in {"photo", "video"}], ["early", "late", "undated", "last"])
        self.assertFalse(any("beat_index cofa" in warning for warning in chronological_checks["warnings"]))
        self.assertTrue(any("taken_at cofa chronologię" in warning for warning in chronological_checks["warnings"]))

    def test_storyboard_prompt_adds_voiceover_readability_only_when_selected(self):
        facts = FilmFacts("", frozenset(), None, None)
        subtitles = _story_prompt("podróż", "ciepło", facts, [], min_scenes=1, max_scenes=2)
        voiceover = _story_prompt(
            "podróż", "ciepło", facts, [], min_scenes=1, max_scenes=2,
            narration_mode="voiceover",
        )
        hint = "podpisy mają brzmieć naturalnie czytane na głos"
        self.assertNotIn(hint, subtitles)
        self.assertIn(hint, voiceover)
        self.assertIn("ukośników i nawiasów", voiceover)

    def test_story_prompt_video_opt_in_is_optional_and_respects_episode_context(self):
        facts = FilmFacts("", frozenset(), None, None)
        prompt = _story_prompt(
            "podróż", "ciepło", facts, [], min_scenes=1, max_scenes=10,
            include_videos=True,
        )
        for guidance in (
            "daje prawo, nie obowiązek, proponowania nowych klipów",
            "0 nowych scen video jest w pełni dopuszczalne",
            "Ta swoboda dotyczy wyłącznie nowych klipów",
            "zachowaj istniejące ręczne sceny video użytkownika",
            "odrębny epizod w moments.json jako ważniejszy od samej daty kalendarzowej",
            "w ramach tego samego nocnego epizodu nie czyni klipu obcym",
            "bez towarzyszących zdjęć",
            "nie pasują do sąsiednich scen ani aktywnego beatu",
            "oddziel title_card jako osobny epilog",
            "koncepcja celowo zakłada kontrast tematyczny albo układ nieliniowy",
        ):
            self.assertIn(guidance, prompt)

    def test_story_prompt_encodes_micro_sequences_and_ordering_hierarchy(self):
        facts = FilmFacts("", frozenset(), None, None)
        prompt = _story_prompt(
            "podróż", "ciepło", facts, [], min_scenes=1, max_scenes=20,
            moments={"episodes": []}, concept={"id": 1, "narrative_approach": "wspólny motyw"},
            ordering_mode="auto",
        )
        for marker in (
            "selected_concept ma pierwszeństwo", "względem taken_at",
            "nie sugeruj fałszywego porządku", "chronological — rzeczywista chronologia taken_at ma bezwzględne pierwszeństwo",
            "thematic/person", "2–3 sąsiednich scen photo", "vision_notes, moments lub notatki użytkownika",
            "nie może obejmować ani przecinać sceny video lub title_card",
            "0–3 sekwencje, najwyżej 1 na około 15 scen", "3–7 słów",
            "duration_s jest wskazówką wyłącznie w ramach podanego tempa",
            "nie skracaj sceny poniżej czasu potrzebnego na przeczytanie caption przez lektora",
            "Brzeg wygląda zwyczajnie. → Z bliska widać drobne kopczyki. → W jednym z nich ktoś mieszka.",
            "To wyłącznie ilustracja układu", "nie kopiuj obiektów ani sformułowań",
            "nie dziel zdań między sceny", "nie zaczynaj kolejnych podpisów tym samym rytmem",
        ):
            self.assertIn(marker, prompt)
        self.assertIn(NARRATION_STYLE_RULES, STORYBOARD_SYSTEM_INSTRUCTION)

    def test_stage_b_keeps_main_model_when_vision_model_is_configured(self):
        ids = self.write_project(1, with_vision_notes=True)
        vision_config = self.root / "vision-model-config.yaml"
        vision_config.write_text(
            "model: models/main-flash\nvision_model: models/gemini-3.5-flash-lite\n"
            "storyboard_visual_review: false\n",
            encoding="utf-8",
        )
        models_used = []

        def concepts_response(kwargs, _call):
            models_used.append(kwargs["model"])
            payload = json.loads(kwargs["contents"].split("danych JSON:\n", 1)[1])
            moment_id = payload["moments"]["episodes"][0]["moment_id"]
            return SimpleNamespace(text=json.dumps({
                "questions": [],
                "concepts": [
                    {"id": index, "working_title": f"Pomysł {index}", "narrative_approach": "Pierwsze zdanie. Drugie zdanie. Trzecie zdanie.",
                     "beats": [{"beat_index": beat, "title": f"Etap {beat}", "summary": "Kadr zakotwiczony w podróży.",
                                "moment_ids": [moment_id], "anchor_photo_ids": [ids[0]]} for beat in (1, 2, 3)]}
                    for index in (1, 2, 3)
                ],
            }))

        def storyboard_response(kwargs, _call):
            models_used.append(kwargs["model"])
            return SimpleNamespace(text=json.dumps({
                "title": "Krótka podróż",
                "scenes": [{
                    "scene_order": 1, "photo_id": ids[0], "caption": "Światło na ulicy.",
                    "duration_s": 5, "uncertain": False, "facts_used": [],
                }],
            }))

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_concepts(
                "test-project", config_path=vision_config, project_dir=self.project,
                execute=True, client=FakeClient(concepts_response), stream=io.StringIO(),
            )
            run_storyboard(
                "test-project", config_path=vision_config, project_dir=self.project,
                min_scenes=1, max_scenes=1, execute=True,
                client=FakeClient(storyboard_response), stream=io.StringIO(),
            )
        self.assertEqual(models_used, ["main-flash", "main-flash"])

    def test_describe_saves_partial_batch_and_repairs_single_misidentified_photo(self):
        ids = self.write_project(10)
        manifest_photos = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]
        selected_order = sorted(manifest_photos, key=lambda photo: (photo.get("taken_at") or "", photo["relative_path"]))
        missing_id = ids[4]
        missing_alias = f"D{[photo['photo_id'] for photo in selected_order].index(missing_id) + 1:02d}"

        def partial_then_corrected(kwargs, call_number):
            sent_aliases = [
                json.loads(part.text.removeprefix("PHOTO_METADATA "))["alias"]
                for part in kwargs["contents"]
                if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
            ]
            if call_number == 1:
                response = json.loads(self.describe_response(kwargs).text)
                response["photos"] = [item for item in response["photos"] if item["alias"] != missing_alias]
                return SimpleNamespace(text=json.dumps(response))
            self.assertEqual(sent_aliases, ["D01"])
            saved = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["photos"]), 9, "valid batch entries are persisted before the individual retry")
            return SimpleNamespace(text=json.dumps({
                "photos": [{"alias": "D99", "vision_notes": "Uzupełniony opis pojedynczego kadru."}]
            }))

        fake = FakeClient(partial_then_corrected)
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=fake, sleep=lambda _delay: None, stream=output,
            )
        self.assertEqual(result["completed_count"], 10)
        self.assertEqual(result["skipped_count"], 0)
        self.assertEqual(result["api_calls"], 2)
        saved = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        self.assertEqual({item["photo_id"] for item in saved["photos"]}, set(ids))
        self.assertIn("skorygowano przekręcony alias", output.getvalue())
        self.assertIn("9/10 elementów", output.getvalue())

    def test_describe_skips_unrecoverable_photo_and_continues_remaining_batches(self):
        self.write_project(11)
        manifest_photos = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]
        selected_order = sorted(manifest_photos, key=lambda photo: (photo.get("taken_at") or "", photo["relative_path"]))
        missing_id = selected_order[0]["photo_id"]

        def omit_one_then_finish(kwargs, call_number):
            sent_aliases = [
                json.loads(part.text.removeprefix("PHOTO_METADATA "))["alias"]
                for part in kwargs["contents"]
                if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
            ]
            if call_number == 1:
                response = json.loads(self.describe_response(kwargs).text)
                response["photos"] = [item for item in response["photos"] if item["alias"] != "D01"]
                return SimpleNamespace(text=json.dumps(response))
            if call_number in (2, 3):
                self.assertEqual(sent_aliases, ["D01"])
                return SimpleNamespace(text=json.dumps({"photos": []}))
            return self.describe_response(kwargs)

        fake = FakeClient(omit_one_then_finish)
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=fake, sleep=lambda _delay: None, stream=output,
            )
        self.assertEqual(result["completed_count"], 10)
        self.assertEqual(result["skipped_count"], 1)
        self.assertEqual(result["api_calls"], 4)
        self.assertIn(f"pominięto zdjęcie {missing_id} po 2 próbach", output.getvalue())
        saved_ids = {item["photo_id"] for item in json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))["photos"]}
        self.assertNotIn(missing_id, saved_ids)
        self.assertEqual(len(saved_ids), 10)

    def test_describe_sorts_selected_photos_chronologically_before_batching(self):
        self.write_project(12)
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for index, photo in enumerate(manifest["photos"]):
            photo["taken_at"] = f"2026-12-{12 - index:02d}T10:00:00+00:00"
            photo["relative_path"] = f"trip/{12 - index:02d}.jpg"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        chronological = sorted(manifest["photos"], key=lambda photo: (photo["taken_at"], photo["relative_path"]))
        expected_ids = [photo["photo_id"] for photo in chronological]
        sent_media_ids = []

        def capture_preview(_folder, photo):
            sent_media_ids.append(photo["photo_id"])
            return b"synthetic-preview"

        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.ai.pipeline.select_vision_candidates", return_value=list(reversed(manifest["photos"])),
        ), patch("photo_inventory.ai.pipeline._read_preview_bytes", side_effect=capture_preview):
            run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                max_vision_photos=12, execute=True, client=fake,
                sleep=lambda _delay: None, stream=io.StringIO(),
            )
        batches = []
        for call in fake.models.calls:
            metadata = [
                json.loads(part.text.removeprefix("PHOTO_METADATA "))
                for part in call["contents"]
                if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
            ]
            batches.append([item["alias"] for item in metadata])
            self.assertTrue(all("photo_id" not in item for item in metadata))
            for index, item in enumerate(metadata):
                label = call["contents"][2 + index * 3].text
                self.assertEqual(label, f"Obraz {item['alias']}:")
                self.assertIsNotNone(call["contents"][3 + index * 3].inline_data)
        expected_aliases = [
            [f"D{index:02d}" for index in range(1, 11)],
            ["D01", "D02"],
        ]
        self.assertEqual(batches, expected_aliases)
        self.assertEqual(sent_media_ids, expected_ids)
        moments = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))
        self.assertEqual(moments["vision_photo_ids"], expected_ids)

    def test_mixed_describe_keeps_chronology_and_excludes_provenance_from_gemini(self):
        photo_ids = self.write_project(12)
        source = self.root / "mixed-source"
        source.mkdir()
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_root"] = str(source)
        photo_minutes = tuple(range(0, 24, 2))
        for photo_id, minute in zip(photo_ids, photo_minutes):
            photo = next(item for item in manifest["photos"] if item["photo_id"] == photo_id)
            photo["taken_at"] = f"2026-06-01T10:{minute:02d}:00+00:00"
            photo["relative_path"] = f"photos/{photo_id}.jpg"
        video_ids = [f"abcdef123{index:03x}" for index in range(12)]
        video_minutes = tuple(range(1, 24, 2))
        for index, (video_id, minute) in enumerate(zip(video_ids, video_minutes)):
            relative_path = f"videos/clip-{index}.mp4"
            (source / relative_path).parent.mkdir(parents=True, exist_ok=True)
            (source / relative_path).write_bytes(b"synthetic video bytes")
            _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
            manifest["photos"].append({
                **_photo(video_id, index=index + 7),
                "relative_path": relative_path,
                "media_type": "video",
                "taken_at": f"2026-06-01T10:{minute:02d}:00+00:00",
                "taken_at_provenance": {
                    "source": "creation_time", "raw_value": "SYNTHETIC_RAW_PROVENANCE_NOT_FOR_GEMINI",
                    "resolution": "window_photo_offset", "applied_offset": "+00:00",
                    "evidence_photo_id": photo_ids[0],
                    "filename_delta_s": 900, "filename_check": "ok",
                },
                "duration_s": 12.0,
                "has_audio": True,
            })
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        all_ids = [*photo_ids, *video_ids]
        resumed_id = photo_ids[1]
        notes_path = self.project / "vision_notes.json"
        notes_path.write_text(json.dumps({
            "schema_version": VISION_NOTES_SCHEMA,
            "photos": [{"photo_id": resumed_id, "vision_notes": "Opis zapisany przed wznowieniem."}],
        }), encoding="utf-8")

        dry_output = io.StringIO()
        dry = run_describe(
            "test-project", config_path=self.config, project_dir=self.project,
            photo_ids=all_ids, include_videos=True, stream=dry_output,
        )
        self.assertEqual(dry["pending_count"], 23)
        self.assertEqual((dry["photo_batches"], dry["video_batches"], dry["batches"]), (2, 2, 4))
        self.assertIn("Partie: 4 (zdjęcia 2 + klipy 2", dry_output.getvalue())

        chronological = sorted(manifest["photos"], key=lambda photo: (photo.get("taken_at") or "", photo.get("relative_path") or ""))
        expected_photos = [photo["photo_id"] for photo in chronological if photo.get("media_type", "photo") != "video" and photo["photo_id"] != resumed_id]
        expected_videos = [photo["photo_id"] for photo in chronological if photo.get("media_type") == "video"]
        expected_batches = [expected_photos[:10], expected_photos[10:], expected_videos[:10], expected_videos[10:]]
        def alias_response(kwargs, _call):
            aliases = [
                json.loads(part.text.removeprefix("PHOTO_METADATA "))["alias"]
                for part in kwargs["contents"]
                if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
            ]
            return SimpleNamespace(text=json.dumps({
                "photos": [
                    {"alias": alias, "vision_notes": f"Opis testowy z aliasem {alias}."}
                    for alias in aliases
                ]
            }))

        fake = FakeClient(alias_response)
        execute_output = io.StringIO()

        photo_payload_ids = {}
        video_payload_ids = {}

        def synthetic_photo(_folder, photo):
            payload = f"synthetic-photo-image-{len(photo_payload_ids) + 1}".encode("ascii")
            photo_payload_ids[payload] = photo["photo_id"]
            return payload

        def synthetic_video(_folder, _manifest, photo):
            payload = f"synthetic-video-image-{len(video_payload_ids) + 1}".encode("ascii")
            video_payload_ids[payload] = photo["photo_id"]
            return payload

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.ai.pipeline._video_contact_sheet_bytes", side_effect=synthetic_video,
        ), patch("photo_inventory.ai.pipeline._read_preview_bytes", side_effect=synthetic_photo):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                photo_ids=all_ids, include_videos=True, execute=True, client=fake,
                sleep=lambda _delay: None, stream=execute_output,
            )

        actual_alias_batches = []
        for call, expected_batch in zip(fake.models.calls, expected_batches):
            metadata = [
                json.loads(part.text.removeprefix("PHOTO_METADATA "))
                for part in call["contents"]
                if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
            ]
            aliases = [item["alias"] for item in metadata]
            actual_alias_batches.append(aliases)
            self.assertEqual(aliases, [f"D{index:02d}" for index in range(1, len(expected_batch) + 1)])
            self.assertTrue(all("photo_id" not in item for item in metadata))
            self.assertTrue(all("taken_at_provenance" not in item for item in metadata))
            media_types = {item.get("media_type", "photo") for item in metadata}
            self.assertEqual(len(media_types), 1)
            is_video = media_types == {"video"}
            instruction = call["contents"][0].text
            if is_video:
                for marker in ("15%", "50%", "85%", "widoczny ruch", "bez dopowiadania dźwięku"):
                    self.assertIn(marker, instruction)
            else:
                self.assertNotRegex(instruction.casefold(), r"tryptyk|klip")
            request_text = " ".join([
                str(call.get("model", "")),
                repr(call.get("config")),
                *(part.text for part in call["contents"] if isinstance(getattr(part, "text", None), str)),
            ])
            self.assertNotIn("window_photo_offset", request_text)
            self.assertNotIn("filename_delta_s", request_text)
            self.assertNotIn("SYNTHETIC_RAW_PROVENANCE_NOT_FOR_GEMINI", request_text)
            self.assertNotIn("filename_check", request_text)
            for photo_id in all_ids:
                self.assertNotIn(photo_id, request_text, "raw manifest IDs must not be sent in headers, metadata, or labels")
            for index, (item, expected_id) in enumerate(zip(metadata, expected_batch)):
                alias = item["alias"]
                metadata_part = call["contents"][1 + index * 3]
                self.assertEqual(
                    json.loads(metadata_part.text.removeprefix("PHOTO_METADATA ")),
                    item,
                    "each Part sequence must begin with its metadata block",
                )
                label = call["contents"][2 + index * 3].text
                self.assertEqual(label, f"{'Tryptyk' if is_video else 'Obraz'} {alias}:")
                image_part = call["contents"][3 + index * 3]
                image_bytes = image_part.inline_data.data
                payload_ids = video_payload_ids if is_video else photo_payload_ids
                self.assertEqual(payload_ids[image_bytes], expected_id)
                for photo_id in all_ids:
                    self.assertNotIn(photo_id.encode("ascii"), image_bytes)
        self.assertEqual(actual_alias_batches, [
            [f"D{index:02d}" for index in range(1, len(batch) + 1)] for batch in expected_batches
        ])
        self.assertEqual(result["batches"], dry["batches"])
        self.assertEqual((result["photo_batches"], result["video_batches"], result["api_calls"]), (2, 2, 4))

        saved = json.loads(notes_path.read_text(encoding="utf-8"))
        saved_ids = [item["photo_id"] for item in saved["photos"]]
        expected_manifest_order = [item["photo_id"] for item in manifest["photos"] if item["photo_id"] in set(all_ids)]
        self.assertEqual(saved_ids, expected_manifest_order)
        self.assertEqual(set(saved_ids), set(all_ids))
        self.assertEqual(saved["schema_version"], VISION_NOTES_SCHEMA)
        self.assertTrue(all("photo_id" in item and "alias" not in item for item in saved["photos"]))
        saved_by_id = {item["photo_id"]: item["vision_notes"] for item in saved["photos"]}
        self.assertEqual(saved_by_id[resumed_id], "Opis zapisany przed wznowieniem.")
        for batch in expected_batches:
            for alias_index, photo_id in enumerate(batch, start=1):
                self.assertEqual(
                    saved_by_id[photo_id],
                    f"Opis testowy z aliasem D{alias_index:02d}.",
                    "D01..DN must map each response back to the corresponding manifest photo ID",
                )

    def test_describe_saves_each_batch_and_resumes_after_failure(self):
        self.write_project(11)
        manifest_photos = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))["photos"]
        chronological = sorted(
            manifest_photos,
            key=lambda photo: (photo.get("taken_at") or "", photo["relative_path"]),
        )
        batch_size = load_ai_config(self.config).batch_size
        completed_after_first_batch = {photo["photo_id"] for photo in chronological[:batch_size]}
        expected_partial_order = [
            photo["photo_id"] for photo in manifest_photos if photo["photo_id"] in completed_after_first_batch
        ]
        expected_manifest_order = [photo["photo_id"] for photo in manifest_photos]
        expected_retry_ids = [photo["photo_id"] for photo in chronological[batch_size:]]

        def fail_second_batch(kwargs, call_number):
            if call_number == 1:
                return self.describe_response(kwargs)
            partial = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
            partial_ids = [item["photo_id"] for item in partial["photos"]]
            self.assertEqual(
                partial_ids,
                expected_partial_order,
                "the first batch must be persisted in manifest order before the next request",
            )
            raise FakeHttpError(503)

        failed_client = FakeClient(fail_second_batch)
        execute_output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            with self.assertRaises(AiError):
                run_describe(
                    "test-project",
                    config_path=self.config,
                    project_dir=self.project,
                    execute=True,
                    client=failed_client,
                    sleep=lambda _delay: None,
                    stream=execute_output,
                )

        self.assertIn("TRYB EXECUTE", execute_output.getvalue())
        self.assertNotIn("TRYB DRY-RUN", execute_output.getvalue())
        notes_path = self.project / "vision_notes.json"
        saved = json.loads(notes_path.read_text(encoding="utf-8"))
        saved_ids = [item["photo_id"] for item in saved["photos"]]
        self.assertEqual(saved_ids, expected_partial_order)
        self.assertEqual(len(saved["photos"]), len(expected_partial_order))
        self.assertNotIn("gps", json.dumps(saved).lower())
        self.assertNotIn("relative_path", json.dumps(saved))
        self.assertEqual(len(failed_client.models.calls), 3, "second batch receives one retry after HTTP 503")

        def resume_from_partial(kwargs, _call):
            partial = json.loads(notes_path.read_text(encoding="utf-8"))
            partial_ids = [item["photo_id"] for item in partial["photos"]]
            self.assertEqual(partial_ids, expected_partial_order, "resume must start from the prior partial file")
            return self.describe_response(kwargs)

        resumed_client = FakeClient(resume_from_partial)
        resumed_media_ids = []

        def capture_resumed_preview(_folder, photo):
            resumed_media_ids.append(photo["photo_id"])
            return b"synthetic-resumed-preview"

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.ai.pipeline._read_preview_bytes", side_effect=capture_resumed_preview,
        ):
            result = run_describe(
                "test-project",
                config_path=self.config,
                project_dir=self.project,
                execute=True,
                client=resumed_client,
                sleep=lambda _delay: None,
                stream=io.StringIO(),
            )
        self.assertEqual(result["completed_count"], len(expected_manifest_order))
        self.assertEqual(result["api_calls"], 1)
        self.assertEqual(len(resumed_client.models.calls), 1)
        resumed_notes = json.loads(notes_path.read_text(encoding="utf-8"))
        self.assertEqual(
            [item["photo_id"] for item in resumed_notes["photos"]],
            expected_manifest_order,
        )
        resumed_aliases = [
            json.loads(part.text.removeprefix("PHOTO_METADATA "))["alias"]
            for part in resumed_client.models.calls[0]["contents"]
            if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
        ]
        self.assertEqual(resumed_aliases, ["D01"])
        self.assertEqual(resumed_media_ids, expected_retry_ids)

    def _write_visual_review_config(self, *, extra: int = 2) -> Path:
        path = self.root / "visual-review-config.yaml"
        path.write_text(
            "model: models/main-flash\n"
            "vision_model: models/vision-stage-a\n"
            "max_retries: 0\n"
            "retry_initial_delay_s: 0.1\n"
            "retry_max_delay_s: 0.2\n"
            "min_scenes: 2\n"
            "max_scenes: 3\n"
            "storyboard_visual_review: true\n"
            "storyboard_visual_max_candidates: 10\n"
            "storyboard_visual_thumbnail_px: 512\n"
            f"storyboard_oversample_extra: {extra}\n",
            encoding="utf-8",
        )
        return path

    @staticmethod
    def _stage_one_visual_story(ids, *, scene_order_ids=None, title_card=False):
        ordered_ids = scene_order_ids or ids
        scenes = []
        for index, photo_id in enumerate(ordered_ids, start=1):
            scenes.append({
                "scene_order": index,
                "photo_id": photo_id,
                "caption": f"ROBOCZY PODPIS {photo_id}",
                "duration_s": 4.5,
                "uncertain": index == 4,
                "facts_used": ["F1"],
                "beat_index": 1,
            })
            if title_card and index == 1:
                scenes.append({
                    "scene_order": index + 1,
                    "scene_type": "title_card",
                    "photo_id": None,
                    "caption": "Przejście do miasta",
                    "duration_s": 2.5,
                })
        # Keep requested order numbers contiguous after inserting an optional card.
        for index, scene in enumerate(scenes, start=1):
            scene["scene_order"] = index
        return {
            "title": "Wspomnienia z podróży",
            "story_plan": [{"beat_index": 1, "title": "Wyruszamy", "moment_ids": [], "note": "Pierwszy etap."}],
            "scenes": scenes,
        }

    def _write_stage_one_retry_config(self, output_tokens: int) -> None:
        self.config.write_text(
            "model: models/main-flash\n"
            f"storyboard_max_output_tokens: {output_tokens}\n"
            "storyboard_visual_review: false\n"
            "max_retries: 0\n",
            encoding="utf-8",
        )

    def test_response_json_keeps_exact_legacy_messages_and_identifies_max_tokens(self):
        from google.genai import types

        self.assertTrue(issubclass(AiInvalidJsonError, AiError))
        for reason in (
            types.FinishReason.MAX_TOKENS,
            "MAX_TOKENS",
            "FinishReason.MAX_TOKENS",
            "models.FinishReason.MAX_TOKENS",
        ):
            with self.subTest(finish_reason=reason):
                self.assertEqual(
                    _response_finish_reason(SimpleNamespace(candidates=[SimpleNamespace(finish_reason=reason)])),
                    "MAX_TOKENS",
                )
        for response in (
            SimpleNamespace(),
            SimpleNamespace(candidates=[]),
            SimpleNamespace(candidates=[SimpleNamespace()]),
            SimpleNamespace(candidates=None),
        ):
            with self.subTest(response=response):
                self.assertIsNone(_response_finish_reason(response))

        max_reason = SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)
        for response in (
            SimpleNamespace(text="", candidates=[max_reason]),
            SimpleNamespace(text="{", candidates=[max_reason]),
        ):
            with self.subTest(response=response):
                with self.assertRaises(AiInvalidJsonError) as raised:
                    _response_json(response)
                self.assertEqual(raised.exception.reason_code, "max_tokens")
                self.assertTrue(raised.exception.truncated)
                self.assertIn("limit tokenów wyjściowych", str(raised.exception))

        legacy_cases = (
            (SimpleNamespace(text="  ", candidates=[]), "empty_response", "Gemini nie zwrócił treści JSON; wynik nie został zapisany."),
            (SimpleNamespace(text="{", candidates=[]), "invalid_json", "Gemini zwrócił nieprawidłowy JSON; wynik nie został zapisany."),
            (SimpleNamespace(text="[]"), "invalid_json", "Odpowiedź Gemini musi być obiektem JSON."),
        )
        for response, reason_code, message in legacy_cases:
            with self.subTest(reason_code=reason_code):
                with self.assertRaises(AiInvalidJsonError) as raised:
                    _response_json(response)
                self.assertIsInstance(raised.exception, AiError)
                self.assertEqual(raised.exception.reason_code, reason_code)
                self.assertFalse(raised.exception.truncated)
                self.assertEqual(str(raised.exception), message)

    def _run_stage_one_retry_case(self, responses, *, output_tokens: int = 16384):
        ids = self.write_project(2, with_vision_notes=True)
        self._write_stage_one_retry_config(output_tokens)
        payloads = [json.dumps(item) if isinstance(item, dict) else item for item in responses]

        def generate(_kwargs, call_number):
            response = payloads[call_number - 1]
            if isinstance(response, BaseException):
                raise response
            if isinstance(response, str):
                return SimpleNamespace(text=response)
            return response

        client = FakeClient(generate)
        generated_configs = []

        def make_config(_schema, _instruction, max_output_tokens, **_kwargs):
            result = SimpleNamespace(max_output_tokens=max_output_tokens)
            generated_configs.append(result)
            return result

        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.ai.pipeline._generate_config", side_effect=make_config,
        ):
            result = run_storyboard(
                "test-project", config_path=self.config, facts_path=self.facts, project_dir=self.project,
                min_scenes=2, max_scenes=2, execute=True, client=client, stream=output,
            )
        return result, client, generated_configs, output.getvalue()

    def test_storyboard_stage_one_retries_max_tokens_with_fresh_larger_config(self):
        from google.genai import types

        first = SimpleNamespace(text="", candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)])
        valid = self._stage_one_visual_story(self.write_project(2, with_vision_notes=True))
        result, client, configs, output = self._run_stage_one_retry_case([first, valid])
        self.assertEqual(len(client.models.calls), 2)
        self.assertEqual(result["api_calls"], 2)
        self.assertEqual([item.max_output_tokens for item in configs], [16384, 32768])
        self.assertIsNot(configs[0], configs[1])
        self.assertEqual(client.models.calls[0]["config"].max_output_tokens, 16384)
        self.assertIn("max_tokens", output)
        self.assertIn("32768", output)
        self.assertEqual(result["scene_count"], 2)

    def test_storyboard_stage_one_at_token_ceiling_does_not_retry_or_save(self):
        from google.genai import types

        ids = self.write_project(2, with_vision_notes=True)
        self._write_stage_one_retry_config(32768)
        truncated = SimpleNamespace(text="", candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)])
        client = FakeClient(lambda _kwargs, _call: truncated)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            with self.assertRaises(AiInvalidJsonError) as raised:
                run_storyboard(
                    "test-project", config_path=self.config, facts_path=self.facts, project_dir=self.project,
                    min_scenes=2, max_scenes=2, execute=True, client=client, stream=io.StringIO(),
                )
        self.assertEqual(raised.exception.reason_code, "max_tokens")
        self.assertIn("zwiększyłoby koszt", str(raised.exception))
        self.assertEqual(len(client.models.calls), 1)
        self.assertFalse((self.project / "storyboard.json").exists())

    def test_storyboard_stage_one_retries_plain_invalid_json_with_same_limit(self):
        valid = json.dumps(self._stage_one_visual_story(self.write_project(2, with_vision_notes=True)))
        result, client, configs, output = self._run_stage_one_retry_case(["{", valid])
        self.assertEqual(len(client.models.calls), 2)
        self.assertEqual([item.max_output_tokens for item in configs], [16384])
        self.assertIs(client.models.calls[0]["config"], client.models.calls[1]["config"])
        self.assertIn("invalid_json", output)
        self.assertIn("16384", output)
        self.assertEqual(result["scene_count"], 2)

    def test_storyboard_stage_one_does_not_retry_validation_or_general_ai_errors(self):
        ids = self.write_project(2, with_vision_notes=True)
        invalid_story = json.dumps({"title": "Bad", "scenes": []})
        client = FakeClient(lambda _kwargs, _call: SimpleNamespace(text=invalid_story))
        self._write_stage_one_retry_config(16384)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            with self.assertRaises(AiError):
                run_storyboard(
                    "test-project", config_path=self.config, facts_path=self.facts, project_dir=self.project,
                    min_scenes=2, max_scenes=2, execute=True, client=client, stream=io.StringIO(),
                )
        self.assertEqual(len(client.models.calls), 1)
        self.assertFalse((self.project / "storyboard.json").exists())

        client = FakeClient(lambda _kwargs, _call: (_ for _ in ()).throw(RuntimeError("synthetic failure")))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            with self.assertRaises(AiError):
                run_storyboard(
                    "test-project", config_path=self.config, facts_path=self.facts, project_dir=self.project,
                    min_scenes=2, max_scenes=2, execute=True, client=client, stream=io.StringIO(),
                )
        self.assertEqual(len(client.models.calls), 1)
        self.assertFalse((self.project / "storyboard.json").exists())

    def test_storyboard_stage_one_two_invalid_responses_raise_without_saving(self):
        ids = self.write_project(2, with_vision_notes=True)
        self._write_stage_one_retry_config(16384)
        client = FakeClient(lambda _kwargs, call: SimpleNamespace(text="{" if call == 1 else ""))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            with self.assertRaises(AiError) as raised:
                run_storyboard(
                    "test-project", config_path=self.config, facts_path=self.facts, project_dir=self.project,
                    min_scenes=2, max_scenes=2, execute=True, client=client, stream=io.StringIO(),
                )
        self.assertIsInstance(raised.exception, AiInvalidJsonError)
        self.assertEqual(len(client.models.calls), 2)
        self.assertFalse((self.project / "storyboard.json").exists())

    def _run_step_two_responses(self, responses, *, answers=None):
        ids = self.write_project(5, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids)

        def generate(kwargs, call_number):
            if isinstance(kwargs["contents"], str):
                return SimpleNamespace(text=json.dumps(stage_one))
            response = responses[call_number - 2]
            if isinstance(response, BaseException):
                raise response
            return response

        client = FakeClient(generate)
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=2, max_scenes=3, answers=answers, execute=True, client=client, stream=output,
            )
        return result, client, output.getvalue()

    @staticmethod
    def _valid_step_two_response():
        return SimpleNamespace(text=json.dumps({"scenes": [
            {"alias": "C01", "caption": "Pierwszy kadr prowadzi do historii."},
            {"alias": "C03", "caption": "Drugi kadr dopowiada szczegół."},
        ]}))

    def _write_overlong_visual_review_inputs(self) -> Path:
        facts = self.facts.read_text(encoding="utf-8")
        facts += "F" * (VISUAL_REVIEW_FACTS_MAX_CHARS + 1 - len(facts))
        self.facts.write_text(facts, encoding="utf-8")
        answers = self.root / "answers.md"
        answers.write_text("A" * (VISUAL_REVIEW_ANSWERS_MAX_CHARS + 1), encoding="utf-8")
        return answers

    def test_visual_review_truncates_inputs_and_reports_original_lengths_and_limits(self):
        answers = self._write_overlong_visual_review_inputs()
        result, client, output = self._run_step_two_responses(
            [self._valid_step_two_response()], answers=answers,
        )
        step_two_call = next(call for call in client.models.calls if not isinstance(call["contents"], str))
        context_parts = [part.text for part in step_two_call["contents"] if isinstance(getattr(part, "text", None), str)]
        context_payload = json.loads(context_parts[0].rsplit("\n", 1)[-1])
        self.assertEqual(len(context_payload["facts_md"]), VISUAL_REVIEW_FACTS_MAX_CHARS)
        self.assertEqual(len(context_payload["answers_to_questions"]), VISUAL_REVIEW_ANSWERS_MAX_CHARS)
        diagnostics = result["visual_review"]
        self.assertTrue(diagnostics["facts_truncated"])
        self.assertTrue(diagnostics["answers_truncated"])
        self.assertIn(
            f"facts_md ma {VISUAL_REVIEW_FACTS_MAX_CHARS + 1} znaków; limit Kroku 2 wynosi {VISUAL_REVIEW_FACTS_MAX_CHARS} znaków",
            output,
        )
        self.assertIn(
            f"odpowiedzi mają {VISUAL_REVIEW_ANSWERS_MAX_CHARS + 1} znaków; limit Kroku 2 wynosi {VISUAL_REVIEW_ANSWERS_MAX_CHARS} znaków",
            output,
        )
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["visual_review"]["facts_truncated"])
        self.assertTrue(saved["visual_review"]["answers_truncated"])

    def test_visual_review_truncation_flags_and_warnings_survive_fallback(self):
        answers = self._write_overlong_visual_review_inputs()
        result, _client, output = self._run_step_two_responses([
            RuntimeError("PRIVATE-STEP-TWO-ERROR"), RuntimeError("PRIVATE-STEP-TWO-ERROR"),
        ], answers=answers)
        diagnostics = result["visual_review"]
        self.assertTrue(diagnostics["fallback"])
        self.assertTrue(diagnostics["facts_truncated"])
        self.assertTrue(diagnostics["answers_truncated"])
        self.assertEqual(diagnostics["retry_reasons"], ["unexpected_error", "unexpected_error"])
        self.assertEqual(output.count("Ostrzeżenie: facts_md"), 1)
        self.assertEqual(output.count("Ostrzeżenie: odpowiedzi"), 1)
        self.assertNotIn("PRIVATE-STEP-TWO-ERROR", output)
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertTrue(saved["visual_review"]["facts_truncated"])
        self.assertTrue(saved["visual_review"]["answers_truncated"])

    def test_visual_review_invalid_json_retries_with_same_config_and_persists_safe_code(self):
        result, client, output = self._run_step_two_responses([
            SimpleNamespace(text="{"), self._valid_step_two_response(),
        ])
        step_two_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual(len(step_two_calls), 2)
        self.assertIs(step_two_calls[0]["config"], step_two_calls[1]["config"])
        self.assertTrue(result["visual_review"]["used"])
        self.assertFalse(result["visual_review"]["fallback"])
        self.assertEqual(result["visual_review"]["retry_reasons"], ["invalid_json"])
        self.assertEqual(result["visual_review"]["retries"], 1)
        self.assertIn("invalid_json", output)

    def test_visual_review_max_tokens_retries_with_fresh_larger_config_and_retains_code(self):
        from google.genai import types
        import photo_inventory.ai.pipeline as pipeline_module

        truncated = SimpleNamespace(
            text="", candidates=[SimpleNamespace(finish_reason=types.FinishReason.MAX_TOKENS)],
        )
        response = self._valid_step_two_response()
        generated_configs = []
        original_generate_config = pipeline_module._generate_config

        def capture_config(*args, **kwargs):
            result = original_generate_config(*args, **kwargs)
            generated_configs.append(result)
            return result

        with patch("photo_inventory.ai.pipeline._generate_config", side_effect=capture_config):
            result, client, output = self._run_step_two_responses([truncated, response])

        step_two_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual([call["config"].max_output_tokens for call in step_two_calls], [8192, 24576])
        self.assertIsNot(step_two_calls[0]["config"], step_two_calls[1]["config"])
        self.assertEqual([item.max_output_tokens for item in generated_configs[-2:]], [8192, 24576])
        self.assertTrue(result["visual_review"]["used"])
        self.assertEqual(result["visual_review"]["retry_reasons"], ["max_tokens"])
        self.assertEqual(result["api_calls"], 3)
        self.assertIn("24576", output)

    def test_visual_review_max_tokens_at_ceiling_falls_back_without_retry(self):
        import photo_inventory.ai.pipeline as pipeline_module

        truncated = SimpleNamespace(
            text="", candidates=[SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS")],
        )
        with patch.object(pipeline_module, "VISUAL_REVIEW_MAX_OUTPUT_TOKENS", 32768):
            result, client, output = self._run_step_two_responses([truncated])
        step_two_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual(len(step_two_calls), 1)
        self.assertEqual(step_two_calls[0]["config"].max_output_tokens, 32768)
        self.assertEqual(result["api_calls"], 2)
        self.assertTrue(result["visual_review"]["fallback"])
        self.assertEqual(result["visual_review"]["retries"], 0)
        self.assertEqual(result["visual_review"]["retry_reasons"], ["max_tokens"])
        self.assertIn("max_tokens", output)

    def test_visual_review_does_not_retry_sdk_4xx_and_never_logs_exception_text(self):
        from google.genai import errors as genai_errors

        secret = "PRIVATE-ERROR-DETAILS"
        failure = genai_errors.ClientError(403, {"error": {"message": secret}})
        result, client, output = self._run_step_two_responses([failure])
        step_two_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual(len(step_two_calls), 1)
        self.assertTrue(result["visual_review"]["fallback"])
        self.assertEqual(result["visual_review"]["retries"], 0)
        self.assertEqual(result["visual_review"]["retry_reasons"], ["api_error_4xx"])
        self.assertIn("api_error_4xx", result["visual_review"]["fallback_reason"])
        self.assertNotIn(secret, result["visual_review"]["fallback_reason"])
        self.assertNotIn(secret, output)
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertNotIn(secret, json.dumps(saved))

    def test_visual_review_timeout_and_unexpected_errors_use_safe_fallback_codes(self):
        failures = [TimeoutError("PRIVATE-TIMEOUT-DETAILS"), RuntimeError("PRIVATE-RUNTIME-DETAILS")]
        result, client, output = self._run_step_two_responses(failures)
        step_two_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual(len(step_two_calls), 2)
        self.assertTrue(result["visual_review"]["fallback"])
        self.assertEqual(result["visual_review"]["retries"], 1)
        self.assertEqual(result["visual_review"]["retry_reasons"], ["timeout", "unexpected_error"])
        self.assertIn("unexpected_error", result["visual_review"]["fallback_reason"])
        self.assertNotIn("PRIVATE-", result["visual_review"]["fallback_reason"])
        self.assertNotIn("PRIVATE-", output)

    def test_visual_review_storyboard_validation_uses_safe_retry_reasons(self):
        import photo_inventory.ai.pipeline as pipeline_module

        original_validate = pipeline_module._validate_storyboard
        validation_calls = 0

        def reject_step_two(*args, **kwargs):
            nonlocal validation_calls
            validation_calls += 1
            if validation_calls > 1:
                raise AiError("PRIVATE-VALIDATION-DETAILS")
            return original_validate(*args, **kwargs)

        with patch("photo_inventory.ai.pipeline._validate_storyboard", side_effect=reject_step_two):
            result, client, output = self._run_step_two_responses([
                self._valid_step_two_response(), self._valid_step_two_response(),
            ])
        self.assertEqual(validation_calls, 3)
        self.assertEqual(len(client.models.calls), 3)
        self.assertTrue(result["visual_review"]["fallback"])
        self.assertEqual(
            result["visual_review"]["retry_reasons"],
            ["storyboard_validation", "storyboard_validation"],
        )
        self.assertNotIn("PRIVATE-VALIDATION-DETAILS", result["visual_review"]["fallback_reason"])
        self.assertNotIn("PRIVATE-VALIDATION-DETAILS", output)

    def test_visual_review_silent_caption_matrix_and_step_two_item_validation(self):
        specifications = [
            ("C01", "000000000001", "photo"),
            ("C02", "000000000002", "photo"),
            ("C03", "000000000003", "photo"),
            ("C04", "000000000004", "photo"),
            ("C05", "000000000005", "photo"),
            ("C06", "000000000006", "photo"),
            ("C07", "card-07", "title_card"),
            ("C08", "000000000008", "video"),
        ]
        candidates = []
        for index, (alias, photo_id, scene_type) in enumerate(specifications, start=1):
            media_type = "video" if scene_type == "video" else "photo"
            scene_photo_id = None if scene_type == "title_card" else photo_id
            candidates.append(VisualCandidate(
                alias=alias,
                photo_id=photo_id,
                media_type=media_type,
                scene={
                    "scene_order": index, "scene_type": scene_type, "photo_id": scene_photo_id,
                    "caption": f"Etap 1 {alias}", "duration_s": 4.5,
                },
                media={"photo_id": photo_id, "media_type": media_type},
                moment_id=None,
                vision_notes="",
                image_bytes=b"image" if scene_type != "video" else None,
            ))
        package = VisualReviewPackage(
            candidates=tuple(candidates),
            alias_to_photo_id={item.alias: item.photo_id for item in candidates},
            photo_id_to_alias={item.photo_id: item.alias for item in candidates},
            thumbnail_count=7,
            thumbnails_bytes=0,
            candidates_without_preview=1,
        )
        response_items = [
            {"alias": "C01", "silent": True, "caption": "Tekst do wymuszonego wyciszenia."},
            {"alias": "C02", "silent": True, "caption": " \t "},
            {"alias": "C03", "silent": False, "caption": "  Zachowaj i przytnij.  "},
            {"alias": "C04", "silent": False, "caption": " \n\t "},
            {"alias": "C05", "caption": "  Brak pola silent jest zgodny wstecznie.  "},
            {"alias": "C06", "caption": " \t "},
            {"alias": "C07", "silent": True, "caption": "  Plansza ignoruje silent.  "},
            {"alias": "C08", "silent": False, "caption": "Napisy wideo są ignorowane."},
        ]
        merged = _merge_visual_review_items(
            {"silent_aliases": ["C01", "C03", "C07", "C08", "C99"], "scenes": response_items}, package,
            [candidate.scene for candidate in candidates if candidate.scene["scene_type"] != "title_card"],
            min_items=8, max_items=8,
        )
        by_alias = {candidate.alias: scene for candidate, scene in zip(candidates, merged)}
        expected = {
            "C01": "", "C02": "", "C03": "", "C04": "",
            "C05": "Brak pola silent jest zgodny wstecznie.", "C06": "",
            "C07": "Plansza ignoruje silent.", "C08": "",
        }
        for alias, caption in expected.items():
            self.assertEqual(by_alias[alias]["caption"], caption, alias)
            self.assertNotIn("silent", by_alias[alias], alias)
        self.assertEqual(by_alias["C07"]["scene_type"], "title_card")

        unselected = _merge_visual_review_items(
            {"silent_aliases": ["C02", "unknown"], "scenes": [{"alias": "C01", "caption": "Selected photo."}]},
            package, [], min_items=1, max_items=1,
        )
        self.assertEqual(unselected[0]["caption"], "Selected photo.", "unknown and unselected silence aliases are ignored")
        uncorrected = _merge_visual_review_items(
            {"silent_aliases": ["C01", "C02", "C03"], "scenes": [
                {"alias": "C01", "caption": "Opening."},
                {"alias": "C02", "caption": "Middle."},
                {"alias": "C03", "caption": "Ending."},
            ]},
            package, [], min_items=3, max_items=3,
        )
        self.assertEqual([scene["caption"] for scene in uncorrected], ["", "", ""],
                         "Python applies silence but does not repair opening, ending, or consecutive-photo choices")

        with self.assertRaisesRegex(AiError, "silent.*wartość logiczną"):
            _merge_visual_review_items(
                {"scenes": [{"alias": "C01", "caption": "tekst", "silent": 1}]},
                package, [], min_items=1, max_items=1,
            )
        with self.assertRaisesRegex(AiError, "opcjonalne silent"):
            _merge_visual_review_items(
                {"scenes": [{"alias": "C01", "caption": "tekst", "unknown": True}]},
                package, [], min_items=1, max_items=1,
            )

    def test_visual_review_prompt_keeps_jpeg_and_no_preview_sources_separate(self):
        image_candidate = VisualCandidate(
            alias="C01", photo_id="000000000001", media_type="photo",
            scene={"scene_order": 1, "scene_type": "photo", "photo_id": "000000000001",
                   "caption": "PRIVATE_STEP_ONE_WORKING_CAPTION"},
            media={"photo_id": "000000000001", "media_type": "photo"},
            moment_id=None, vision_notes="PRIVATE_JPEG_VISION_NOTES", image_bytes=b"jpeg-bytes",
        )
        no_preview_candidate = VisualCandidate(
            alias="C02", photo_id="000000000002", media_type="photo",
            scene={"scene_order": 2, "scene_type": "photo", "photo_id": "000000000002",
                   "caption": "PRIVATE_SECOND_STEP_ONE_CAPTION"},
            media={"photo_id": "000000000002", "media_type": "photo"},
            moment_id=None, vision_notes="SHORT_NO_PREVIEW_NOTE_ONLY", image_bytes=None,
        )
        muted_video_candidate = VisualCandidate(
            alias="C03", photo_id="000000000003", media_type="video",
            scene={"scene_order": 3, "scene_type": "video", "photo_id": "000000000003",
                   "caption": "", "video_audio": "muted"},
            media={"photo_id": "000000000003", "media_type": "video"},
            moment_id=None, vision_notes="PRIVATE_VIDEO_VISION_NOTE", image_bytes=b"video-frame-jpeg",
        )
        package = VisualReviewPackage(
            candidates=(image_candidate, no_preview_candidate, muted_video_candidate),
            alias_to_photo_id={item.alias: item.photo_id for item in (image_candidate, no_preview_candidate, muted_video_candidate)},
            photo_id_to_alias={item.photo_id: item.alias for item in (image_candidate, no_preview_candidate, muted_video_candidate)},
            thumbnail_count=2, thumbnails_bytes=len(image_candidate.image_bytes) + len(muted_video_candidate.image_bytes),
            candidates_without_preview=1,
        )
        facts_text = "F" * (VISUAL_REVIEW_FACTS_MAX_CHARS + 1)
        answers_text = "A" * (VISUAL_REVIEW_ANSWERS_MAX_CHARS + 1)
        parts = _storyboard_visual_review_contents(
            package, facts=FilmFacts(facts_text, frozenset(), None, None),
            topic="podróż", tone="rzeczowy", concept=None,
            stage_one={"title": "Wyjazd", "scenes": [
                image_candidate.scene, no_preview_candidate.scene, muted_video_candidate.scene,
            ]},
            answers=answers_text, ordering_mode="auto", focus_person=None, narrator_mode="auto",
            narrator_voice="we", participants=None, pace="standard", narration_mode="voiceover",
            min_scenes=1, max_scenes=2, style_examples=[],
        )
        text_parts = [part.text for part in parts if isinstance(getattr(part, "text", None), str)]
        full_text = "\n".join(text_parts)
        context_payload = json.loads(text_parts[0].rsplit("\n", 1)[-1])
        self.assertEqual(len(context_payload["facts_md"]), VISUAL_REVIEW_FACTS_MAX_CHARS)
        self.assertEqual(len(context_payload["answers_to_questions"]), VISUAL_REVIEW_ANSWERS_MAX_CHARS)
        self.assertNotIn("PRIVATE_STEP_ONE_WORKING_CAPTION", full_text)
        self.assertNotIn("PRIVATE_SECOND_STEP_ONE_CAPTION", full_text)
        self.assertNotIn("PRIVATE_JPEG_VISION_NOTES", full_text)
        self.assertNotIn("PRIVATE_VIDEO_VISION_NOTE", full_text)
        self.assertIn("SHORT_NO_PREVIEW_NOTE_ONLY", full_text)
        self.assertIn("[C03]", full_text)
        self.assertIn("medium=video audio=muted", full_text)
        self.assertIn(
            "Jeśli video jest oznaczone jako ciche/wyciszone (audio=muted), a facts_md wprost podaje fakt "
            "dotyczący zdarzenia w klipie, przenieś wyłącznie ten jawny fakt jako pełne, domknięte zdanie "
            "do jednego bezpośrednio sąsiadującego wybranego photo.",
            full_text,
        )
        self.assertIn("nie używaj vision_notes jako źródła tego faktu", full_text)
        for marker in (
            "twierdzeń wizualnych rozstrzyga miniatura", "obiektu, pogody ani czynności",
            "źródło wiąże go z tym momentem i obraz mu nie przeczy",
            "etykieta kandydata (data, moment, beat, miejsce)", "sam brak sprzeczności nie wystarcza",
            "nie przedstawiaj kontekstu jako odczytu pikseli",
            "pierwszeństwo przed regułami przenoszenia faktu i ciszy",
            "także dla video z audio=muted", "miniatura go wspiera, w przeciwnym razie pomiń",
            "zakaz wyciszenia kadrów z kluczowym faktem dotyczy tylko",
            "faktu widocznego na miniaturze albo kontekstowego przypisanego temu momentowi",
            "żadne wybrane ujęcie wyraźnie nie pokazuje faktu wizualnego z notatek",
            "decyzję o ciszy pozostaw wyłącznie silent_aliases",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, full_text)
        image_parts = [part for part in parts if getattr(part, "inline_data", None) is not None]
        self.assertEqual(len(image_parts), 2)
        self.assertTrue(all(part.inline_data.mime_type == "image/jpeg" for part in image_parts))
        self.assertEqual([part.inline_data.data for part in image_parts], [b"jpeg-bytes", b"video-frame-jpeg"])

    def test_visual_review_prompt_uses_concept_beats_and_narrator_only_as_narrative_context(self):
        photo_id = "000000000021"
        candidate = VisualCandidate(
            alias="C01", photo_id=photo_id, media_type="photo",
            scene={"scene_order": 1, "scene_type": "photo", "photo_id": photo_id, "beat_index": 1},
            media={"photo_id": photo_id, "media_type": "photo", "place_label": "Muttrah"},
            moment_id="moment-001", vision_notes="", image_bytes=b"jpeg-bytes",
        )
        package = VisualReviewPackage(
            candidates=(candidate,),
            alias_to_photo_id={"C01": photo_id},
            photo_id_to_alias={photo_id: "C01"},
            thumbnail_count=1, thumbnails_bytes=len(candidate.image_bytes), candidates_without_preview=0,
        )
        narrative_approach = "Małe ślady prowadzą nas przez spokojne miasto."
        concept = {
            "id": 2,
            "working_title": "Między ulicami",
            "narrative_approach": narrative_approach,
            "beats": [{
                "beat_index": 1, "title": "Pierwszy krok", "summary": "Początek miejskiego spaceru.",
                "moment_ids": ["moment-001"], "anchor_photo_ids": [photo_id],
            }],
        }
        parts = _storyboard_visual_review_contents(
            package,
            facts=FilmFacts("[F1] Spacer rozpoczął się w Muttrah.", frozenset({"F1"}), None, None),
            topic="spacer po mieście", tone="lekki i uważny", concept=concept,
            stage_one={"title": "Między ulicami", "story_plan": [{
                "beat_index": 1, "title": "Pierwsze ulice", "moment_ids": ["moment-001"],
                "note": "Wprowadzamy wspólny spacer.",
            }], "scenes": [candidate.scene]},
            answers="Gdzie byliśmy?: W Muttrah.", ordering_mode="auto", focus_person="Ania",
            narrator_mode="we", narrator_voice="we", participants="Ania i Bartek", pace="naturalne",
            narration_mode="voiceover", min_scenes=1, max_scenes=1, style_examples=[],
        )
        prompt_text = next(part.text for part in parts if isinstance(getattr(part, "text", None), str))
        context_payload = json.loads(prompt_text.rsplit("\n", 1)[-1])
        self.assertEqual(context_payload["tone"], "lekki i uważny")
        self.assertEqual(context_payload["selected_concept"]["narrative_approach"], narrative_approach)
        self.assertEqual(context_payload["selected_concept"]["beats"][0]["anchor_aliases"], ["C01"])
        self.assertEqual(context_payload["story_plan"][0]["title"], "Pierwsze ulice")
        self.assertEqual(context_payload["focus_person"], "Ania")
        self.assertIn("pierwszej osobie liczby mnogiej", context_payload["narrator_guidance"])
        for marker in (
            "selected_concept.narrative_approach", "tone", "selected_concept.beats", "story_plan",
            "narrator_guidance", "focus_person", "anchor_aliases", "facts_md", "answers_to_questions",
            "bezpiecznego place_label", "czytelnego napisu na miniaturze", "nigdy z krajobrazu",
            "nie są źródłem faktów/nazw", "ani dowodem motywu w kadrze",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, prompt_text)
        self.assertIn("Nie identyfikuj ludzi po wyglądzie.", prompt_text)

    def test_no_visual_review_cli_flag_keeps_storyboard_text_only_and_explains_dry_run(self):
        self.write_project(2, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        output = io.StringIO()
        with redirect_stdout(output):
            exit_code = main([
                "ai", "storyboard", "--project-id", "test-project",
                "--project-dir", str(self.project), "--config", str(config),
                "--min-scenes", "1", "--max-scenes", "2", "--no-visual-review",
            ])
        self.assertEqual(exit_code, 0)
        self.assertIn("wyłączono flagą --no-visual-review", output.getvalue())
        self.assertIn("Miniatury nie zostaną wysłane do API.", output.getvalue())
        self.assertIn("TRYB DRY-RUN", output.getvalue())
        self.assertNotIn("Krok 2 (Vision): włączony", output.getvalue())

    def test_story_style_directive_reaches_stage_one_system_instruction(self):
        ids = self.write_project(3, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids)
        seen_instructions = []

        def generate(kwargs, _call):
            seen_instructions.append(kwargs["config"].system_instruction)
            return SimpleNamespace(text=json.dumps(stage_one))

        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=2, max_scenes=3, execute=True, client=FakeClient(generate),
                stream=io.StringIO(), no_visual_review=True, story_style="humorous", force=True,
            )
        self.assertEqual(len(seen_instructions), 1)
        self.assertIn(STORY_STYLE_DIRECTIVES["humorous"], seen_instructions[0])
        self.assertNotIn(STORY_STYLE_DIRECTIVES["warm"], seen_instructions[0])

    def test_storyboard_visual_review_oversamples_uses_alias_schema_and_saves_diagnostics(self):
        ids = self.write_project(5, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids)
        calls = []

        def generate(kwargs, _call):
            contents = kwargs["contents"]
            calls.append("step-one" if isinstance(contents, str) else "step-two")
            self.assertEqual(kwargs["model"], "main-flash", "both storyboard steps use the configured main model")
            if isinstance(contents, str):
                self.assertIn("jawnie ustawiony zakres 4–5 scen", contents)
                self.assertNotIn("Przesiadka przed promem", contents, "packaged style examples are injected only in Step 2")
                return SimpleNamespace(text=json.dumps(stage_one))
            self.assertIsInstance(contents, list)
            part_text = [
                part.text for part in contents if isinstance(getattr(part, "text", None), str)
            ]
            review_text = "\n".join(part_text)
            self.assertIn("[C01]", review_text)
            self.assertIn("[C05]", review_text)
            self.assertIn("Przesiadka przed promem", review_text)
            self.assertIn("visual_context", review_text)
            self.assertIn("4–8 słów", review_text)
            self.assertIn("Nie układaj nazw w spis", review_text)
            self.assertIn("Zmieniaj początki i składnię sąsiednich podpisów", review_text)
            self.assertIn("nie przypisuj fotografującemu ani osobie", review_text)
            self.assertIn("Zakończ caption konkretnym, potwierdzonym obiektem", review_text)
            self.assertIn("Theme ma nazywać wspólny, widoczny detal", review_text)
            self.assertIn("około 10–15%", review_text)
            self.assertIn("10–15% zachowanych zdjęć", review_text)
            self.assertIn("niezależnie od liczby scen video", review_text)
            self.assertIn("silent_aliases jest jedyną podstawową decyzją", review_text)
            self.assertIn("z silent_aliases zwróć w scenes pusty caption", review_text)
            self.assertIn("Nie wyciszaj photo niosącego kluczowy fakt", review_text)
            self.assertIn("jednego bezpośrednio sąsiadującego wybranego photo", review_text)
            self.assertIn("nie może znaleźć się w silent_aliases", review_text)
            self.assertIn("Pole silent we frames przykładów", review_text)
            self.assertIn("visual_context w przykładach to wewnętrzny opis obrazu niewidoczny dla widza", review_text)
            self.assertIn("Nie otwieraj kolejnych podpisów powtarzalnym znacznikiem pory dnia ani dnia tygodnia", review_text)
            self.assertIn("Ostatnią scenę zdjęciową zakończ konkretnym obrazem, detalem lub faktem z notatek", review_text)
            self.assertIn("Przesiadka o piątej rano; na pierwszy prom czekaliśmy prawie godzinę w mżawce.", review_text)
            self.assertIn("Po krótkiej ulewie sprzedawcy wrócili w pięć minut", review_text)
            self.assertNotIn("EKSPERYMENT", review_text)
            self.assertNotIn("ROBOCZY PODPIS", review_text)
            self.assertNotIn("Widać zabudowę miejską", review_text, "JPEG candidates do not receive vision_notes")
            self.assertNotIn("C:/private/photos", review_text)
            self.assertNotIn("latitude_decimal_degrees", review_text)
            config_object = kwargs["config"]
            self.assertTrue(config_object.system_instruction.startswith(VISUAL_REVIEW_SYSTEM_INSTRUCTION))
            self.assertIn(STORY_STYLE_DIRECTIVES["warm"], config_object.system_instruction)
            complete_payload = "\n".join([config_object.system_instruction, *part_text])
            for internal_trace in ("Commit", "PR #", "EKSPERYMENT"):
                self.assertNotIn(internal_trace.casefold(), complete_payload.casefold())
            for phrase in CATALOG_PHRASES:
                self.assertNotIn(phrase.casefold(), complete_payload.casefold())
            for inherited_rules in (
                NARRATION_STYLE_RULES, STORYBOARD_SYSTEM_INSTRUCTION,
                CONCEPTS_SYSTEM_INSTRUCTION, EDIT_STYLE_OVERRIDE_RULE,
                "--no-visual-review", "fallback",
            ):
                self.assertNotIn(inherited_rules, complete_payload)
            for contradictory_rule in (
                "5–12 słowach", "dłuższych niż 14 słów",
                "Poranek w Omanie, jeszcze w miękkim świetle",
                "przy maksymalnie 12 zdjęciach dopuść 0–1",
                "najlepiej nie wyciszaj zdjęć",
            ):
                self.assertNotIn(contradictory_rule.casefold(), complete_payload.casefold())
            self.assertIn("10–15%", complete_payload)
            self.assertNotIn("25–35%", complete_payload)
            image_parts = [part for part in contents if getattr(part, "inline_data", None) is not None]
            self.assertEqual(len(image_parts), 5)
            self.assertTrue(all(part.inline_data.mime_type == "image/jpeg" for part in image_parts))
            schema = config_object.response_json_schema
            self.assertEqual(list(schema["properties"]), ["dropped_aliases", "story_threads", "silent_aliases", "scenes"])
            self.assertEqual(schema["propertyOrdering"], ["dropped_aliases", "story_threads", "silent_aliases", "scenes"])
            self.assertEqual(schema["required"], ["dropped_aliases", "story_threads", "silent_aliases", "scenes"])
            self.assertFalse(schema["additionalProperties"])
            thread_schema = schema["properties"]["story_threads"]
            thread_item_schema = thread_schema["items"]
            self.assertEqual(thread_item_schema["propertyOrdering"], ["theme", "aliases"])
            self.assertEqual(thread_item_schema["required"], ["theme", "aliases"])
            self.assertFalse(thread_item_schema["additionalProperties"])
            scenes_schema = schema["properties"]["scenes"]
            item_schema = scenes_schema["items"]
            self.assertEqual(list(item_schema["properties"]), ["alias", "caption"])
            self.assertEqual(item_schema["propertyOrdering"], ["alias", "caption"])
            self.assertFalse(item_schema["additionalProperties"])
            self.assertEqual(item_schema["properties"]["alias"]["enum"], [f"C{i:02d}" for i in range(1, 6)])
            self.assertEqual(item_schema["required"], ["alias", "caption"])
            self.assertEqual(item_schema["properties"]["caption"]["minLength"], 0)
            self.assertEqual(schema["properties"]["silent_aliases"]["items"]["enum"], [f"C{i:02d}" for i in range(1, 6)])
            self.assertEqual(scenes_schema["minItems"], 2)
            self.assertEqual(scenes_schema["maxItems"], 3)
            self.assertNotIn("minItems", thread_schema)
            self.assertNotIn("minItems", thread_item_schema["properties"]["aliases"])
            self.assertNotIn("minItems", schema["properties"]["silent_aliases"])
            self.assertEqual(schema["properties"]["silent_aliases"]["maxItems"], 1)  # 5 photos, scenes cap 3 -> upper 3
            self.assertEqual(kwargs["config"].temperature, 0.2)
            self.assertEqual(kwargs["config"].max_output_tokens, 8192)
            self.assertEqual(kwargs["config"].http_options.timeout, 120_000)
            return SimpleNamespace(text=json.dumps({
                "story_threads": [
                    {"theme": "cień i światło", "aliases": ["C01", "C04"]},
                    {"theme": "niezaufany alias", "aliases": ["C01", "C99"]},
                    {"theme": "niezaznaczony kadr", "aliases": ["C01", "C02"]},
                ],
                "scenes": [
                    {"alias": "C01", "caption": "Kamienne uliczki budzą się do życia."},
                    {"alias": "C04", "caption": " \t "},
                ],
            }))

        fake = FakeClient(generate)
        progress = []
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=2, max_scenes=3, execute=True, client=fake,
                stream=output, progress_callback=lambda *args: progress.append(args),
            )

        self.assertEqual(calls, ["step-one", "step-two"])
        self.assertEqual(result["api_calls"], 2)
        diagnostics = result["visual_review"]
        self.assertTrue(diagnostics["used"])
        self.assertFalse(diagnostics["fallback"])
        self.assertEqual(diagnostics["retries"], 0, "missing silent is a valid tolerant Step 2 response")
        self.assertFalse(diagnostics["facts_truncated"])
        self.assertFalse(diagnostics["answers_truncated"])
        self.assertNotIn("Ostrzeżenie: facts_md", output.getvalue())
        self.assertNotIn("Ostrzeżenie: odpowiedzi", output.getvalue())
        self.assertEqual(diagnostics["story_threads"], [{"theme": "cień i światło", "aliases": ["C01", "C04"]}])
        self.assertEqual(diagnostics["candidates_count"], 5)
        self.assertEqual(diagnostics["thumbnail_count"], 5)
        self.assertEqual(diagnostics["kept_count"], 2)
        self.assertEqual(diagnostics["dropped_photo_ids"], [ids[1], ids[2], ids[4]])
        self.assertEqual(len(progress), 4)
        self.assertIn("Etap 1/2", progress[0][2])
        self.assertIn("Etap 2/2", progress[2][2])
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["visual_review"], diagnostics)
        self.assertEqual(saved["style_metrics"], diagnostics["style_metrics"])
        self.assertEqual(result["style_metrics"], diagnostics["style_metrics"])
        self.assertEqual(diagnostics["style_metrics"]["media_scene_count"], 2)
        self.assertEqual(diagnostics["style_metrics"]["empty_caption_count"], 1)
        self.assertEqual(diagnostics["style_metrics"]["empty_caption_ratio"], 0.5)
        self.assertEqual(output.getvalue().count("Metryki stylu:"), 1)
        self.assertEqual([scene["photo_id"] for scene in saved["scenes"]], [ids[0], ids[3]])
        self.assertEqual(saved["scenes"][0]["caption"], "Kamienne uliczki budzą się do życia.")
        self.assertEqual(saved["scenes"][0]["duration_s"], 4.5)
        self.assertEqual(saved["scenes"][1]["caption"], "", "whitespace-only Step 2 captions normalize to a visual breath")
        self.assertEqual(saved["scenes"][1]["duration_s"], 4.5, "blank captions do not shorten scenes")
        self.assertTrue(saved["scenes"][1]["uncertain"], "Step 2 must not erase Stage 1 uncertainty metadata")
        self.assertEqual(saved["scenes"][0]["beat_index"], 1)
        self.assertEqual(saved["story_plan"][0]["title"], "Wyruszamy")

    def test_visual_review_schema_minimum_is_clamped_to_a_small_candidate_pool(self):
        ids = self.write_project(4, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids[:3], title_card=True)
        calls = []

        def generate(kwargs, _call):
            contents = kwargs["contents"]
            if isinstance(contents, str):
                calls.append("step-one")
                return SimpleNamespace(text=json.dumps(stage_one))
            calls.append("step-two")
            schema = kwargs["config"].response_json_schema
            self.assertEqual(len(schema["properties"]["scenes"]["items"]["properties"]["alias"]["enum"]), 3)
            self.assertEqual(schema["properties"]["scenes"]["minItems"], 3)
            self.assertEqual(schema["properties"]["scenes"]["maxItems"], 3)
            return SimpleNamespace(text=json.dumps({
                "story_threads": [],
                "silent_aliases": [],
                "scenes": [
                    {"alias": "C01", "caption": "Jasny mur zamyka wąski kadr."},
                    {"alias": "C02", "caption": "Krótki łuk prowadzi w głąb ulicy."},
                    {"alias": "C03", "caption": "Zielone liście odcinają się od ściany."},
                ],
            }))

        fake = FakeClient(generate)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=4, max_scenes=4, execute=True, client=fake, stream=io.StringIO(),
            )
        self.assertEqual(calls, ["step-one", "step-two"])
        self.assertEqual(result["api_calls"], 2)
        self.assertTrue(result["visual_review"]["used"])
        self.assertEqual(result["visual_review"]["candidates_count"], 3)
        self.assertEqual(result["visual_review"]["kept_count"], 3)
        self.assertEqual(result["scene_count"], 4, "the retained title card is restored around three photos")

    def test_no_visual_review_cli_execute_uses_exactly_one_text_call_and_saves_metrics(self):
        ids = self.write_project(2, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids)

        def text_only_response(kwargs, _call):
            self.assertIsInstance(kwargs["contents"], str, "no-visual-review may only send Stage 1 text")
            return SimpleNamespace(text=json.dumps(stage_one))

        fake = FakeClient(text_only_response)
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.ai.pipeline.create_client", return_value=fake,
        ), redirect_stdout(output):
            exit_code = main([
                "ai", "storyboard", "--project-id", "test-project",
                "--project-dir", str(self.project), "--config", str(config),
                "--min-scenes", "1", "--max-scenes", "2", "--no-visual-review", "--execute",
            ])

        self.assertEqual(exit_code, 0)
        self.assertEqual(len(fake.models.calls), 1)
        self.assertIsInstance(fake.models.calls[0]["contents"], str)
        self.assertIn("wyłączono flagą --no-visual-review", output.getvalue())
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["style_metrics"]["media_scene_count"], 2)
        self.assertNotIn("story_threads", saved)
        self.assertFalse(saved["visual_review"]["enabled"])
        self.assertFalse(saved["visual_review"]["used"])
        self.assertIn("Metryki stylu:", output.getvalue())

    def test_storyboard_visual_review_retries_once_then_trims_fallback_endpoints(self):
        ids = self.write_project(5, with_vision_notes=True)
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids)

        def fail_review(kwargs, call_number):
            if isinstance(kwargs["contents"], str):
                return SimpleNamespace(text=json.dumps(stage_one))
            return SimpleNamespace(text=json.dumps({"scenes": []}))

        fake = FakeClient(fail_review)
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=2, max_scenes=3, execute=True, client=fake, stream=output,
            )

        self.assertEqual(len(fake.models.calls), 3, "one Stage 1 call plus exactly two Step 2 attempts")
        self.assertEqual(result["api_calls"], 3)
        self.assertTrue(result["visual_review"]["fallback"])
        self.assertEqual(result["visual_review"]["retries"], 1)
        self.assertEqual(result["visual_review"]["retry_reasons"], ["merge_validation", "merge_validation"])
        self.assertFalse(result["visual_review"]["facts_truncated"])
        self.assertFalse(result["visual_review"]["answers_truncated"])
        self.assertEqual(result["scene_count"], 3)
        self.assertEqual(result["visual_review"]["style_metrics"], result["style_metrics"])
        self.assertEqual(result["style_metrics"]["media_scene_count"], 3)
        self.assertNotIn("story_threads", result["visual_review"])
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["style_metrics"], result["style_metrics"])
        self.assertNotIn("story_threads", saved)
        self.assertEqual(
            [scene["photo_id"] for scene in saved["scenes"]],
            [ids[0], ids[2], ids[4]],
            "deterministic fallback keeps the text draft's opening and finale",
        )
        self.assertIn("zapisuję bezpiecznie przycięty storyboard z Kroku 1", output.getvalue())

    def test_storyboard_visual_review_without_any_safe_preview_uses_text_only_fallback(self):
        ids = self.write_project(5, with_vision_notes=True)
        for photo_id in ids:
            (self.project / "previews" / f"{photo_id}.jpg").unlink()
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(ids)
        fake = FakeClient(lambda _kwargs, _call: SimpleNamespace(text=json.dumps(stage_one)))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=2, max_scenes=3, execute=True, client=fake, stream=io.StringIO(),
            )
        self.assertEqual(len(fake.models.calls), 1, "text-only candidates must not trigger an image API call")
        diagnostics = result["visual_review"]
        self.assertFalse(diagnostics["used"])
        self.assertTrue(diagnostics["fallback"])
        self.assertEqual(diagnostics["thumbnail_count"], 0)
        self.assertEqual(diagnostics["candidates_without_preview"], 5)
        self.assertIn("brak dostępnych miniatur", diagnostics["fallback_reason"])
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual([scene["photo_id"] for scene in saved["scenes"]], [ids[0], ids[2], ids[4]])

    def test_visual_review_skips_repeated_video_cuts_to_preserve_stage_one_scenes(self):
        photo_ids = self.write_project(2, with_vision_notes=True)
        video_id = "abcdef123456"
        _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["photos"].append({
            **_photo(video_id, index=3), "relative_path": "clip.mp4", "media_type": "video",
            "duration_s": 12.0, "has_audio": True,
        })
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        notes_path = self.project / "vision_notes.json"
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        notes["photos"].append({
            "photo_id": video_id, "media_type": "video", "duration_s": 12.0,
            "has_audio": True, "taken_at": None, "folder_tags": [], "place_label": None,
            "vision_notes": "Ruch uliczny w krótkim klipie.",
        })
        notes_path.write_text(json.dumps(notes), encoding="utf-8")
        config = self._write_visual_review_config(extra=2)
        stage_one = {"title": "Miasto", "scenes": [
            {"scene_order": 1, "photo_id": photo_ids[0], "caption": "Początek.", "duration_s": 4.5, "facts_used": []},
            {"scene_order": 2, "scene_type": "video", "photo_id": video_id, "duration_s": 5, "caption": "", "facts_used": []},
            {"scene_order": 3, "scene_type": "video", "photo_id": video_id, "duration_s": 5, "caption": "", "facts_used": []},
        ]}
        fake = FakeClient(lambda _kwargs, _call: SimpleNamespace(text=json.dumps(stage_one)))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                include_videos=True, min_scenes=3, max_scenes=3,
                execute=True, client=fake, stream=io.StringIO(),
            )
        self.assertEqual(len(fake.models.calls), 1)
        self.assertTrue(result["visual_review"]["fallback"])
        self.assertIn("wielokrotne cięcia tego samego klipu", result["visual_review"]["fallback_reason"])
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual([scene["scene_type"] for scene in saved["scenes"]], ["photo", "video", "video"])
        self.assertEqual([scene["photo_id"] for scene in saved["scenes"][1:]], [video_id, video_id])

    def test_storyboard_visual_review_restores_chronology_and_keeps_title_cards(self):
        ids = self.write_project(3, with_vision_notes=True)
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for index, photo in enumerate(manifest["photos"], start=1):
            photo["taken_at"] = f"2026-04-0{index}T12:00:00+00:00"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        config = self._write_visual_review_config(extra=2)
        stage_one = self._stage_one_visual_story(
            ids, scene_order_ids=[ids[2], ids[1]], title_card=True,
        )
        # The two image candidates arrive in reverse chronology and Stage 2
        # repeats that order; the chronological mode must still be authoritative.
        stage_one["scenes"] = [
            {"scene_order": 1, "photo_id": ids[2], "caption": "Szkic.", "duration_s": 4.5, "uncertain": False, "facts_used": []},
            {"scene_order": 2, "scene_type": "title_card", "photo_id": None, "caption": "Przejście do miasta", "duration_s": 2.5},
            {"scene_order": 3, "photo_id": ids[1], "caption": "Szkic.", "duration_s": 4.5, "uncertain": False, "facts_used": []},
        ]

        def choose_reverse_aliases(kwargs, _call):
            if isinstance(kwargs["contents"], str):
                return SimpleNamespace(text=json.dumps(stage_one))
            return SimpleNamespace(text=json.dumps({"scenes": [
                {"alias": "C01", "caption": "Późniejszy kadr."},
                {"alias": "C02", "caption": "Wcześniejszy kadr."},
            ]}))

        fake = FakeClient(choose_reverse_aliases)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=config, facts_path=self.facts, project_dir=self.project,
                min_scenes=3, max_scenes=3, ordering_mode="chronological",
                execute=True, client=fake, stream=io.StringIO(),
            )
        self.assertEqual(result["scene_count"], 3)
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        scenes = saved["scenes"]
        self.assertEqual([scene.get("scene_type", "photo") for scene in scenes], ["title_card", "photo", "photo"])
        self.assertEqual([scene["photo_id"] for scene in scenes[1:]], [ids[1], ids[2]])
        self.assertEqual(scenes[0]["caption"], "Przejście do miasta")
        self.assertEqual(saved["plan_checks"]["stats"]["scene_count"], 3)

    def test_storyboard_sends_text_only_allowlisted_metadata_and_validates_fact_ids(self):
        ids = self.write_project(1, with_vision_notes=True)
        (self.project / "moments.json").write_text(json.dumps({
            "schema_version": MOMENTS_SCHEMA,
            "episodes": [{
                "moment_id": "moment-001", "kind": "dated", "photo_ids": ids,
                "bursts": [{"burst_id": "burst-special", "photo_ids": ids}],
            }],
        }), encoding="utf-8")

        def make_storyboard(kwargs, _call):
            prompt = kwargs["contents"]
            self.assertIsInstance(prompt, str)
            self.assertIn("rodzinna podróż", prompt)
            self.assertIn("Podróż rozpoczęła się w kwietniu 2026 roku.", prompt)
            self.assertIn("jawnie ustawiony zakres 1–1 scen", prompt)
            self.assertIn("Ton naturalny: ciekawostka na luzie", prompt)
            self.assertIn("Twarde fakty i nazwy miejsc czerp wyłącznie z facts_md", prompt)
            self.assertIn("Nie przenoś detali między zdjęciami", prompt)
            self.assertIn("Nie układaj obok siebie dwóch zdjęć z tym samym burst_id", prompt)
            self.assertIn("prawie identyczne duble z tej samej chwili są zabronione", prompt)
            self.assertNotIn("25–35%", prompt)
            self.assertIn("Nigdy dwa puste zdjęcia pod rząd", prompt)
            self.assertIn("ani puste pierwsze/ostatnie zdjęcie", prompt)
            self.assertIn("one są naturalnym oddechem", prompt)
            self.assertIn("Każde zdjęcie domyślnie ma krótki, konkretny caption", prompt)
            self.assertNotIn("latitude_decimal_degrees", prompt)
            self.assertNotIn("longitude_decimal_degrees", prompt)
            self.assertNotIn("relative_path", prompt)
            self.assertNotIn("source_root", prompt)
            payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
            self.assertEqual(set(payload), {
                "topic", "tone", "facts_md", "vision_notes", "moments", "selected_concept",
                "selected_concept_beats", "answers_to_questions", "user_feedback", "existing_storyboard_to_revise", "pace",
                "ordering_mode", "focus_person", "narrator_mode", "narrator_voice", "people_present", "ai_include_videos", "video_default_clip_s",
            })
            self.assertEqual(payload["selected_concept_beats"], [])
            self.assertEqual(set(payload["vision_notes"][0]), {
                "photo_id", "taken_at", "folder_tags", "place_label", "vision_notes", "burst_id"
            })
            self.assertEqual(payload["vision_notes"][0]["burst_id"], "burst-special")
            self.assertEqual(kwargs["config"].response_mime_type, "application/json")
            return SimpleNamespace(text=json.dumps({
                "title": "Spacer przez miasto",
                "scenes": [{
                    "scene_order": 1,
                    "photo_id": ids[0],
                    "caption": "Wędrujemy ulicą pełną światła i ruchu.",
                    "duration_s": 5,
                    "uncertain": False,
                    "facts_used": ["F1"],
                }],
            }))

        fake = FakeClient(make_storyboard)
        execute_output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project",
                config_path=self.config,
                facts_path=self.facts,
                project_dir=self.project,
                execute=True,
                client=fake,
                stream=execute_output,
            )
        self.assertIn("TRYB EXECUTE", execute_output.getvalue())
        self.assertNotIn("TRYB DRY-RUN", execute_output.getvalue())
        self.assertEqual(result["scene_count"], 1)
        self.assertEqual(len(fake.models.calls), 1)
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["schema_version"], STORYBOARD_SCHEMA)
        self.assertEqual(saved["scenes"][0]["facts_used"], ["F1"])
        preview_path = self.project / "storyboard_preview.html"
        self.assertTrue(preview_path.is_file())
        self.assertEqual(Path(result["storyboard_preview"]).resolve(), preview_path.resolve())
        preview = preview_path.read_text(encoding="utf-8")
        for column in ("scene_order", "relative_path", "photo_id", "duration_s", "facts_used", "uncertain", "caption"):
            self.assertIn(f"<th>{column}</th>", preview)
        self.assertIn(f'src="previews/{ids[0]}.jpg"', preview)
        self.assertIn("Dzień 1/wycieczka_1.jpg", preview)
        self.assertIn("Wędrujemy ulicą pełną światła i ruchu.", preview)
        self.assertNotIn("http://", preview)
        self.assertNotIn("https://", preview)
        self.assertNotIn("<script", preview.lower())

    def test_feedback_keeps_existing_storyboard_above_previous_preset(self):
        self.write_project(1, with_vision_notes=True)
        previous = {"schema_version": STORYBOARD_SCHEMA, "title": "Długi film", "scenes": [
            {"scene_order": i, "scene_type": "title_card", "photo_id": None, "caption": f"Rozdział {i}", "duration_s": 2.5}
            for i in range(1, 106)
        ]}
        (self.project / "storyboard.json").write_text(json.dumps(previous), encoding="utf-8")
        response = {"title": "Długi film poprawiony", "scenes": previous["scenes"]}
        fake = FakeClient(lambda _kwargs, _call: SimpleNamespace(text=json.dumps(response)))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", config_path=self.config, facts_path=self.facts,
                project_dir=self.project, feedback="Zachowaj wszystkie sceny i popraw podpisy.",
                min_scenes=25, max_scenes=35, force=True, execute=True,
                client=fake, stream=io.StringIO(),
            )
        self.assertEqual(result["scene_count"], 105)
        self.assertEqual(len(fake.models.calls), 1)
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(len(saved["scenes"]), 105)

    def test_concepts_storyboard_answers_feedback_and_visual_breath_round_trip(self):
        ids = self.write_project(1, with_vision_notes=True)
        caption_schema = STORYBOARD_RESPONSE_SCHEMA["properties"]["scenes"]["items"]["properties"]["caption"]
        self.assertEqual(caption_schema["minLength"], 0)
        concepts_response = {
            "questions": ["Jak nazywał się widoczny targ?"],
            "concepts": [
                {"id": index, "working_title": f"Koncepcja {index}", "narrative_approach": "Chronologiczny spacer. Zaczynamy szeroko. Potem zaglądamy w detale."}
                for index in (1, 2, 3)
            ],
        }
        observed_moment_ids = []
        def concepts_response_for_project(kwargs, _call):
            concept_instruction = kwargs["config"].system_instruction
            self.assertIn(NARRATION_STYLE_RULES, concept_instruction)
            self.assertIn("nie mogą zawierać meta-odniesień do zasad tworzenia", concept_instruction.lower())
            self.assertIn("niezmyślaniu historii", concept_instruction)
            self.assertNotIn(EDIT_STYLE_OVERRIDE_RULE, concept_instruction)
            self.assertNotIn(EDIT_STYLE_OVERRIDE_RULE, kwargs["contents"])
            payload = json.loads(kwargs["contents"].split("danych JSON:\n", 1)[1])
            self.assertTrue(payload["vision_notes"][0].get("burst_id"))
            self.assertIn("co najmniej jeden ich moment_id", payload["beat_guidance"])
            self.assertIn("anchor_photo_ids", payload["beat_guidance"])
            real_moment_id = payload["moments"]["episodes"][0]["moment_id"]
            observed_moment_ids.append(real_moment_id)
            for concept_item in concepts_response["concepts"]:
                concept_item["beats"] = [
                    {"beat_index": beat_index, "title": f"Etap {beat_index}", "summary": "Etap zakotwiczony w materiale.",
                     "moment_ids": [real_moment_id, "hallucinated-moment"],
                     "anchor_photo_ids": [ids[0]]}
                    for beat_index in (1, 2, 3)
                ]
            self.assertEqual(payload["ordering_mode"], "auto")
            self.assertEqual(payload["narrator_mode"], "auto")
            self.assertEqual(payload["narrator_voice"], "we")
            self.assertEqual(payload["people_present"], "Ania i Tomek")
            self.assertIn("pierwszej osobie liczby mnogiej", payload["narrator_guidance"])
            self.assertIn("3 różne ujęcia", payload["ordering_guidance"])
            return SimpleNamespace(text=json.dumps(concepts_response))

        concepts_client = FakeClient(concepts_response_for_project)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            concept_result = run_concepts(
                "test-project", config_path=self.config, project_dir=self.project,
                narrator_mode="auto", participants="Ania i Tomek",
                execute=True, client=concepts_client, stream=io.StringIO(),
            )
        self.assertEqual(concept_result["concept_count"], 3)
        concepts_saved = json.loads((self.project / "story_concepts.json").read_text(encoding="utf-8"))
        self.assertEqual(concepts_saved["concepts"][0]["beats"][0]["moment_ids"], observed_moment_ids)
        self.assertNotIn("hallucinated-moment", json.dumps(concepts_saved))

        prompts = []
        def story_response(kwargs, call):
            prompt = kwargs["contents"]
            prompts.append(prompt)
            self.assertIn(NARRATION_STYLE_RULES, kwargs["config"].system_instruction)
            if call == 1:
                self.assertNotIn(EDIT_STYLE_OVERRIDE_RULE, kwargs["config"].system_instruction)
            else:
                self.assertIn(EDIT_STYLE_OVERRIDE_RULE, kwargs["config"].system_instruction)
            payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
            if call == 1:
                self.assertEqual(payload["selected_concept"]["id"], 2)
                self.assertEqual(payload["selected_concept_beats"][0]["moment_ids"], observed_moment_ids)
                self.assertEqual(payload["selected_concept_beats"][0]["anchor_photo_ids"], ids)
                self.assertIn("podpowiedziami/kandydatami", prompt)
                self.assertIn("Targ przy rzece", payload["answers_to_questions"])
                self.assertIn("Gdańsku", payload["answers_to_questions"])
                self.assertEqual(payload["ordering_mode"], "person")
                self.assertEqual(payload["focus_person"], "Ania")
                self.assertEqual(payload["narrator_mode"], "auto")
                self.assertEqual(payload["narrator_voice"], "we")
                self.assertEqual(payload["people_present"], "Ania i Tomek")
                self.assertIn("nigdy nie przeskakuj na ja", prompt)
                self.assertIn("Twarde fakty i nazwy miejsc czerp wyłącznie z facts_md", prompt)
                self.assertIn("Niepotwierdzenie lokalizacji przez vision_notes nie jest sprzecznością", prompt)
                caption, duration = "", 2.8
            else:
                self.assertEqual(payload["user_feedback"], "mniej patosu, scena w Gdańsku")
                self.assertEqual(payload["ordering_mode"], "person")
                self.assertEqual(payload["focus_person"], "Ania")
                self.assertEqual(payload["narrator_mode"], "auto")
                self.assertEqual(payload["narrator_voice"], "we")
                self.assertEqual(payload["people_present"], "Ania i Tomek")
                self.assertEqual(payload["existing_storyboard_to_revise"]["scenes"][0]["caption"], "")
                self.assertEqual(payload["pace"], "dynamiczne")
                self.assertEqual(payload["selected_concept"]["id"], 2)
                caption, duration = "Spokojny kadr przy straganach.", 4.0
            return SimpleNamespace(text=json.dumps({
                "title": "Ulica i światło",
                "story_plan": [{"beat_index": 1, "title": "Ulica", "moment_ids": [observed_moment_ids[0], "fake-moment"], "note": "Początek."}],
                "scenes": [{
                    "scene_order": 1, "beat_index": 1, "photo_id": ids[0], "caption": caption,
                    "duration_s": duration, "uncertain": False, "facts_used": [],
                }],
            }))

        storyboard_client = FakeClient(story_response)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            first = run_storyboard(
                "test-project", config_path=self.config, project_dir=self.project,
                concept=2, answers="Targ przy rzece w Gdańsku", pace="dynamiczne",
                ordering_mode="person", focus_person="Ania", narrator_mode="auto", participants="Ania i Tomek",
                min_scenes=1, max_scenes=1, execute=True, client=storyboard_client,
                stream=io.StringIO(),
            )
            self.assertEqual(first["pace"], "dynamiczne")
            initial = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
            self.assertEqual(initial["scenes"][0]["caption"], "")
            self.assertEqual(initial["scenes"][0]["beat_index"], 1)
            self.assertEqual(initial["story_plan"][0]["moment_ids"], observed_moment_ids)
            self.assertEqual(initial["pace"], "dynamiczne")
            self.assertIn("plan_checks", initial)
            preview = (self.project / "storyboard_preview.html").read_text(encoding="utf-8")
            self.assertIn("[bez napisu — oddech wizualny]", preview)
            self.assertIn("Kontrola planu", preview)
            revised = run_storyboard(
                "test-project", config_path=self.config, project_dir=self.project,
                feedback="mniej patosu, scena w Gdańsku", min_scenes=1, max_scenes=1,
                execute=True, client=storyboard_client, stream=io.StringIO(),
            )
        self.assertEqual(revised["scene_count"], 1)
        self.assertEqual(revised["pace"], "dynamiczne")
        revised_storyboard = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(revised_storyboard["pace"], "dynamiczne")
        self.assertEqual(revised_storyboard["concept_id"], 2)
        self.assertIn("existing_storyboard_to_revise", prompts[1])
        self.assertEqual(len(storyboard_client.models.calls), 2)

    def test_narrator_modes_are_passed_into_stage_b2_generation_prompts(self):
        photo_ids = self.write_project(1, with_vision_notes=True)
        cases = [
            ("auto", "Ania i Tomek", "we"),
            ("auto", "Ania", "i"),
            ("auto", "", "impersonal"),
            ("we", "Ania", "we"),
            ("i", "Ania i Tomek", "i"),
            ("impersonal", "Ania", "impersonal"),
        ]
        for setting, participants, expected_voice in cases:
            def response(kwargs, _call):
                prompt = kwargs["contents"]
                payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
                self.assertEqual(payload["narrator_mode"], setting)
                self.assertEqual(payload["narrator_voice"], expected_voice)
                self.assertEqual(payload["people_present"], participants)
                self.assertIn("Podmiot narracji przez cały film ma być identyczny", prompt)
                if expected_voice == "we":
                    self.assertIn("pierwszej osobie liczby mnogiej", prompt)
                elif expected_voice == "i":
                    self.assertIn("pierwszej osobie liczby pojedynczej", prompt)
                else:
                    self.assertIn("bezosobowo i filmowo", prompt)
                return SimpleNamespace(text=json.dumps({
                    "title": "Jedna spójna opowieść",
                    "scenes": [{"scene_order": 1, "photo_id": photo_ids[0], "caption": "Kadr.", "duration_s": 4, "uncertain": False, "facts_used": []}],
                }))

            fake = FakeClient(response)
            with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
                result = run_storyboard(
                    "test-project", config_path=self.config, project_dir=self.project,
                    narrator_mode=setting, participants=participants,
                    min_scenes=1, max_scenes=1, execute=True, force=True,
                    client=fake, stream=io.StringIO(),
                )
            self.assertEqual(result["scene_count"], 1)

    def test_storyboard_accepts_ordinary_freeform_notes(self):
        photo_ids = self.write_project(1, with_vision_notes=True)
        notes_path = self.root / "story-notes.txt"
        notes_text = "W górach mocno wiało.\nZgubiliśmy parasol, ale wszyscy się śmiali."
        notes_path.write_text(notes_text, encoding="utf-8")

        def response(kwargs, _call):
            prompt = kwargs["contents"]
            payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
            self.assertEqual(payload["facts_md"], notes_text)
            self.assertIn("Twarde fakty i nazwy miejsc czerp wyłącznie z facts_md", prompt)
            return SimpleNamespace(text=json.dumps({
                "title": "Wiatr w górach",
                "scenes": [{"scene_order": 1, "photo_id": photo_ids[0], "caption": "Wiatr zrobił z parasola bohatera dnia.", "duration_s": 5.0, "uncertain": False, "facts_used": []}],
            }))

        fake = FakeClient(response)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            result = run_storyboard(
                "test-project", facts_path=notes_path, config_path=self.config,
                project_dir=self.project, min_scenes=1, max_scenes=1,
                execute=True, client=fake, stream=io.StringIO(),
            )
        self.assertEqual(result["scene_count"], 1)

    def test_storyboard_without_facts_ignores_fakty_md_in_current_directory(self):
        photo_ids = self.write_project(1, with_vision_notes=True)
        previous_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as cwd:
            try:
                os.chdir(cwd)
                Path("fakty.md").write_text(
                    "# Fakty z poprzedniego wyjazdu\n- [F1] To nie należy do tego projektu.\n",
                    encoding="utf-8",
                )

                def response(kwargs, _call):
                    prompt = kwargs["contents"]
                    payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
                    self.assertEqual(payload["facts_md"], "")
                    return SimpleNamespace(text=json.dumps({
                        "title": "Chwila w podróży",
                        "scenes": [{
                            "scene_order": 1,
                            "photo_id": photo_ids[0],
                            "caption": "Światło zatrzymuje nas na moment.",
                            "duration_s": 5,
                            "uncertain": False,
                            "facts_used": [],
                        }],
                    }))

                fake = FakeClient(response)
                with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
                    result = run_storyboard(
                        "test-project", config_path=self.config, project_dir=self.project,
                        min_scenes=1, max_scenes=1, execute=True, client=fake,
                        stream=io.StringIO(),
                    )
            finally:
                os.chdir(previous_cwd)
        self.assertEqual(result["scene_count"], 1)

    def test_storyboard_scene_targets_are_configurable_and_scale_to_photo_count(self):
        self.write_project(2, with_vision_notes=True)
        output = io.StringIO()
        result = run_storyboard(
            "test-project",
            config_path=self.config,
            facts_path=self.facts,
            project_dir=self.project,
            min_scenes=4,
            max_scenes=6,
            stream=output,
        )
        self.assertTrue(result["dry_run"])
        self.assertEqual((result["min_scenes"], result["max_scenes"]), (2, 2))
        self.assertIn("Docelowa liczba scen: 2–2", output.getvalue())
        self.assertIn("TRYB DRY-RUN", output.getvalue())

    def test_storyboard_cli_accepts_min_and_max_scene_overrides(self):
        self.write_project(5, with_vision_notes=True)
        output = io.StringIO()
        with redirect_stdout(output):
            status = main([
                "ai", "storyboard",
                "--project-id", "test-project",
                "--project-dir", str(self.project),
                "--config", str(self.config),
                "--facts", str(self.facts),
                "--min-scenes", "2",
                "--max-scenes", "4",
                "--answers", "Widzieliśmy stary most.",
                "--pace", "dynamiczne",
                "--narrator", "we",
                "--participants", "Ania i Tomek",
            ])
        self.assertEqual(status, 0)
        self.assertIn("Docelowa liczba scen: 2–4", output.getvalue())
        self.assertIn("Tempo: dynamiczne", output.getvalue())
        self.assertIn("Narracja: we → we", output.getvalue())

    def test_existing_storyboard_is_not_overwritten_without_force_or_api_call(self):
        self.write_project(1, with_vision_notes=True)
        existing = {"title": "manual", "scenes": []}
        target = self.project / "storyboard.json"
        target.write_text(json.dumps(existing), encoding="utf-8")
        fake = FakeClient(lambda _kwargs, _call: self.fail("existing result must prevent an API call"))

        with patch("photo_inventory.ai.pipeline.load_api_key", side_effect=lambda: self.fail("key must not be read")):
            with self.assertRaises(AiError):
                run_storyboard(
                    "test-project",
                    config_path=self.config,
                    facts_path=self.facts,
                    project_dir=self.project,
                    execute=True,
                    client=fake,
                    stream=io.StringIO(),
                )
        self.assertEqual(fake.models.calls, [])
        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), existing)

    def test_facts_with_paths_or_coordinates_are_rejected_before_api(self):
        for unsafe_line in (
            "- Notatka: GPS 23.12345, 56.65432",
            r"- Folder: C:\Users\me\Photos\Oman",
            "- Plik: /tmp/private.jpg",
        ):
            with self.subTest(unsafe_line=unsafe_line), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "fakty.md"
                path.write_text(
                    "## Kontekst filmu\n- Temat: podróż\n- Ton: spokojny\n"
                    "## Potwierdzone fakty\n- [F1] Bezpieczny fakt.\n"
                    "## Zakazy\n" + unsafe_line + "\n",
                    encoding="utf-8",
                )
                with self.assertRaises(AiError):
                    load_film_facts(path)

    def test_topic_tone_and_model_configuration_cannot_forward_local_paths(self):
        facts = load_film_facts(self.facts)
        with self.assertRaises(AiError):
            resolve_topic_tone(facts, topic=r"C:\Private\Photos", tone="ciepły")
        with self.assertRaises(AiError):
            resolve_topic_tone(facts, topic="podróż", tone="23.123456 56.654321")

        unsafe_config = self.root / "bad-config.yaml"
        unsafe_config.write_text("model: C:/Private/model.yaml\n", encoding="utf-8")
        with self.assertRaises(AiError):
            load_ai_config(unsafe_config)

    def test_api_metadata_excludes_taken_at_provenance_path_and_gps(self):
        item = _photo("000000000001")
        item["taken_at_provenance"] = {
            "source": "creation_time", "raw_value": "SYNTHETIC_RAW_PROVENANCE_NOT_FOR_API",
            "resolution": "window_photo_offset", "applied_offset": "+01:00",
            "evidence_photo_id": "synthetic-evidence",
            "filename_delta_s": -1900, "filename_check": "warn",
        }
        item["folder_tags"] = ["Oman", r"C:\Photos", "23.1, 56.2"]
        item["place_label"] = r"C:\Photos\Oman"
        filtered = api_metadata(item)
        self.assertEqual(filtered["folder_tags"], [])
        with_tags = api_metadata(item, use_folder_tags=True)
        self.assertEqual(with_tags["folder_tags"], ["Oman"])
        self.assertIsNone(filtered["place_label"])
        self.assertNotIn("taken_at_provenance", filtered)
        self.assertNotIn("SYNTHETIC_RAW_PROVENANCE_NOT_FOR_API", json.dumps(filtered))
        self.assertNotIn("gps", filtered)
        self.assertNotIn("relative_path", filtered)
        self.assertNotIn("preview_path", filtered)

    def test_creator_model_filter_uses_exact_tokens_and_preserves_multimodal_gemini(self):
        accepted = (
            "models/gemini-2.5-flash",
            "gemini-3.1-flash-lite",
            "gemini-3.8-flash",
            "gemini-4-neon",
            "gemini-imagehelper-flash",
            "gemini-embeddingish-flash",
            "gemini-liveliness-flash",
            "gemini-robotic-club-flash",
            "gemini-nano-bananaish-flash",
            "gemini-computer-useful-preview",
            "gemini-native-audiox-preview",
        )
        rejected = (
            "gemini-2.0-image",
            "imagen-4",
            "veo-3",
            "lyria-2",
            "gemini-2.5-flash-preview-tts",
            "text-embedding-004",
            "gemini-live-2.5",
            "gemini-robotics-er",
            "gemini-aqa",
            "gemini-nano-banana-pro",
            "gemini-native-audio",
            "gemini-computer-use-preview",
            "GEMINI-2.5-IMAGE",
        )
        listed = [(name, None, None, None) for name in (*accepted, *rejected)]
        self.assertEqual(
            [row[0] for row in filter_creator_models(listed)],
            list(accepted),
        )

    def test_model_listing_uses_only_mocked_sdk(self):
        calls = []

        class Models:
            def list(self, *, config):
                calls.append(config.page_size)
                return [
                    SimpleNamespace(
                        name="models/zeta",
                        display_name="Zeta",
                        input_token_limit=1000,
                        output_token_limit=200,
                        supported_actions=["generateContent"],
                    ),
                    SimpleNamespace(
                        name="models/embedding-only",
                        display_name="Embedding",
                        input_token_limit=1000,
                        output_token_limit=0,
                        supported_actions=["embedContent"],
                    ),
                    SimpleNamespace(
                        name="models/alpha",
                        display_name="Alpha",
                        input_token_limit=2000,
                        output_token_limit=400,
                        supported_actions=["generateContent"],
                    ),
                    SimpleNamespace(
                        name="models/generation-method",
                        display_name="Generation Method",
                        supported_generation_methods=["generateContent"],
                    ),
                    SimpleNamespace(name="models/legacy", display_name="Legacy"),
                    SimpleNamespace(
                        name="models/unsupported-method",
                        supported_generation_methods=["embedContent"],
                    ),
                ]

        client = SimpleNamespace(models=Models())
        output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            models = run_list_models(client=client, stream=output, sleep=lambda _delay: None)
        self.assertEqual(calls, [1000])
        self.assertEqual(
            [model[0] for model in models],
            ["models/alpha", "models/generation-method", "models/legacy", "models/zeta"],
        )
        self.assertIn("models/alpha", output.getvalue())
        self.assertNotIn("embedding-only", output.getvalue())

    def test_retry_uses_exponential_backoff_and_bad_model_error_is_clear(self):
        attempts = 0
        delays: list[float] = []

        def sometimes_fails():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise FakeHttpError(429)
            if attempts == 2:
                raise FakeHttpError(503)
            return "ok"

        self.assertEqual(
            call_with_retry(
                sometimes_fails,
                max_retries=2,
                initial_delay_s=0.5,
                max_delay_s=1.0,
                sleep=delays.append,
                model="models/mock-model",
            ),
            "ok",
        )
        self.assertEqual(delays, [0.5, 1.0])

        with self.assertRaisesRegex(AiError, "models/mock-missing.*HTTP 404"):
            call_with_retry(
                lambda: (_ for _ in ()).throw(FakeHttpError(404)),
                max_retries=1,
                initial_delay_s=0.1,
                max_delay_s=0.2,
                sleep=lambda _delay: None,
                model="models/mock-missing",
            )

    def test_retry_after_is_honored_capped_and_429_message_is_actionable(self):
        cases = [
            ("Quota exceeded: requests per day; api_key=TOPSECRET", "120", 65.0, "dzienny limit RPD"),
            ("Quota exceeded: requests per minute", "5", 5.0, "minutowy limit RPM"),
        ]
        for reason, retry_after, expected_delay, quota_hint in cases:
            with self.subTest(retry_after=retry_after):
                delays = []
                body = {"error": {"message": reason}}
                response = SimpleNamespace(
                    headers={"Retry-After": retry_after},
                    json=lambda body=body: body,
                )
                error = FakeHttpError(429, response=response)
                with self.assertRaises(AiError) as raised:
                    call_with_retry(
                        lambda: (_ for _ in ()).throw(error),
                        max_retries=1,
                        initial_delay_s=0.1,
                        max_delay_s=0.2,
                        sleep=delays.append,
                        model="models/mock-model",
                    )
                message = str(raised.exception)
                self.assertEqual(delays, [expected_delay])
                self.assertIn(quota_hint, message)
                self.assertIn("vision_model", message)
                self.assertIn("HTTP 429", message)
                self.assertNotIn("TOPSECRET", message)

    def test_uncertain_without_explicit_warnings_does_not_create_a_banner_warning(self):
        photo_id = "0123456789ab"
        result = _validate_storyboard({"title": "Wyjazd", "scenes": [{
            "scene_order": 1, "photo_id": photo_id, "caption": "Poranek nad morzem.",
            "duration_s": 4.0, "uncertain": True, "facts_used": [],
        }]}, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=1)
        scene = result["scenes"][0]
        self.assertTrue(scene["uncertain"], "Preserve the legacy-compatible boolean metadata")
        self.assertNotIn("warnings", scene)

    def test_storyboard_fact_mismatches_are_field_specific_nonblocking_warnings(self):
        photo_id = "0123456789ab"
        response = {"title": "Oman", "scenes": [{
            "scene_order": 1, "photo_id": photo_id,
            "caption": "Nadmorska droga w Omanie.", "duration_s": 4.0,
            "uncertain": True, "facts_used": ["F404"],
            "warnings": [{"field": "caption", "message": "Jawna sprzeczność: użytkownik podał inne miejsce."}],
        }]}
        result = _validate_storyboard(
            response, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset({"F1"}),
            min_scenes=1, max_scenes=5,
        )
        self.assertEqual(result["scenes"][0]["caption"], "Nadmorska droga w Omanie.")
        self.assertEqual(result["scenes"][0]["facts_used"], [])
        self.assertEqual(
            [warning["field"] for warning in result["scenes"][0]["warnings"]],
            ["caption"],  # unknown fact IDs are dropped silently, no technical scene warning
        )
        prompt = _story_prompt(
            "wyjazd", "ciepły", FilmFacts("Byliśmy w Omanie.", frozenset(), None, None),
            [{"photo_id": photo_id, "vision_notes": "jasna plaża i skały"}],
            min_scenes=1, max_scenes=1,
        )
        self.assertIn("Nie wnioskuj, że Oman", prompt)
        self.assertIn("ostrzeżenie", prompt)
        self.assertIn("nie blokuj storyboardu", prompt)
        self.assertIn("caption", result["scenes"][0]["warnings"][0]["field"])
        self.assertNotIn("facts_used", [warning["field"] for warning in result["scenes"][0]["warnings"]])

    def test_storyboard_normalizes_new_opening_title_card_but_preserves_existing_one(self):
        photo_id = "0123456789ab"
        response = {"title": "Podróż", "scenes": [
            {"scene_order": 1, "scene_type": "title_card", "photo_id": None, "caption": "INTRO"},
            {"scene_order": 2, "scene_type": "photo", "photo_id": photo_id, "caption": "Pierwszy kadr.", "duration_s": 4},
        ]}
        normalized = _validate_storyboard(
            response, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset(), min_scenes=2, max_scenes=2,
        )
        self.assertEqual(len(normalized["scenes"]), 1)
        self.assertEqual(normalized["scenes"][0]["scene_order"], 1)
        self.assertIn("Usunięto nową planszę", normalized["plan_checks"]["normalizations"][0])
        preserved = _validate_storyboard(
            response, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset(), min_scenes=2, max_scenes=2,
            existing_storyboard_to_revise={"scenes": [{"scene_type": "title_card", "photo_id": None}]},
        )
        self.assertEqual(preserved["scenes"][0]["scene_type"], "title_card")
        self.assertEqual(preserved["scenes"][0]["caption"], "INTRO")
        self.assertEqual(preserved["plan_checks"]["normalizations"], [])

    def test_storyboard_validator_keeps_stable_scene_id_only_for_same_photo(self):
        photo_id = "0123456789ab"
        original = {"scene_type": "photo", "photo_id": photo_id, "scene_id": "stable-photo-1"}
        same = _validate_storyboard({"title": "Kadry", "scenes": [
            {"photo_id": photo_id, "scene_id": "stable-photo-1", "caption": "Widok", "duration_s": 4},
        ]}, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=1,
            existing_storyboard_to_revise={"scenes": [original]})
        self.assertEqual(same["scenes"][0]["scene_id"], "stable-photo-1")
        changed = _validate_storyboard({"title": "Kadry", "scenes": [
            {"photo_id": photo_id, "scene_id": "other-id", "caption": "Widok", "duration_s": 4},
        ]}, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=1,
            existing_storyboard_to_revise={"scenes": [original]})
        self.assertNotIn("scene_id", changed["scenes"][0])

    def test_storyboard_ai_accepts_title_cards_and_prompt_preserves_them(self):
        photo_id = "0123456789ab"
        response = {"title": "Podróż", "story_plan": [
            {"beat_index": 1, "title": "Przyjazd", "moment_ids": ["moment-real", "moment-fake"], "note": "Otwarcie."},
        ], "scenes": [
            {"scene_order": 1, "scene_type": "title_card", "photo_id": None, "caption": "Nowy dzień"},
            {"scene_order": 2, "photo_id": photo_id, "caption": "Widok", "duration_s": 4.0, "uncertain": False, "facts_used": []},
            {"scene_order": 3, "scene_type": "title_card", "photo_id": None, "caption": "", "duration_s": 2.5, "uncertain": False, "facts_used": []},
        ]}
        result = _validate_storyboard(
            response, allowed_photo_ids={photo_id}, allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=5,
            existing_storyboard_to_revise={"scenes": [{"scene_type": "title_card", "photo_id": None}]},
            allowed_moment_ids={"moment-real"},
        )
        self.assertEqual(result["story_plan"][0]["moment_ids"], ["moment-real"])
        self.assertEqual([item["scene_type"] for item in result["scenes"]], ["title_card", "photo", "title_card"])
        self.assertIsNone(result["scenes"][0]["photo_id"])
        facts = FilmFacts("", frozenset(), None, None)
        existing = {"scenes": [response["scenes"][0], response["scenes"][2]]}
        prompt = _story_prompt("wyjazd", "ciepły", facts, [], min_scenes=1, max_scenes=5, pace="standard", feedback="zachowaj", existing_storyboard=existing, moments={}, ordering_mode="auto", focus_person=None, narrator_mode="auto", narrator_voice="", participants="", narration_mode="voiceover")
        self.assertIn("0–4 czarne plansze", prompt)
        self.assertIn("nigdy nie jest czytana przez lektora", prompt)
        self.assertIn("Ręczne plansze użytkownika", prompt)
        self.assertIn("Nowy dzień", prompt)


    def test_video_describe_uses_gemini_sheet_metadata_and_resumes_incrementally(self):
        self.write_project(1)
        video_ids = ["abcdef123456", "abcdef123457", "abcdef123458", "abcdef123459"]
        source = self.root / "video-source"
        source.mkdir()
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_root"] = str(source)
        for index, video_id in enumerate(video_ids):
            relative = f"trip-{index}.mp4"
            (source / relative).write_bytes(b"offline fake media")
            _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
            manifest["photos"].append({
                **_photo(video_id, index=index + 2), "relative_path": relative, "media_type": "video",
                "duration_s": 12.5 + index, "has_audio": True,
            })
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        with patch("photo_inventory.ai.pipeline._video_contact_sheet_bytes", return_value=b"synthetic-contact-sheet") as sheet, patch(
            "photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"
        ):
            result = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                max_vision_photos=5, include_videos=True, execute=True, client=fake,
                sleep=lambda _delay: None, stream=io.StringIO(),
            )
            self.assertEqual(result["completed_count"], 2)
            self.assertEqual(sheet.call_count, 1, "mixed projects reserve one video slot at a five-item budget")
            self.assertEqual((result["photo_batches"], result["video_batches"], result["api_calls"]), (1, 1, 2))
            payloads = []
            for call in fake.models.calls:
                metadata = [
                    json.loads(part.text.removeprefix("PHOTO_METADATA "))
                    for part in call["contents"]
                    if isinstance(getattr(part, "text", None), str) and part.text.startswith("PHOTO_METADATA ")
                ]
                self.assertEqual(len({item.get("media_type", "photo") for item in metadata}), 1)
                self.assertTrue(all("photo_id" not in item for item in metadata))
                payloads.extend(metadata)
                instruction = call["contents"][0].text
                is_video_batch = metadata[0].get("media_type") == "video"
                for index, item in enumerate(metadata):
                    self.assertEqual(call["contents"][2 + index * 3].text, f"{'Tryptyk' if is_video_batch else 'Obraz'} {item['alias']}:")
                if is_video_batch:
                    self.assertEqual([item["alias"] for item in metadata], ["D01"])
                    self.assertIn("15%", instruction)
                    self.assertIn("50%", instruction)
                    self.assertIn("85%", instruction)
                    self.assertIn("widoczny ruch", instruction)
                    self.assertIn("bez dopowiadania dźwięku", instruction)
                else:
                    self.assertNotRegex(instruction.casefold(), r"tryptyk|klip")
            video_metadata = [item for item in payloads if item.get("media_type") == "video"]
            self.assertEqual(len(video_metadata), 1)
            self.assertEqual(video_metadata[0]["alias"], "D01")
            self.assertTrue(video_metadata[0]["has_audio"])
            self.assertEqual(video_metadata[0]["orientation"], "landscape")
            self.assertTrue(video_metadata[0]["relative_path"].endswith(".mp4"))
            sent_video = next(item for item in manifest["photos"] if item["relative_path"] == video_metadata[0]["relative_path"])
            self.assertIn(sent_video["photo_id"], video_ids)
            notes = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
            self.assertIn(sent_video["photo_id"], {item["photo_id"] for item in notes["photos"]})
            calls = len(fake.models.calls)
            resumed = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                max_vision_photos=5, include_videos=True, execute=True, client=fake,
                sleep=lambda _delay: None, stream=io.StringIO(),
            )
            self.assertEqual(resumed["api_calls"], 0)
            self.assertEqual(resumed["type_marker_warning_ids"], [])
            self.assertEqual(len(fake.models.calls), calls)

    def test_failed_selected_clip_releases_its_slot_to_next_candidate_within_global_limit(self):
        self.write_project(1)
        video_ids = ["abcdef123456", "abcdef123457"]
        source = self.root / "source"; source.mkdir()
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")); manifest["source_root"] = str(source)
        for index, video_id in enumerate(video_ids):
            filename = f"clip-{index}.mp4"
            (source / filename).write_bytes(b"fake")
            _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
            manifest["photos"].append({**_photo(video_id, index=index + 2), "relative_path": filename,
                                        "media_type": "video", "duration_s": 12.0, "has_audio": False})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        with patch("photo_inventory.ai.pipeline._video_contact_sheet_bytes", side_effect=[None, b"replacement-contact-sheet"]) as sheet, patch(
            "photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"
        ):
            result = run_describe("test-project", config_path=self.config, project_dir=self.project,
                                  max_vision_photos=4, include_videos=True, execute=True, client=fake,
                                  sleep=lambda _delay: None, stream=io.StringIO())
        self.assertEqual(sheet.call_count, 2)
        self.assertEqual(result["completed_count"], 2)
        selected = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))["vision_photo_ids"]
        self.assertEqual(len(selected), 2)
        self.assertTrue(any(item in selected for item in video_ids))

    def test_video_only_projects_obey_global_budget_and_zero_means_all(self):
        self.write_project(1)
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["photos"] = []
        ids = []
        for index in range(5):
            video_id = f"{index + 100:012x}"
            ids.append(video_id)
            _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
            manifest["photos"].append({**_photo(video_id, index=index), "relative_path": f"clip-{index}.mp4",
                                        "media_type": "video", "duration_s": 10 + index, "has_audio": False,
                                        "taken_at": f"2026-04-0{index + 1}T12:00:00+00:00"})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        before = _project_file_hashes(self.project)
        limited_output = io.StringIO()
        limited = run_describe("test-project", config_path=self.config, project_dir=self.project,
                               max_vision_photos=3, include_videos=True, stream=limited_output)
        self.assertEqual(limited["pending_count"], 3)
        self.assertIn("Do opisania: 0 zdjęć i 3 klipów", limited_output.getvalue())
        self.assertEqual(_project_file_hashes(self.project), before)
        unlimited = run_describe("test-project", config_path=self.config, project_dir=self.project,
                                 max_vision_photos=0, include_videos=True, stream=io.StringIO())
        self.assertEqual(unlimited["pending_count"], 5)
        self.assertEqual(_project_file_hashes(self.project), before)

        fake = FakeClient(lambda kwargs, _call: self.describe_response(kwargs))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"), patch(
            "photo_inventory.vision_index.model_status", return_value={"ready": False},
        ), patch("photo_inventory.ai.pipeline._video_contact_sheet_bytes", return_value=b"synthetic-contact-sheet"):
            executed = run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                max_vision_photos=3, include_videos=True, execute=True, client=fake,
                sleep=lambda _delay: None, stream=io.StringIO(),
            )
        self.assertEqual(executed["completed_count"], 3)
        self.assertEqual(len(fake.models.calls), 1)
        chosen = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))["vision_photo_ids"]
        self.assertEqual(len(chosen), 3)
        self.assertEqual(chosen, sorted(chosen, key=lambda pid: ids.index(pid)))

    def test_unavailable_video_without_project_thumbnail_is_skipped_not_uploaded(self):
        self.write_project(1)
        video_id = "abcdef123456"
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["photos"] = [{**_photo(video_id, index=2), "relative_path": "missing.mp4", "media_type": "video", "duration_s": 15.0}]
        manifest["source_root"] = str(self.root / "missing-source")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        (self.project / "previews" / f"{video_id}.jpg").unlink(missing_ok=True)
        fake = FakeClient(lambda _kwargs, _call: self.fail("unavailable media must not reach Gemini"))
        result = run_describe("test-project", config_path=self.config, project_dir=self.project,
                              include_videos=True, execute=True, client=fake, stream=io.StringIO())
        self.assertEqual(result["api_calls"], 0)
        self.assertEqual(fake.models.calls, [])

    def test_storyboard_video_cuts_allow_repeated_ids_and_scene_refs_are_transient(self):
        video_id = "abcdef123456"
        existing = {
            "cut-a": {"photo_id": video_id, "clip_start_s": 1.0, "clip_end_s": 3.0, "_media_duration_s": 12.0},
            "cut-b": {"photo_id": video_id, "clip_start_s": 8.0, "clip_end_s": 10.0, "_media_duration_s": 12.0},
        }
        result = _validate_storyboard({"title": "Wyprawa", "scenes": [
            {"scene_order": 1, "scene_type": "video", "photo_id": video_id,
             "scene_ref": "cut-b", "caption": "model caption", "facts_used": ["F1"]},
            {"scene_order": 2, "scene_type": "video", "photo_id": "wrong",
             "scene_ref": "cut-a", "clip_start_s": 0, "clip_end_s": 4},
        ]}, allowed_photo_ids=set(), allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=4,
           existing_video_refs=existing, include_videos=False)
        self.assertEqual([scene["photo_id"] for scene in result["scenes"]], [video_id, video_id])
        self.assertEqual([(scene["clip_start_s"], scene["clip_end_s"]) for scene in result["scenes"]], [(8.0, 10.0), (1.0, 3.0)])
        for scene in result["scenes"]:
            self.assertEqual(scene["caption"], "")
            self.assertEqual(scene["facts_used"], [])
            self.assertEqual(scene["video_audio"], "muted")
            self.assertNotIn("scene_ref", scene)
        generated = _validate_storyboard({"title": "Klipy", "scenes": [
            {"scene_order": 1, "scene_type": "photo", "photo_id": video_id,
             "clip_start_s": 2, "clip_end_s": 5, "caption": "nie powinno zostać", "duration_s": 4},
            {"scene_order": 2, "scene_type": "video", "photo_id": video_id,
             "clip_start_s": 5, "clip_end_s": 8, "caption": "ignore", "facts_used": ["F1"]},
            {"scene_order": 3, "scene_type": "photo", "photo_id": video_id,
             "clip_start_s": float("nan"), "clip_end_s": True, "duration_s": float("inf"), "caption": "ignore"},
        ]}, allowed_photo_ids=set(), allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=4,
           allowed_video_media={video_id: {"duration_s": 10}}, include_videos=True)
        self.assertEqual(len(generated["scenes"]), 3)
        self.assertTrue(all(scene["scene_type"] == "video" for scene in generated["scenes"]))
        self.assertEqual([scene["duration_s"] for scene in generated["scenes"]], [5.0, 5.0, 5.0])
        self.assertEqual((generated["scenes"][2]["clip_start_s"], generated["scenes"][2]["clip_end_s"]), (0.0, 5.0))
        self.assertTrue(all(scene["video_audio"] == "muted" and scene["caption"] == "" and scene["facts_used"] == [] for scene in generated["scenes"]))


    def test_storyboard_ai_can_propose_normalized_video_scene_when_enabled(self):
        photo_ids = self.write_project(1, with_vision_notes=True)
        video_id = "abcdef123456"
        _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["photos"].append({**_photo(video_id, index=2), "relative_path": "clip.mp4", "media_type": "video", "duration_s": 12.0, "has_audio": True})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        notes_path = self.project / "vision_notes.json"
        notes = json.loads(notes_path.read_text(encoding="utf-8"))
        notes["photos"].append({"photo_id": video_id, "media_type": "video", "duration_s": 12.0,
                                "has_audio": True, "taken_at": None, "folder_tags": [], "place_label": None,
                                "vision_notes": "Ruchliwa ulica z samochodami."})
        notes_path.write_text(json.dumps(notes), encoding="utf-8")
        def reply(kwargs, _call):
            prompt = kwargs["contents"]
            payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
            self.assertTrue(payload["ai_include_videos"])
            self.assertIn(video_id, [item["photo_id"] for item in payload["vision_notes"]])
            return SimpleNamespace(text=json.dumps({"title": "Klip w mieście", "scenes": [
                {"scene_order": 1, "scene_type": "photo", "photo_id": photo_ids[0], "caption": "Początek", "duration_s": 4, "uncertain": False, "facts_used": []},
                {"scene_order": 2, "scene_type": "video", "photo_id": video_id, "clip_start_s": 3, "clip_end_s": 7,
                 "duration_s": 999, "video_audio": "on", "caption": "powinno być puste", "facts_used": ["F1"]},
            ]}))
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_storyboard("test-project", config_path=self.config, project_dir=self.project,
                           include_videos=True, execute=True, force=True, client=FakeClient(reply),
                           sleep=lambda _delay: None, stream=io.StringIO())
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        video_scene = next(scene for scene in saved["scenes"] if scene["scene_type"] == "video")
        self.assertEqual((video_scene["clip_start_s"], video_scene["clip_end_s"], video_scene["duration_s"]), (0.0, 5.0, 5.0))
        self.assertEqual(video_scene["caption"], "")
        self.assertEqual(video_scene["facts_used"], [])
        self.assertEqual(video_scene["video_audio"], "muted")

    def test_feedback_preserves_multiple_noncontiguous_manual_video_cuts_when_ai_videos_off(self):
        photo_ids = self.write_project(2, with_vision_notes=True)
        video_id = "abcdef123456"
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _write_jpeg(self.project / "previews" / f"{video_id}.jpg")
        manifest["photos"].append({**_photo(video_id, index=3), "relative_path": "clip.mp4", "media_type": "video", "duration_s": 20.0, "has_audio": True})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        existing = {"schema_version": STORYBOARD_SCHEMA, "title": "Film", "scenes": [
            {"scene_order": 1, "scene_type": "photo", "photo_id": photo_ids[0], "caption": "A", "duration_s": 4, "facts_used": [], "uncertain": False},
            {"scene_order": 2, "scene_type": "video", "photo_id": video_id, "caption": "", "clip_start_s": 1.0, "clip_end_s": 3.0, "duration_s": 2.0, "video_audio": "muted", "facts_used": [], "uncertain": False},
            {"scene_order": 3, "scene_type": "photo", "photo_id": photo_ids[1], "caption": "B", "duration_s": 4, "facts_used": [], "uncertain": False},
            {"scene_order": 4, "scene_type": "video", "photo_id": video_id, "caption": "", "clip_start_s": 8.0, "clip_end_s": 10.0, "duration_s": 2.0, "video_audio": "on", "facts_used": [], "uncertain": False},
        ]}
        (self.project / "storyboard.json").write_text(json.dumps(existing), encoding="utf-8")

        def reply(kwargs, _call):
            prompt = kwargs["contents"]
            payload = json.loads(prompt.split("JSON wejściowy:\n", 1)[1])
            refs = payload["existing_storyboard_to_revise"]["scenes"]
            self.assertEqual([scene["scene_ref"] for scene in refs if scene["scene_type"] == "video"], ["S2", "S4"])
            return SimpleNamespace(text=json.dumps({"title": "Film po poprawie", "scenes": [
                {"scene_order": 1, "scene_type": "photo", "photo_id": photo_ids[0], "caption": "A poprawione", "duration_s": 4, "uncertain": False, "facts_used": []},
                {"scene_order": 2, "scene_type": "photo", "photo_id": photo_ids[1], "caption": "B poprawione", "duration_s": 4, "uncertain": False, "facts_used": []},
                {"scene_order": 3, "scene_type": "video", "scene_ref": "unknown", "photo_id": video_id,
                 "clip_start_s": 1.2, "clip_end_s": 3.1, "duration_s": 1.9, "video_audio": "muted"},
                {"scene_order": 4, "scene_type": "video", "scene_ref": "unknown", "photo_id": video_id,
                 "clip_start_s": 7.8, "clip_end_s": 10.2, "duration_s": 2.4, "video_audio": "muted"},
            ]}))
        fake = FakeClient(reply)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_storyboard("test-project", config_path=self.config, project_dir=self.project,
                           feedback="zachowaj klipy", include_videos=False, execute=True,
                           force=True, client=fake, sleep=lambda _delay: None, stream=io.StringIO())
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        video_scenes = [scene for scene in saved["scenes"] if scene["scene_type"] == "video"]
        self.assertEqual([(scene["clip_start_s"], scene["clip_end_s"]) for scene in video_scenes], [(1.0, 3.0), (8.0, 10.0)])
        self.assertEqual([scene["video_audio"] for scene in video_scenes], ["muted", "on"])
        self.assertTrue(all("scene_ref" not in scene and "_matched_scene_ref" not in scene for scene in saved["scenes"]))


if __name__ == "__main__":
    unittest.main()
