"""Identical copies: the scan keeps the first file, skips the rest and reports them. A real photo_id collision still fails.

Offline only: EXIF reading and the location step are stubbed; nothing touches the network.
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_inventory import project_scan
from photo_inventory.creator_web import CreatorApp
from photo_inventory.project_scan import scan_project

METADATA = {
    "dimensions": {"width_px": 80, "height_px": 40},
    "exif_orientation": 1,
    "orientation": "landscape",
    "exif_datetime": {"value": "2026:04:05 12:30:00", "timezone": "+03:00"},
    "gps": {"latitude_decimal_degrees": None, "longitude_decimal_degrees": None, "status": "brak"},
    "read_status": "ok",
    "read_error": None,
}


def _jpeg_bytes(color):
    buffer = io.BytesIO()
    Image.new("RGB", (80, 40), color).save(buffer, format="JPEG")
    return buffer.getvalue()


class _ScanBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.project = self.root / "project"
        self.project.mkdir()
        self.gallery = self.root / "gallery_state.json"

    def write(self, relative, data):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def scan(self, project_id="dups"):
        with patch("photo_inventory.project_scan.core._inspect_photo", return_value=METADATA):
            return scan_project(self.source, project_id, project_dir=self.project,
                                gallery_state_path=self.gallery)


class ScanDuplicateTests(_ScanBase):
    def test_identical_copies_keep_the_first_file_and_report_the_rest(self):
        same = _jpeg_bytes((190, 90, 30))
        self.write("IMG_B.jpg", same)          # sorted after day/IMG_A.jpg
        self.write("day/IMG_A.jpg", same)      # the first in the deterministic order
        self.write("IMG_C.jpg", _jpeg_bytes((30, 90, 190)))
        manifest = self.scan()

        paths = sorted(photo["relative_path"] for photo in manifest["photos"])
        self.assertEqual(paths, ["IMG_C.jpg", "day/IMG_A.jpg"])
        self.assertEqual(manifest["summary"]["photo_count"], 2)
        self.assertEqual(manifest["summary"]["skipped_duplicate_count"], 1)
        [pair] = manifest["skipped_duplicates"]
        kept_id = next(p["photo_id"] for p in manifest["photos"] if p["relative_path"] == "day/IMG_A.jpg")
        self.assertEqual(pair, {"photo_id": kept_id, "kept_path": "day/IMG_A.jpg", "skipped_path": "IMG_B.jpg"})
        warning = next(text for text in manifest["warnings"] if text.startswith("Pominięto"))
        self.assertIn("Pominięto 1 identyczną kopię (zachowano pierwszy plik)", warning)
        self.assertIn("IMG_B.jpg (duplikat day/IMG_A.jpg)", warning)
        # Written to disk too, and the skipped copy never gets a preview.
        on_disk = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["skipped_duplicates"], manifest["skipped_duplicates"])
        self.assertEqual(sorted(p.name for p in (self.project / "previews").iterdir()),
                         sorted(f"{photo['photo_id']}.jpg" for photo in manifest["photos"]))

    def test_three_copies_use_the_plural_phrase(self):
        same = _jpeg_bytes((10, 200, 10))
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            self.write(name, same)
        manifest = self.scan()
        self.assertEqual(manifest["summary"]["skipped_duplicate_count"], 2)
        self.assertEqual([p["skipped_path"] for p in manifest["skipped_duplicates"]], ["b.jpg", "c.jpg"])
        warning = next(text for text in manifest["warnings"] if text.startswith("Pominięto"))
        self.assertIn("Pominięto 2 identyczne kopie", warning)

    def test_more_than_five_duplicates_keep_a_short_warning_and_the_full_list(self):
        same = _jpeg_bytes((120, 120, 40))
        for index in range(7):
            self.write(f"copy_{index}.jpg", same)
        manifest = self.scan()
        self.assertEqual(manifest["summary"]["skipped_duplicate_count"], 6)
        self.assertEqual(len(manifest["skipped_duplicates"]), 6)
        warning = next(text for text in manifest["warnings"] if text.startswith("Pominięto"))
        self.assertIn("Pominięto 6 identycznych kopii", warning)
        self.assertEqual(warning.count("(duplikat copy_0.jpg)"), 5)
        self.assertIn("… i 1 kolejnych", warning)
        self.assertIn("copy_5.jpg (duplikat copy_0.jpg)", warning)  # the first five skipped copies are named
        self.assertNotIn("copy_6.jpg", warning)  # the sixth is only counted in the text, listed in manifest
        self.assertEqual(manifest["skipped_duplicates"][-1]["skipped_path"], "copy_6.jpg")

    def test_real_photo_id_collision_still_fails_and_keeps_the_old_manifest(self):
        self.write("IMG_1.jpg", _jpeg_bytes((1, 2, 3)))
        before = self.scan()
        manifest_bytes = (self.project / "manifest.json").read_bytes()

        self.write("IMG_2.jpg", _jpeg_bytes((9, 9, 9)))
        hashes = {"IMG_1.jpg": "1234567890ab" + "c" * 52, "IMG_2.jpg": "1234567890ab" + "d" * 52}

        def fake_hash(path):
            return hashes.get(Path(path).name, "f" * 64)

        with patch("photo_inventory.project_scan._hash_file", side_effect=fake_hash), \
                patch("photo_inventory.project_scan.core._inspect_photo", return_value=METADATA):
            with self.assertRaises(ValueError) as raised:
                scan_project(self.source, "dups", project_dir=self.project, gallery_state_path=self.gallery)
        self.assertIn("Kolizja 12-znakowego photo_id", str(raised.exception))
        self.assertEqual((self.project / "manifest.json").read_bytes(), manifest_bytes)
        self.assertEqual(len(before["photos"]), 1)

    def test_no_duplicates_means_zero_count_empty_list_and_no_new_warning(self):
        self.write("IMG_1.jpg", _jpeg_bytes((1, 2, 3)))
        self.write("IMG_2.jpg", _jpeg_bytes((9, 9, 9)))
        manifest = self.scan()
        self.assertEqual(manifest["summary"]["skipped_duplicate_count"], 0)
        self.assertEqual(manifest["skipped_duplicates"], [])
        self.assertFalse([text for text in manifest["warnings"] if "Pominięto" in text])

    def test_plural_phrase_rules(self):
        phrase = project_scan._copies_phrase
        self.assertEqual(phrase(1), "1 identyczną kopię")
        self.assertEqual(phrase(2), "2 identyczne kopie")
        self.assertEqual(phrase(4), "4 identyczne kopie")
        self.assertEqual(phrase(5), "5 identycznych kopii")
        self.assertEqual(phrase(12), "12 identycznych kopii")
        self.assertEqual(phrase(22), "22 identyczne kopie")


class CreatorIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "trip"
        self.source.mkdir()
        same = _jpeg_bytes((50, 150, 50))
        (self.source / "one.jpg").write_bytes(same)
        (self.source / "sub").mkdir()
        (self.source / "sub" / "two.jpg").write_bytes(same)
        (self.source / "three.jpg").write_bytes(_jpeg_bytes((5, 5, 200)))
        self.app = CreatorApp(self.root)

    def test_project_with_duplicates_scans_and_reports_to_the_ui_data(self):
        with patch("photo_inventory.project_scan.core._inspect_photo", return_value=METADATA), \
                patch.object(CreatorApp, "_run_locations_refresh", return_value={"status": "off"}):
            project_id, job_id = self.app.create_project({"source_dir": str(self.source), "project_name": "Dup trip"})
            deadline = time.monotonic() + 20
            job = self.app.job(job_id)
            while job["status"] not in {"done", "error"} and time.monotonic() < deadline:
                time.sleep(0.02)
                job = self.app.job(job_id)
        self.assertEqual(job["status"], "done", job.get("message"))

        folder = self.app.project_root / project_id
        summary = self.app._summary(project_id, folder, include_tts_voices=False)
        self.assertEqual(summary["photo_count"], 2)
        self.assertEqual(summary["skipped_duplicate_count"], 1)
        self.assertTrue(any("Pominięto 1 identyczną kopię" in text for text in summary["scan_warnings"]))

    def test_summary_of_a_project_without_duplicates_has_no_scan_warnings(self):
        (self.source / "sub" / "two.jpg").unlink()
        with patch("photo_inventory.project_scan.core._inspect_photo", return_value=METADATA), \
                patch.object(CreatorApp, "_run_locations_refresh", return_value={"status": "off"}):
            project_id, job_id = self.app.create_project({"source_dir": str(self.source), "project_name": "Clean"})
            deadline = time.monotonic() + 20
            job = self.app.job(job_id)
            while job["status"] not in {"done", "error"} and time.monotonic() < deadline:
                time.sleep(0.02)
                job = self.app.job(job_id)
        self.assertEqual(job["status"], "done", job.get("message"))
        summary = self.app._summary(project_id, self.app.project_root / project_id, include_tts_voices=False)
        self.assertEqual(summary["skipped_duplicate_count"], 0)
        self.assertEqual(summary["scan_warnings"], [])


if __name__ == "__main__":
    unittest.main()
