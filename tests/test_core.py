from __future__ import annotations

import builtins
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_inventory.core import parse_exif_datetime, parse_gps, run_inventory


class MetadataParserTests(unittest.TestCase):
    def test_exif_date_priority_and_explicit_timezone(self) -> None:
        result = parse_exif_datetime(
            {306: "2018:01:01 01:02:03"},
            {36867: "2024:05:06 07:08:09", 36881: "+02:00"},
        )
        self.assertEqual(result["value"], "2024:05:06 07:08:09")
        self.assertEqual(result["source"], "DateTimeOriginal")
        self.assertEqual(result["timezone"], "+02:00")
        self.assertEqual(result["timezone_source"], "OffsetTimeOriginal")

    def test_exif_date_does_not_infer_timezone_or_file_date(self) -> None:
        result = parse_exif_datetime({306: b"2020:12:31 23:59:58\x00"})
        self.assertEqual(result["value"], "2020:12:31 23:59:58")
        self.assertEqual(result["source"], "DateTime")
        self.assertIsNone(result["timezone"])
        self.assertEqual(result["timezone_source"], "brak")

    def test_missing_exif_date_is_explicit(self) -> None:
        result = parse_exif_datetime({}, {})
        self.assertEqual(result, {
            "value": None,
            "source": "brak",
            "timezone": None,
            "timezone_source": "brak",
        })

    def test_gps_dms_parses_signed_decimal_degrees(self) -> None:
        result = parse_gps({
            1: "S",
            2: ((10, 1), (30, 1), (30, 1)),
            3: "W",
            4: ((20, 1), (15, 1), (0, 1)),
        })
        self.assertEqual(result["status"], "obecne")
        self.assertAlmostEqual(result["latitude_decimal_degrees"], -10.5083333333)
        self.assertAlmostEqual(result["longitude_decimal_degrees"], -20.25)

    def test_missing_and_partial_gps_are_explicit(self) -> None:
        missing = parse_gps(None)
        self.assertEqual(missing["status"], "brak")
        self.assertIsNone(missing["latitude_decimal_degrees"])
        self.assertIsNone(missing["longitude_decimal_degrees"])

        partial = parse_gps({1: "N", 2: ((52, 1), (0, 1), (0, 1))})
        self.assertEqual(partial["status"], "częściowe")
        self.assertEqual(partial["latitude_decimal_degrees"], 52.0)
        self.assertIsNone(partial["longitude_decimal_degrees"])


class InventoryTests(unittest.TestCase):
    @staticmethod
    def _save_image(path: Path, image_format: str, size: tuple[int, int] = (24, 16), exif: Image.Exif | None = None) -> None:
        image = Image.new("RGB", size, color=(40, 90, 130))
        try:
            kwargs = {"format": image_format}
            if exif is not None:
                kwargs["exif"] = exif
            image.save(path, **kwargs)
        finally:
            image.close()

    def test_real_synthetic_jpeg_exif_and_display_orientation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            output = Path(temporary) / "reports"
            root.mkdir()
            exif = Image.Exif()
            exif[274] = 6
            exif_ifd = exif.get_ifd(34665)
            exif_ifd[36867] = "2025:07:08 09:10:11"
            exif_ifd[36881] = "+02:00"
            gps_ifd = exif.get_ifd(34853)
            gps_ifd.update({
                1: "N",
                2: (52, 30, 0),
                3: "E",
                4: (13, 24, 0),
            })
            self._save_image(root / "portrait.jpg", "JPEG", (40, 20), exif)

            report, _, _ = run_inventory(root, "test-trip", output)
            photo = report["photos"][0]
            self.assertEqual(photo["relative_path"], "portrait.jpg")
            self.assertEqual(photo["file_name"], "portrait.jpg")
            self.assertEqual(photo["extension"], ".jpg")
            self.assertEqual(photo["dimensions"]["stored_width_px"], 40)
            self.assertEqual(photo["dimensions"]["stored_height_px"], 20)
            self.assertEqual(photo["dimensions"]["width_px"], 20)
            self.assertEqual(photo["dimensions"]["height_px"], 40)
            self.assertEqual(photo["orientation"], "portrait")
            self.assertEqual(photo["exif_orientation"], 6)
            self.assertEqual(photo["exif_datetime"]["value"], "2025:07:08 09:10:11")
            self.assertEqual(photo["exif_datetime"]["source"], "DateTimeOriginal")
            self.assertEqual(photo["exif_datetime"]["timezone"], "+02:00")
            self.assertEqual(photo["exif_datetime"]["timezone_source"], "OffsetTimeOriginal")
            self.assertAlmostEqual(photo["gps"]["latitude_decimal_degrees"], 52.5)
            self.assertAlmostEqual(photo["gps"]["longitude_decimal_degrees"], 13.4)
            self.assertEqual(photo["gps"]["status"], "obecne")
            self.assertEqual(photo["read_status"], "ok")

    def test_missing_values_are_reported_and_not_guessed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            output = Path(temporary) / "reports"
            root.mkdir()
            self._save_image(root / "no-metadata.png", "PNG")

            report, _, _ = run_inventory(root, "missing-test", output)
            photo = report["photos"][0]
            self.assertEqual(photo["dimensions"]["status"], "obecne")
            self.assertEqual(photo["orientation"], "landscape")
            self.assertIsNone(photo["exif_datetime"]["value"])
            self.assertEqual(photo["exif_datetime"]["source"], "brak")
            self.assertEqual(photo["exif_datetime"]["timezone_source"], "brak")
            self.assertEqual(photo["gps"]["status"], "brak")
            self.assertIsNone(photo["gps"]["latitude_decimal_degrees"])
            self.assertIsNone(photo["gps"]["longitude_decimal_degrees"])
            self.assertEqual(photo["missing_metadata"], ["exif_datetime", "gps"])
            self.assertEqual(report["summary"]["missing_metadata"]["gps"], 1)

    def test_corrupt_image_is_reported_without_stopping_other_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            output = Path(temporary) / "reports"
            root.mkdir()
            (root / "broken.jpg").write_bytes(b"not a real jpeg")
            self._save_image(root / "valid.png", "PNG")

            report, _, html_path = run_inventory(root, "error-test", output)
            html_summary = html_path.read_text(encoding="utf-8")
            self.assertIn("Pliki ze znanych rozszerzeń", html_summary)
            self.assertIn("broken.jpg", html_summary)
            self.assertIn("Pliki wymagające uwagi", html_summary)
            self.assertEqual(report["summary"]["files_found"], 2)
            self.assertEqual(report["summary"]["files_read_ok"], 1)
            self.assertEqual(report["summary"]["files_with_errors"], 1)
            self.assertEqual(report["photos"][0]["relative_path"], "broken.jpg")
            self.assertEqual(report["photos"][0]["read_status"], "read_error")
            self.assertTrue(report["photos"][0]["read_error"])
            self.assertEqual(report["photos"][1]["relative_path"], "valid.png")
            self.assertEqual(report["photos"][1]["read_status"], "ok")

    def test_missing_optional_heif_does_not_block_other_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            output = Path(temporary) / "reports"
            root.mkdir()
            (root / "phone.heic").write_bytes(b"synthetic fixture")
            self._save_image(root / "photo.png", "PNG")

            real_import = builtins.__import__

            def fail_native_heif_import(name, globals=None, locals=None, fromlist=(), level=0):
                if name == "pillow_heif":
                    raise OSError("synthetic missing native DLL")
                return real_import(name, globals, locals, fromlist, level)

            with patch("builtins.__import__", side_effect=fail_native_heif_import):
                report, _, _ = run_inventory(root, "heif-test", output)

            self.assertEqual(report["summary"]["files_found"], 2)
            self.assertEqual(report["photos"][0]["read_status"], "optional_dependency_missing")
            self.assertIn("pillow-heif", report["photos"][0]["read_error"])
            self.assertIn("OSError", report["photos"][0]["read_error"])
            self.assertEqual(report["photos"][1]["read_status"], "ok")

    def test_repeated_run_is_deterministic_and_source_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            output = Path(temporary) / "reports"
            nested = root / "day-1"
            nested.mkdir(parents=True)
            self._save_image(nested / "b.png", "PNG", (11, 9))
            self._save_image(root / "a.jpg", "JPEG", (12, 8))
            source_snapshot = {
                item.relative_to(root).as_posix(): item.read_bytes()
                for item in sorted(root.rglob("*"))
                if item.is_file()
            }

            first_report, json_path, html_path = run_inventory(root, "repeat-test", output)
            first_json = json_path.read_bytes()
            first_html = html_path.read_bytes()
            second_report, second_json_path, second_html_path = run_inventory(root, "repeat-test", output)

            self.assertEqual(first_report, second_report)
            self.assertEqual(first_json, second_json_path.read_bytes())
            self.assertEqual(first_html, second_html_path.read_bytes())
            self.assertEqual(
                source_snapshot,
                {
                    item.relative_to(root).as_posix(): item.read_bytes()
                    for item in sorted(root.rglob("*"))
                    if item.is_file()
                },
            )
            self.assertEqual([p["relative_path"] for p in first_report["photos"]], ["a.jpg", "day-1/b.png"])
            with json_path.open(encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["trip_id"], "repeat-test")

    def test_output_inside_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            root.mkdir()
            nested_output = root / "reports"
            with self.assertRaisesRegex(ValueError, "poza folderem źródłowym"):
                run_inventory(root, "safety-test", nested_output)
            self.assertFalse(nested_output.exists())

    def test_link_or_junction_check_error_is_recorded_without_traversing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            output = Path(temporary) / "reports"
            blocked = root / "unreadable_meta"
            blocked.mkdir(parents=True)
            self._save_image(root / "ok.png", "PNG")
            self._save_image(blocked / "secret.png", "PNG")

            real_is_symlink = Path.is_symlink
            resolved_blocked = blocked.resolve()

            def fail_blocked(path_obj: Path) -> bool:
                if path_obj == resolved_blocked:
                    raise PermissionError(13, "lstat denied", str(path_obj))
                return real_is_symlink(path_obj)

            with patch.object(Path, "is_symlink", fail_blocked):
                report, _, html_path = run_inventory(root, "link-error-test", output)

            self.assertEqual([p["relative_path"] for p in report["photos"]], ["ok.png"])
            self.assertEqual(report["summary"]["directory_read_errors"], 1)
            self.assertEqual(report["scan_errors"][0]["relative_path"], "unreadable_meta")
            self.assertIn("sprawdzenie typu wpisu", report["scan_errors"][0]["error"])
            self.assertIn("PermissionError", report["scan_errors"][0]["error"])
            self.assertIn("unreadable_meta", html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
