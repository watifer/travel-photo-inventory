from __future__ import annotations

import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from photo_inventory.candidates import FIELDS, _photo_id, run_candidates


class CandidateReportTests(unittest.TestCase):
    @staticmethod
    def _save(path: Path, *, exif: Image.Exif | None = None, color=(18, 74, 132)) -> None:
        image = Image.new("RGB", (32, 20), color=color)
        try:
            image.save(path, format="PNG", exif=exif)
        finally:
            image.close()

    @staticmethod
    def _rows(path: Path) -> list[dict[str, str]]:
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    @staticmethod
    def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    def test_streamed_sha_duplicate_groups_unique_stable_ids_and_offline_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "photos", base / "review"
            (source / "sub").mkdir(parents=True)
            exif = Image.Exif()
            exif[306] = "2024:03:04 05:06:07"
            gps = exif.get_ifd(34853)
            gps.update({1: "N", 2: (52, 30, 0), 3: "E", 4: (13, 24, 0)})
            self._save(source / "one.png", exif=exif)
            (source / "sub" / "copy.png").write_bytes((source / "one.png").read_bytes())
            original_bytes = {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.is_file()}

            csv_path, html_path = run_candidates(source, output)
            rows = self._rows(csv_path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["content_sha256"], rows[1]["content_sha256"])
            expected_hash = hashlib.sha256((source / "one.png").read_bytes()).hexdigest()
            self.assertEqual(rows[0]["content_sha256"], expected_hash)
            self.assertNotEqual(rows[0]["photo_id"], rows[1]["photo_id"])
            self.assertEqual({row["decision"] for row in rows}, {"undecided"})
            rows[0]["decision"], rows[0]["note"] = "keep", "first copy"
            rows[1]["decision"], rows[1]["note"] = "reject", "second copy"
            self._write_rows(csv_path, rows)
            run_candidates(source, output)
            repeated = self._rows(csv_path)
            self.assertEqual([row["photo_id"] for row in rows], [row["photo_id"] for row in repeated])
            self.assertEqual([(row["decision"], row["note"]) for row in repeated], [("keep", "first copy"), ("reject", "second copy")])
            self.assertEqual(_photo_id("folder/photo.png", expected_hash), _photo_id("folder/photo.png", expected_hash))
            self.assertNotEqual(_photo_id("a/photo.png", expected_hash), _photo_id("b/photo.png", expected_hash))
            thumbnail_path = output / "photo_candidates_thumbnails" / f"{rows[0]['photo_id']}.jpg"
            self.assertTrue(thumbnail_path.exists())
            with Image.open(thumbnail_path) as preview:
                self.assertEqual(dict(preview.getexif()), {})

            text = html_path.read_text(encoding="utf-8")
            self.assertIn("photo_candidates_thumbnails/", text)
            self.assertIn("2024:03:04 05:06:07", text)
            csv_text = csv_path.read_text(encoding="utf-8")
            self.assertNotIn("GPS", text)
            self.assertNotIn("52.5", text)
            self.assertNotIn("13.4", text)
            self.assertNotIn("GPS", csv_text)
            self.assertNotIn("52.5", csv_text)
            self.assertNotIn("13.4", csv_text)
            self.assertNotIn(str(source.resolve()), text)
            self.assertNotIn(str(source.resolve()), csv_text)
            self.assertNotIn("http://", text)
            self.assertNotIn("https://", text)
            self.assertNotIn("<script", text.lower())
            self.assertIn("src=\"photo_candidates_thumbnails/", text)
            self.assertEqual(original_bytes, {p.relative_to(source).as_posix(): p.read_bytes() for p in source.rglob("*") if p.is_file()})

    def test_rerun_preserves_decisions_notes_and_marks_missing_or_changed_entries_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "output"
            source.mkdir()
            self._save(source / "keep.png")
            self._save(source / "change.png", color=(220, 40, 60))
            csv_path, _ = run_candidates(source, output)
            initial = self._rows(csv_path)
            by_name = {row["file_name"]: row for row in initial}
            by_name["keep.png"]["decision"] = "keep"
            by_name["keep.png"]["note"] = "keep this note"
            by_name["change.png"]["decision"] = "reject"
            by_name["change.png"]["note"] = "manual reject only"
            self._write_rows(csv_path, initial)

            (source / "change.png").unlink()
            self._save(source / "change.png", color=(10, 200, 40))
            self._save(source / "new.png")
            run_candidates(source, output)
            updated = self._rows(csv_path)
            current = {row["file_name"]: row for row in updated if row["status"] != "stale"}
            stale = [row for row in updated if row["status"] == "stale"]
            self.assertEqual(current["keep.png"]["decision"], "keep")
            self.assertEqual(current["keep.png"]["note"], "keep this note")
            self.assertEqual(current["change.png"]["decision"], "undecided")
            self.assertEqual(current["new.png"]["decision"], "undecided")
            self.assertEqual(len(stale), 1)
            self.assertEqual(stale[0]["file_name"], "change.png")
            self.assertEqual(stale[0]["decision"], "reject")
            self.assertEqual(stale[0]["note"], "manual reject only")

            (source / "keep.png").rename(source / "renamed.png")
            run_candidates(source, output)
            changed_paths = self._rows(csv_path)
            self.assertTrue(any(row["relative_path"] == "keep.png" and row["status"] == "stale" for row in changed_paths))
            renamed = next(row for row in changed_paths if row["relative_path"] == "renamed.png")
            self.assertEqual(renamed["decision"], "undecided")

    def test_corrupt_or_invalid_csv_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            source.mkdir()
            self._save(source / "a.png")
            output.mkdir()
            csv_path = output / "photo_candidates.csv"
            for invalid in (
                b"not,a,valid,header\n1,2,3,4\n",
                ("photo_id,content_sha256,relative_path,file_name,date,decision,note,status\n"
                 "x,y,a,a,,delete,,current\n").encode(),
                b'photo_id,content_sha256,relative_path,file_name,date,decision,note,status\n"unterminated',
            ):
                csv_path.write_bytes(invalid)
                with self.assertRaises(ValueError):
                    run_candidates(source, output)
                self.assertEqual(csv_path.read_bytes(), invalid)

    def test_html_escapes_filename_and_output_is_outside_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            source.mkdir()
            self._save(source / "a&'photo.png")
            with self.assertRaisesRegex(ValueError, "poza folderem"):
                run_candidates(source, source / "inside")
            _, html_path = run_candidates(source, output)
            text = html_path.read_text(encoding="utf-8")
            self.assertIn("a&amp;&#x27;photo.png", text)
            self.assertNotIn("a&'photo.png", text)


if __name__ == "__main__":
    unittest.main()
