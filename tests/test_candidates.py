from __future__ import annotations

import csv
import hashlib
import io
import re
import random
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_inventory import core
from photo_inventory.candidates import (
    CSV_SCHEMA_VERSION,
    FIELDS,
    REQUIRED_FIELDS,
    _cosine,
    _csv_escape_cell,
    _csv_unescape_cell,
    _is_formula_like,
    _photo_id,
    run_candidates,
)
from photo_inventory.cli import main as cli_main


class CandidateReportTests(unittest.TestCase):
    def test_embedding_preselection_avoids_cross_episode_visual_duplicates(self) -> None:
        from photo_inventory.candidates import select_vision_candidates

        with tempfile.TemporaryDirectory() as temporary:
            previews = Path(temporary)
            ids = ["a" * 12, "b" * 12, "c" * 12]
            for index, photo_id in enumerate(ids):
                self._save(previews / f"{photo_id}.jpg", color=(20 + index * 50, 70, 120))
            photos = [{"photo_id": photo_id, "relative_path": f"{index}.jpg"} for index, photo_id in enumerate(ids)]
            moments = {"episodes": [
                {"moment_id": f"m{index}", "photo_ids": [photo_id], "bursts": [{"burst_id": f"b{index}", "photo_ids": [photo_id]}]}
                for index, photo_id in enumerate(ids)
            ]}
            selected = select_vision_candidates(
                photos, moments, max_photos=2, preview_root=previews,
                embeddings={ids[0]: [1.0, 0.0], ids[1]: [1.0, 0.0], ids[2]: [0.0, 1.0]},
            )
            selected_ids = {photo["photo_id"] for photo in selected}
            self.assertEqual(len(selected), 2)
            self.assertIn(ids[2], selected_ids)
            self.assertFalse({ids[0], ids[1]} <= selected_ids)

    def test_incremental_mmr_matches_reference_with_deduplication_and_episode_balance(self) -> None:
        from photo_inventory.candidates import select_vision_candidates

        rng = random.Random(4917)
        photos = [{"photo_id": f"{index + 1:012x}", "relative_path": f"{index}.jpg"} for index in range(28)]
        episodes = []
        embeddings = {}
        for episode_index in range(4):
            ids = [photo["photo_id"] for photo in photos[episode_index * 7:(episode_index + 1) * 7]]
            episodes.append({
                "moment_id": f"episode-{episode_index}",
                "photo_ids": ids,
                "bursts": [{"burst_id": f"burst-{episode_index}", "photo_ids": ids[:2]}],
            })
            for offset, photo_id in enumerate(ids):
                if offset == 1:
                    embeddings[photo_id] = list(embeddings[ids[0]])
                else:
                    embeddings[photo_id] = [rng.uniform(-1, 1) for _ in range(32)]
        moments = {"episodes": episodes}
        tech_scores = {photo["photo_id"]: (index * 13 % 31) / 31 for index, photo in enumerate(photos)}
        preview_root = Path("unused-preview-root")

        def old_select() -> list[str]:
            by_id = {photo["photo_id"]: photo for photo in photos}
            episode_for = {}
            for episode in episodes:
                for photo_id in episode["photo_ids"]:
                    if photo_id in by_id:
                        episode_for.setdefault(photo_id, episode["moment_id"])
            for photo in photos:
                episode_for.setdefault(photo["photo_id"], f"unassigned:{photo['photo_id']}")
            technical = dict(tech_scores)
            low, high = min(technical.values()), max(technical.values())
            tech_norm = {photo_id: (score - low) / (high - low) for photo_id, score in technical.items()}
            pending = list(photos)
            chosen = []
            selected_vectors = []
            while pending and len(chosen) < 18:
                unique, duplicates = [], []
                for order, candidate in enumerate(pending):
                    photo_id = candidate["photo_id"]
                    vector = embeddings.get(photo_id)
                    similarity = max((_cosine(vector, selected) for selected in selected_vectors if vector is not None), default=-1.0)
                    if vector is not None and similarity >= 0.94:
                        duplicates.append(candidate)
                        continue
                    novelty = max(0.0, min(1.0, 1.0 - similarity)) if similarity >= 0 else 0.5
                    episode_count = sum(1 for item in chosen if episode_for[item["photo_id"]] == episode_for[photo_id])
                    score = 0.38 * tech_norm[photo_id] + 0.62 * novelty + 0.12 / (episode_count + 1)
                    unique.append((score, -order, candidate))
                if unique:
                    _score, _order, best = max(unique, key=lambda item: (item[0], item[1]))
                elif duplicates:
                    best = duplicates[0]
                else:
                    break
                pending.remove(best)
                chosen.append(best)
                vector = embeddings.get(best["photo_id"])
                if vector is not None:
                    selected_vectors.append(vector)
            return [photo["photo_id"] for photo in chosen]

        with patch("photo_inventory.candidates._technical_photo_score", side_effect=lambda path: tech_scores[path.stem]):
            expected = old_select()
            actual = select_vision_candidates(
                photos, moments, max_photos=18, preview_root=preview_root,
                embeddings=embeddings, duplicate_threshold=0.94,
            )
            self.assertEqual([photo["photo_id"] for photo in actual], expected)
            # Exercise the no-NumPy path too; it must make exactly the same choices.
            with patch.dict(sys.modules, {"numpy": None}):
                fallback = select_vision_candidates(
                    photos, moments, max_photos=18, preview_root=preview_root,
                    embeddings=embeddings, duplicate_threshold=0.94,
                )
            self.assertEqual([photo["photo_id"] for photo in fallback], expected)
        chosen_ids = {photo["photo_id"] for photo in actual}
        for episode in episodes:
            self.assertGreaterEqual(sum(photo_id in chosen_ids for photo_id in episode["photo_ids"]), 2)
        for episode in episodes:
            first, duplicate = episode["photo_ids"][:2]
            self.assertFalse(first in chosen_ids and duplicate in chosen_ids)

    def test_incremental_mmr_scales_to_350_vectors(self) -> None:
        from photo_inventory.candidates import select_vision_candidates

        rng = random.Random(89)
        photos = [{"photo_id": f"{index + 1:012x}", "relative_path": f"{index}.jpg"} for index in range(350)]
        embeddings = {photo["photo_id"]: [rng.uniform(-1, 1) for _ in range(256)] for photo in photos}
        moments = {"episodes": [{
            "moment_id": f"episode-{index // 35}",
            "photo_ids": [photo["photo_id"] for photo in photos[index:index + 35]],
            "bursts": [],
        } for index in range(0, len(photos), 35)]}
        with patch("photo_inventory.candidates._technical_photo_score", return_value=0.5):
            started = time.perf_counter()
            selected = select_vision_candidates(
                photos, moments, max_photos=150, preview_root=Path("unused-preview-root"),
                embeddings=embeddings, duplicate_threshold=0.9999,
            )
            elapsed = time.perf_counter() - started
            with patch.dict(sys.modules, {"numpy": None}):
                fallback_started = time.perf_counter()
                fallback = select_vision_candidates(
                    photos, moments, max_photos=150, preview_root=Path("unused-preview-root"),
                    embeddings=embeddings, duplicate_threshold=0.9999,
                )
                fallback_elapsed = time.perf_counter() - fallback_started
        self.assertEqual(len(selected), 150)
        self.assertEqual([photo["photo_id"] for photo in fallback], [photo["photo_id"] for photo in selected])
        self.assertLess(elapsed, 2.0, f"MMR took {elapsed:.3f}s for 350 vectors")
        self.assertLess(fallback_elapsed, 2.0, f"Python fallback took {fallback_elapsed:.3f}s for 350 vectors")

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

    def test_directory_listing_error_aborts_and_preserves_existing_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            source.mkdir()
            self._save(source / "ok.png")
            csv_path, html_path = run_candidates(source, output)
            rows = self._rows(csv_path)
            rows[0]["decision"] = "keep"
            rows[0]["note"] = "ważna ręczna decyzja"
            self._write_rows(csv_path, rows)
            run_candidates(source, output)
            saved_csv = csv_path.read_bytes()
            saved_html = html_path.read_bytes()

            def partial_discover(root: Path, scan_errors: list[dict[str, str]]) -> list[Path]:
                scan_errors.append({
                    "relative_path": "restricted",
                    "error": "listowanie katalogu: PermissionError: access denied",
                })
                return [root / "ok.png"]

            with patch("photo_inventory.core._discover_images", side_effect=partial_discover):
                with self.assertRaisesRegex(OSError, r"niekompletnego skanowania.*restricted.*PermissionError"):
                    run_candidates(source, output)

            self.assertEqual(csv_path.read_bytes(), saved_csv)
            self.assertEqual(html_path.read_bytes(), saved_html)

            fresh_output = base / "fresh_out"

            def walk_with_error(top, topdown=True, onerror=None, followlinks=False):
                if onerror is not None:
                    onerror(PermissionError(13, "access denied", str(Path(top) / "locked")))
                yield (str(top), [], ["ok.png"])

            stderr = io.StringIO()
            with patch("photo_inventory.core.os.walk", side_effect=walk_with_error), redirect_stderr(stderr):
                exit_code = cli_main([
                    "candidates",
                    "--source", str(source),
                    "--output", str(fresh_output),
                    "--name", "trip-review",
                ])

            self.assertEqual(exit_code, 2)
            self.assertIn("locked", stderr.getvalue())
            self.assertIn("niekompletnego skanowania", stderr.getvalue())
            self.assertFalse(fresh_output.exists())

    def test_symlink_and_junction_check_errors_fail_closed_and_preserve_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            uncertain_dir = source / "uncertain_dir"
            uncertain_dir.mkdir(parents=True)
            self._save(source / "ok.png")
            self._save(uncertain_dir / "hidden.png", color=(90, 120, 40))
            self._save(source / "uncertain_file.png", color=(180, 50, 90))

            csv_path, html_path = run_candidates(source, output)
            rows = self._rows(csv_path)
            for row in rows:
                if row["relative_path"] == "ok.png":
                    row["decision"] = "keep"
                    row["note"] = "nie nadpisuj"
            self._write_rows(csv_path, rows)
            run_candidates(source, output)
            saved_csv = csv_path.read_bytes()
            saved_html = html_path.read_bytes()

            real_is_symlink = Path.is_symlink
            resolved_dir = uncertain_dir.resolve()
            resolved_file = (source / "uncertain_file.png").resolve()

            def fail_dir_symlink(path_obj: Path) -> bool:
                if path_obj == resolved_dir:
                    raise PermissionError(13, "lstat denied", str(path_obj))
                return real_is_symlink(path_obj)

            with patch.object(Path, "is_symlink", fail_dir_symlink):
                scan_errors: list[dict[str, str]] = []
                discovered = core._discover_images(source.resolve(), scan_errors)
                self.assertNotIn(resolved_dir / "hidden.png", discovered)
                self.assertEqual(len(scan_errors), 1)
                self.assertEqual(scan_errors[0]["relative_path"], "uncertain_dir")
                self.assertIn("sprawdzenie typu wpisu", scan_errors[0]["error"])
                self.assertIn("PermissionError", scan_errors[0]["error"])

                with self.assertRaisesRegex(OSError, r"niekompletnego skanowania.*uncertain_dir.*PermissionError"):
                    run_candidates(source, output)

            self.assertEqual(csv_path.read_bytes(), saved_csv)
            self.assertEqual(html_path.read_bytes(), saved_html)

            def fail_file_symlink(path_obj: Path) -> bool:
                if path_obj == resolved_file:
                    raise OSError(5, "input/output error", str(path_obj))
                return real_is_symlink(path_obj)

            with patch.object(Path, "is_symlink", fail_file_symlink):
                scan_errors = []
                discovered = core._discover_images(source.resolve(), scan_errors)
                self.assertNotIn(resolved_file, discovered)
                self.assertEqual(len(scan_errors), 1)
                self.assertEqual(scan_errors[0]["relative_path"], "uncertain_file.png")
                self.assertIn("sprawdzenie typu wpisu", scan_errors[0]["error"])

                with self.assertRaisesRegex(OSError, r"niekompletnego skanowania.*uncertain_file\.png.*OSError"):
                    run_candidates(source, output)

            self.assertEqual(csv_path.read_bytes(), saved_csv)
            self.assertEqual(html_path.read_bytes(), saved_html)

            def fail_dir_junction(path_obj: Path) -> bool:
                if path_obj == resolved_dir:
                    raise PermissionError(13, "junction check denied", str(path_obj))
                return False

            stderr = io.StringIO()
            with patch.object(type(source), "is_junction", fail_dir_junction, create=True), redirect_stderr(stderr):
                scan_errors = []
                discovered = core._discover_images(source.resolve(), scan_errors)
                self.assertNotIn(resolved_dir / "hidden.png", discovered)
                self.assertEqual(len(scan_errors), 1)
                self.assertEqual(scan_errors[0]["relative_path"], "uncertain_dir")

                exit_code = cli_main([
                    "candidates",
                    "--source", str(source),
                    "--output", str(output),
                ])

            self.assertEqual(exit_code, 2)
            self.assertIn("uncertain_dir", stderr.getvalue())
            self.assertIn("sprawdzenie typu wpisu", stderr.getvalue())
            self.assertEqual(csv_path.read_bytes(), saved_csv)
            self.assertEqual(html_path.read_bytes(), saved_html)

    def test_output_inside_git_repo_is_rejected_for_custom_name(self) -> None:
        actual_repo = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source"
            source.mkdir()
            self._save(source / "sample.png")

            repo_with_dir = base / "synthetic-repo"
            (repo_with_dir / ".git").mkdir(parents=True)
            worktree_repo = base / "worktree-repo"
            worktree_repo.mkdir()
            (worktree_repo / ".git").write_text("gitdir: /example/path\n", encoding="utf-8")

            actual_nested = actual_repo / "_should_not_be_created_trip_review"
            self.assertFalse(actual_nested.exists())
            self.assertFalse((actual_repo / "trip-review.csv").exists())
            self.assertFalse((actual_repo / "trip-review.html").exists())

            blocked_outputs = (
                actual_repo,
                actual_nested,
                repo_with_dir,
                repo_with_dir / "review-output",
                repo_with_dir / "reports",
                worktree_repo / "out",
            )
            for target in blocked_outputs:
                with self.assertRaisesRegex(ValueError, "poza repozytorium Git"):
                    run_candidates(source, target, report_name="trip-review")

            self.assertFalse(actual_nested.exists())
            self.assertFalse((actual_repo / "trip-review.csv").exists())
            self.assertFalse((actual_repo / "trip-review.html").exists())
            self.assertFalse((actual_repo / "trip-review_thumbnails").exists())
            self.assertFalse((repo_with_dir / "review-output").exists())
            self.assertFalse((repo_with_dir / "trip-review.csv").exists())
            self.assertFalse((worktree_repo / "out").exists())

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = cli_main([
                    "candidates",
                    "--source", str(source),
                    "--output", str(repo_with_dir / "cli-out"),
                    "--name", "trip-review",
                ])
            self.assertEqual(code, 2)
            self.assertIn("repozytorium Git", stderr.getvalue())
            self.assertFalse((repo_with_dir / "cli-out").exists())

            safe_output = base / "outside-reports"
            csv_path, html_path = run_candidates(source, safe_output, report_name="trip-review")
            self.assertEqual(csv_path.name, "trip-review.csv")
            self.assertEqual(html_path.name, "trip-review.html")
            self.assertTrue(csv_path.exists())
            self.assertTrue(html_path.exists())
            self.assertTrue((safe_output / "trip-review_thumbnails").is_dir())

    def test_symlink_output_and_thumbnails_inside_git_repo_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source"
            source.mkdir()
            self._save(source / "sample.png")

            repo = base / "repo"
            (repo / ".git").mkdir(parents=True)
            outside = base / "outside"
            outside.mkdir()

            link_to_repo = base / "link-to-repo"
            link_inside_repo = repo / "link-to-outside"
            thumb_link_out = base / "out-with-thumb-link"
            thumb_link_out.mkdir()
            repo_thumbs = repo / "thumbs"
            repo_thumbs.mkdir()
            broken_thumb_out = base / "out-with-broken-thumb-link"
            broken_thumb_out.mkdir()
            try:
                link_to_repo.symlink_to(repo, target_is_directory=True)
                link_inside_repo.symlink_to(outside, target_is_directory=True)
                (thumb_link_out / "trip-review_thumbnails").symlink_to(repo_thumbs, target_is_directory=True)
                (broken_thumb_out / "trip-review_thumbnails").symlink_to(repo / "missing-thumbs", target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Tworzenie symlinków katalogowych nie jest dostępne w tym środowisku.")

            for target in (link_to_repo, link_to_repo / "nested-new", link_inside_repo):
                with self.assertRaisesRegex(ValueError, "poza repozytorium Git"):
                    run_candidates(source, target, report_name="trip-review")
            self.assertFalse((repo / "nested-new").exists())
            self.assertFalse((outside / "trip-review.csv").exists())

            for target in (thumb_link_out, broken_thumb_out):
                with self.assertRaisesRegex(ValueError, "Katalog miniatur.*poza repozytorium Git"):
                    run_candidates(source, target, report_name="trip-review")
            self.assertEqual(list(repo_thumbs.iterdir()), [])
            self.assertFalse((thumb_link_out / "trip-review.csv").exists())

    def test_resolved_path_inside_git_repo_is_rejected_without_symlink_privilege(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source"
            source.mkdir()
            self._save(source / "sample.png")
            repo = base / "repo"
            (repo / ".git").mkdir(parents=True)
            alias_output = base / "alias-output"

            real_resolve = Path.resolve

            def fake_resolve(path_obj: Path, strict: bool = False) -> Path:
                if path_obj == alias_output:
                    return real_resolve(repo / "resolved-target", strict=False)
                return real_resolve(path_obj, strict=strict)

            with patch.object(Path, "resolve", fake_resolve):
                with self.assertRaisesRegex(ValueError, "poza repozytorium Git"):
                    run_candidates(source, alias_output, report_name="trip-review")
            self.assertFalse((repo / "resolved-target").exists())
            self.assertFalse(alias_output.exists())

    def test_exact_duplicates_are_flagged_and_grouped_without_auto_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            (source / "sub").mkdir(parents=True)
            self._save(source / "dup_a.png", color=(25, 80, 140))
            (source / "sub" / "dup_b.png").write_bytes((source / "dup_a.png").read_bytes())
            self._save(source / "unique.png", color=(210, 60, 30))

            csv_path, html_path = run_candidates(source, output)
            rows = self._rows(csv_path)
            by_rel = {row["relative_path"]: row for row in rows}
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({row["photo_id"] for row in rows}), 3)
            self.assertEqual({row["decision"] for row in rows}, {"undecided"})

            group_a = by_rel["dup_a.png"]["duplicate_group"]
            group_b = by_rel["sub/dup_b.png"]["duplicate_group"]
            self.assertTrue(group_a.startswith("dup-"))
            self.assertEqual(group_a, group_b)
            self.assertEqual(by_rel["unique.png"]["duplicate_group"], "")

            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("Dokładne duplikaty (identyczny SHA-256)", html_text)
            self.assertIn(f'id="group-{group_a}"', html_text)
            self.assertIn("2 kopie", html_text)

            articles = {
                match.group(1): match.group(0)
                for match in re.finditer(r'<article\b[^>]*\bid="([^"]+)"[^>]*>.*?</article>', html_text, re.DOTALL)
            }
            for rel in ("dup_a.png", "sub/dup_b.png"):
                card = articles[by_rel[rel]["photo_id"]]
                self.assertIn("is-duplicate", card)
                self.assertIn(f'data-duplicate-group="{group_a}"', card)
                self.assertIn("Dokładny duplikat", card)

            unique_card = articles[by_rel["unique.png"]["photo_id"]]
            self.assertNotIn("is-duplicate", unique_card)
            self.assertNotIn("data-duplicate-group", unique_card)
            self.assertNotIn("Dokładny duplikat", unique_card)

            # Set independent manual decisions, then rename unique.png and delete one duplicate copy.
            by_rel["dup_a.png"]["decision"] = "keep"
            by_rel["sub/dup_b.png"]["decision"] = "reject"
            self._write_rows(csv_path, rows)
            (source / "unique.png").rename(source / "unique_renamed.png")
            (source / "sub" / "dup_b.png").unlink()

            run_candidates(source, output)
            updated = {row["relative_path"]: row for row in self._rows(csv_path)}
            self.assertEqual(updated["dup_a.png"]["duplicate_group"], "")
            self.assertEqual(updated["dup_a.png"]["decision"], "keep")
            self.assertEqual(updated["sub/dup_b.png"]["status"], "stale")
            self.assertEqual(updated["sub/dup_b.png"]["duplicate_group"], "")
            self.assertEqual(updated["sub/dup_b.png"]["decision"], "reject")
            # Stale old path of a renamed unique photo must not mark the sole active file as duplicate.
            self.assertEqual(updated["unique.png"]["status"], "stale")
            self.assertEqual(updated["unique.png"]["duplicate_group"], "")
            self.assertEqual(updated["unique_renamed.png"]["duplicate_group"], "")

            updated_html = html_path.read_text(encoding="utf-8")
            self.assertNotIn('<section class="duplicates"', updated_html)
            self.assertIn("Dokładne duplikaty: brak", updated_html)

    def test_legacy_eight_column_csv_without_duplicate_group_still_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            source.mkdir()
            output.mkdir()
            self._save(source / "photo.png")
            digest = hashlib.sha256((source / "photo.png").read_bytes()).hexdigest()
            pid = _photo_id("photo.png", digest)
            csv_path = output / "photo_candidates.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=REQUIRED_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerow({
                    "photo_id": pid,
                    "content_sha256": digest,
                    "relative_path": "photo.png",
                    "file_name": "photo.png",
                    "date": "",
                    "decision": "keep",
                    "note": "legacy note",
                    "status": "current",
                })

            run_candidates(source, output)
            rows = self._rows(csv_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["decision"], "keep")
            self.assertEqual(rows[0]["note"], "legacy note")
            self.assertEqual(rows[0]["duplicate_group"], "")
            self.assertEqual(rows[0]["schema_version"], CSV_SCHEMA_VERSION)

    def test_legacy_csv_preserves_literal_leading_apostrophe_before_formula(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            source.mkdir()
            output.mkdir()
            self._save(source / "quoted.png", color=(10, 40, 80))
            self._save(source / "raw_formula.png", color=(80, 40, 10))
            self._save(source / "plain_quote.png", color=(40, 80, 10))

            ids: dict[str, tuple[str, str]] = {}
            for name in ("quoted.png", "raw_formula.png", "plain_quote.png"):
                digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
                ids[name] = (_photo_id(name, digest), digest)
            stale_id = _photo_id("'=old.png", "0" * 64)

            csv_path = output / "photo_candidates.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=REQUIRED_FIELDS, lineterminator="\n")
                writer.writeheader()
                writer.writerows([
                    {
                        "photo_id": ids["quoted.png"][0],
                        "content_sha256": ids["quoted.png"][1],
                        "relative_path": "quoted.png",
                        "file_name": "quoted.png",
                        "date": "",
                        "decision": "keep",
                        "note": "'=tekst",
                        "status": "current",
                    },
                    {
                        "photo_id": ids["raw_formula.png"][0],
                        "content_sha256": ids["raw_formula.png"][1],
                        "relative_path": "raw_formula.png",
                        "file_name": "raw_formula.png",
                        "date": "",
                        "decision": "reject",
                        "note": "=SUM(A1:A2)",
                        "status": "current",
                    },
                    {
                        "photo_id": ids["plain_quote.png"][0],
                        "content_sha256": ids["plain_quote.png"][1],
                        "relative_path": "plain_quote.png",
                        "file_name": "plain_quote.png",
                        "date": "",
                        "decision": "keep",
                        "note": "'hello",
                        "status": "current",
                    },
                    {
                        "photo_id": stale_id,
                        "content_sha256": "0" * 64,
                        "relative_path": "'=old.png",
                        "file_name": "'=old.png",
                        "date": "'=2024",
                        "decision": "keep",
                        "note": "''=podwojny",
                        "status": "current",
                    },
                ])

            _, html_path = run_candidates(source, output)
            migrated_csv_bytes = csv_path.read_bytes()
            migrated_html_bytes = html_path.read_bytes()
            rows = self._rows(csv_path)
            by_id = {row["photo_id"]: row for row in rows}

            for row in rows:
                self.assertEqual(row["schema_version"], CSV_SCHEMA_VERSION)
                for field, value in row.items():
                    self.assertFalse(_is_formula_like(value), f"Niebezpieczna komórka {field}={value!r}")

            # Literal '=tekst from legacy 8-column CSV must NOT lose its leading apostrophe.
            self.assertEqual(by_id[ids["quoted.png"][0]]["note"], "''=tekst")
            self.assertEqual(_csv_unescape_cell(by_id[ids["quoted.png"][0]]["note"]), "'=tekst")
            self.assertEqual(by_id[ids["raw_formula.png"][0]]["note"], "'=SUM(A1:A2)")
            self.assertEqual(_csv_unescape_cell(by_id[ids["raw_formula.png"][0]]["note"]), "=SUM(A1:A2)")
            self.assertEqual(by_id[ids["plain_quote.png"][0]]["note"], "'hello")
            self.assertEqual(_csv_unescape_cell(by_id[ids["plain_quote.png"][0]]["note"]), "'hello")

            stale = by_id[stale_id]
            self.assertEqual(stale["status"], "stale")
            self.assertEqual(stale["relative_path"], "''=old.png")
            self.assertEqual(stale["file_name"], "''=old.png")
            self.assertEqual(stale["date"], "''=2024")
            self.assertEqual(stale["note"], "'''=podwojny")
            self.assertEqual(_csv_unescape_cell(stale["note"]), "''=podwojny")

            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn('<p class="note">&#x27;=tekst</p>', html_text)
            self.assertIn('<p class="note">=SUM(A1:A2)</p>', html_text)
            self.assertIn('<p class="note">&#x27;hello</p>', html_text)
            self.assertIn('<h2>&#x27;=old.png</h2>', html_text)
            self.assertIn('<p class="note">&#x27;&#x27;=podwojny</p>', html_text)

            # Subsequent refresh of the migrated candidates-v2 CSV must be idempotent.
            run_candidates(source, output)
            self.assertEqual(csv_path.read_bytes(), migrated_csv_bytes)
            self.assertEqual(html_path.read_bytes(), migrated_html_bytes)

    def test_ambiguous_or_unsupported_csv_schema_version_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            source.mkdir()
            self._save(source / "a.png")
            csv_path, html_path = run_candidates(source, output)
            rows = self._rows(csv_path)
            rows[0]["decision"] = "keep"
            rows[0]["note"] = "zachowaj decyzję"
            self._write_rows(csv_path, rows)
            run_candidates(source, output)
            saved_html = html_path.read_bytes()
            pid = rows[0]["photo_id"]
            digest = rows[0]["content_sha256"]

            invalid_cases = (
                (
                    "legacy_with_extra_column",
                    "nieobsługiwane dodatkowe kolumny",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,extra_col\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,x\n"
                    ).encode("utf-8"),
                ),
                (
                    "legacy_with_trailing_empty_column",
                    "nieobsługiwane dodatkowe kolumny",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,\n"
                    ).encode("utf-8"),
                ),
                (
                    "v2_missing_duplicate_group",
                    "niekompletny schemat CSV",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,schema_version\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,{CSV_SCHEMA_VERSION}\n"
                    ).encode("utf-8"),
                ),
                (
                    "duplicate_group_without_schema_version",
                    "niekompletny schemat CSV",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,duplicate_group\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,\n"
                    ).encode("utf-8"),
                ),
                (
                    "v2_with_extra_column",
                    "nieobsługiwane dodatkowe kolumny",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,duplicate_group,schema_version,unknown\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,,{CSV_SCHEMA_VERSION},extra\n"
                    ).encode("utf-8"),
                ),
                (
                    "duplicate_header_column",
                    "zduplikowane kolumny",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,note\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,dup\n"
                    ).encode("utf-8"),
                ),
                (
                    "missing_required_column",
                    "brak wymaganych kolumn",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,status,duplicate_group,schema_version\n"
                        f"{pid},{digest},a.png,a.png,,keep,current,,{CSV_SCHEMA_VERSION}\n"
                    ).encode("utf-8"),
                ),
                (
                    "empty_file",
                    "brak nagłówka CSV",
                    b"",
                ),
                (
                    "empty_schema_version",
                    "nieobsługiwana wersja formatu CSV",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,duplicate_group,schema_version\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,,\n"
                    ).encode("utf-8"),
                ),
                (
                    "unsupported_schema_version",
                    "nieobsługiwana wersja formatu CSV",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,duplicate_group,schema_version\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,,candidates-v99\n"
                    ).encode("utf-8"),
                ),
                (
                    "formula_schema_version",
                    "nieobsługiwana wersja formatu CSV",
                    (
                        "photo_id,content_sha256,relative_path,file_name,date,decision,note,status,duplicate_group,schema_version\n"
                        f"{pid},{digest},a.png,a.png,,keep,'=tekst,current,,=1+1\n"
                    ).encode("utf-8"),
                ),
            )
            for label, expected_msg, payload in invalid_cases:
                with self.subTest(case=label):
                    csv_path.write_bytes(payload)
                    with self.assertRaisesRegex(ValueError, expected_msg):
                        run_candidates(source, output)
                    self.assertEqual(csv_path.read_bytes(), payload)
                    self.assertEqual(html_path.read_bytes(), saved_html)

            # Reordered valid candidates-v2 columns preserve decisions and notes cleanly.
            reordered_v2_fields = tuple(reversed(FIELDS))
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=reordered_v2_fields, lineterminator="\n")
                writer.writeheader()
                writer.writerow({
                    "photo_id": pid,
                    "content_sha256": digest,
                    "relative_path": "a.png",
                    "file_name": "a.png",
                    "date": "",
                    "decision": "keep",
                    "note": "''=zachowana",
                    "status": "current",
                    "duplicate_group": "",
                    "schema_version": CSV_SCHEMA_VERSION,
                })
            run_candidates(source, output)
            reloaded = self._rows(csv_path)
            self.assertEqual(reloaded[0]["decision"], "keep")
            self.assertEqual(reloaded[0]["note"], "''=zachowana")
            self.assertEqual(_csv_unescape_cell(reloaded[0]["note"]), "'=zachowana")
            self.assertEqual(reloaded[0]["schema_version"], CSV_SCHEMA_VERSION)

            # Reordered valid legacy 8-column CSV preserves literal '=tekst without losing apostrophe.
            reordered_legacy_fields = tuple(reversed(REQUIRED_FIELDS))
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=reordered_legacy_fields, lineterminator="\n")
                writer.writeheader()
                writer.writerow({
                    "photo_id": pid,
                    "content_sha256": digest,
                    "relative_path": "a.png",
                    "file_name": "a.png",
                    "date": "",
                    "decision": "reject",
                    "note": "'=tekst",
                    "status": "current",
                })
            run_candidates(source, output)
            migrated = self._rows(csv_path)
            self.assertEqual(migrated[0]["decision"], "reject")
            self.assertEqual(migrated[0]["note"], "''=tekst")
            self.assertEqual(_csv_unescape_cell(migrated[0]["note"]), "'=tekst")
            self.assertIn('<p class="note">&#x27;=tekst</p>', html_path.read_text(encoding="utf-8"))

    def test_csv_formula_neutralization_and_lossless_round_trip(self) -> None:
        samples = (
            "",
            "   ",
            "normal",
            "'hello",
            "'''",
            "\nplain",
            "\u00a0plain",
            "\tplain",
            "\rplain",
            "=SUM(A1:A2)",
            "+1+1",
            "-1-1",
            "@cmd",
            "\t=1+1",
            "\r=1+1",
            "  =1+1",
            "\n+2",
            "\v=1+1",
            "\f+2",
            "\u00a0-3",
            "\u2003@cmd",
            "\u3000=fullwidth",
            "'=literal",
            "''=literal",
            "'+literal",
            "' =spaced",
            "'\u00a0=nbsp-literal",
            "\u200b=zwsp",
        )
        for sample in samples:
            escaped = _csv_escape_cell(sample)
            self.assertFalse(_is_formula_like(escaped), f"Nie zneutralizowano: {sample!r} -> {escaped!r}")
            self.assertEqual(_csv_unescape_cell(escaped), sample)

        # Verify Unicode whitespace (str.isspace()) vs non-whitespace matches README.
        for ws_formula in ("\v=1", "\f+2", "\u00a0-3", "\u2003@4", "\u3000=5"):
            self.assertTrue(_is_formula_like(ws_formula), ws_formula)
            self.assertEqual(_csv_escape_cell(ws_formula), "'" + ws_formula)
        self.assertFalse(_is_formula_like("\u200b=zwsp"))
        self.assertEqual(_csv_escape_cell("\u200b=zwsp"), "\u200b=zwsp")

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, output = base / "source", base / "out"
            (source / "=folder").mkdir(parents=True)

            bad_exif = Image.Exif()
            bad_exif[306] = '=HYPERLINK("x","y")'
            specs = [
                ("=eq.png", (10, 20, 30), bad_exif),
                ("+plus.png", (40, 50, 60), None),
                ("-minus.png", (70, 80, 90), None),
                ("@at.png", (100, 110, 120), None),
                ("=folder/normal.png", (130, 140, 150), None),
                ("'=quoted.png", (160, 170, 180), None),
                ("unicode_ws.png", (190, 200, 210), None),
                ("ctrl_ws.png", (215, 225, 235), None),
            ]
            expected_ids: dict[str, str] = {}
            for rel, color, exif in specs:
                target = source / rel
                self._save(target, color=color, exif=exif)
                expected_ids[rel] = _photo_id(rel, hashlib.sha256(target.read_bytes()).hexdigest())

            csv_path, html_path = run_candidates(source, output)
            raw_rows = self._rows(csv_path)
            by_id = {row["photo_id"]: row for row in raw_rows}
            self.assertEqual(set(by_id.keys()), set(expected_ids.values()))

            for row in raw_rows:
                for field, value in row.items():
                    self.assertFalse(_is_formula_like(value), f"Niebezpieczna komórka {field}={value!r}")

            self.assertEqual(by_id[expected_ids["=eq.png"]]["file_name"], "'=eq.png")
            self.assertEqual(by_id[expected_ids["=eq.png"]]["relative_path"], "'=eq.png")
            self.assertEqual(by_id[expected_ids["=eq.png"]]["date"], '\'=HYPERLINK("x","y")')
            self.assertEqual(by_id[expected_ids["+plus.png"]]["file_name"], "'+plus.png")
            self.assertEqual(by_id[expected_ids["-minus.png"]]["file_name"], "'-minus.png")
            self.assertEqual(by_id[expected_ids["@at.png"]]["file_name"], "'@at.png")
            self.assertEqual(by_id[expected_ids["=folder/normal.png"]]["relative_path"], "'=folder/normal.png")
            self.assertEqual(by_id[expected_ids["=folder/normal.png"]]["file_name"], "normal.png")
            self.assertEqual(by_id[expected_ids["'=quoted.png"]]["file_name"], "''=quoted.png")

            notes_by_rel = {
                "=eq.png": ("keep", "=SUM(A1:A2)"),
                "+plus.png": ("keep", "+48 123"),
                "-minus.png": ("reject", "-do usunięcia z selekcji"),
                "@at.png": ("undecided", "@miejsce"),
                "=folder/normal.png": ("keep", "\t=tab"),
                "'=quoted.png": ("keep", "  =spaced"),
                "unicode_ws.png": ("keep", "\u00a0\u3000=nbsp"),
                "ctrl_ws.png": ("reject", "\v\f+vtff"),
            }
            for rel, (decision, note) in notes_by_rel.items():
                by_id[expected_ids[rel]]["decision"] = decision
                by_id[expected_ids[rel]]["note"] = note
            self._write_rows(csv_path, raw_rows)

            run_candidates(source, output)
            second_csv_bytes = csv_path.read_bytes()
            second_html_bytes = html_path.read_bytes()
            second_rows = {row["photo_id"]: row for row in self._rows(csv_path)}
            for rel, (decision, note) in notes_by_rel.items():
                row = second_rows[expected_ids[rel]]
                self.assertEqual(row["decision"], decision)
                self.assertEqual(row["note"], _csv_escape_cell(note))
                self.assertEqual(_csv_unescape_cell(row["note"]), note)

            # Re-running without edits must be idempotent (no accumulating apostrophes).
            run_candidates(source, output)
            self.assertEqual(csv_path.read_bytes(), second_csv_bytes)
            self.assertEqual(html_path.read_bytes(), second_html_bytes)

            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("=SUM(A1:A2)", html_text)
            self.assertNotIn("&#x27;=SUM(A1:A2)", html_text)
            self.assertIn("<h2>=eq.png</h2>", html_text)
            self.assertIn("<h2>&#x27;=quoted.png</h2>", html_text)

            # Deleting =eq.png turns it stale while keeping single-quote neutralization and note.
            (source / "=eq.png").unlink()
            run_candidates(source, output)
            stale_row = {row["photo_id"]: row for row in self._rows(csv_path)}[expected_ids["=eq.png"]]
            self.assertEqual(stale_row["status"], "stale")
            self.assertEqual(stale_row["file_name"], "'=eq.png")
            self.assertEqual(stale_row["decision"], "keep")
            self.assertEqual(stale_row["note"], "'=SUM(A1:A2)")

            # Existing CSV with a formula-like photo_id is rejected without overwriting.
            bad_csv_out = base / "bad_id_out"
            bad_csv_out.mkdir()
            bad_csv = bad_csv_out / "photo_candidates.csv"
            payload = (
                "photo_id,content_sha256,relative_path,file_name,date,decision,note,status\n"
                "=cmd,abc,a.png,a.png,,keep,,current\n"
            ).encode("utf-8")
            bad_csv.write_bytes(payload)
            with self.assertRaises(ValueError):
                run_candidates(source, bad_csv_out)
            self.assertEqual(bad_csv.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
