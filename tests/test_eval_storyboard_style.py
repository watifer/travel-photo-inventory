from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "tools" / "eval_storyboard_style.py"


def _write_storyboard(project: Path, scenes, *, saved_metrics=None) -> Path:
    project.mkdir(parents=True, exist_ok=True)
    path = project / "storyboard.json"
    document = {"title": "Lokalny test", "scenes": scenes}
    if saved_metrics is not None:
        document["style_metrics"] = saved_metrics
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EvaluateStoryboardStyleCliTests(unittest.TestCase):
    def test_repeated_labels_average_groups_recompute_from_scenes_and_do_not_modify_projects(self):
        with tempfile.TemporaryDirectory(prefix="style-eval-") as temporary:
            root = Path(temporary)
            project_a = root / "A"
            project_c1 = root / "C-one"
            project_c2 = root / "C-two"
            path_a = _write_storyboard(project_a, [
                {"scene_type": "photo", "photo_id": "p1", "caption": "Zażółć gęślą jaźń."},
                {"scene_type": "title_card", "photo_id": None, "caption": "Nie licz mnie."},
            ], saved_metrics={"empty_caption_count": 99})
            path_c1 = _write_storyboard(project_c1, [
                {"scene_type": "video", "photo_id": "v1", "caption": "Krótki kadr."},
            ])
            path_c2 = _write_storyboard(project_c2, [
                {"scene_type": "photo", "photo_id": "p2", "caption": " \t "},
            ])
            extra = project_a / "keep-me.txt"
            extra.write_text("unchanged", encoding="utf-8")
            before = {path: _sha256(path) for path in (path_a, path_c1, path_c2, extra)}
            completed = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--label", f"A={project_a}",
                    "--label", f"C={project_c1}",
                    "--label", f"C={project_c2}",
                ],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual([item["label"] for item in report["projects"]], ["A", "C", "C"])
            self.assertEqual(report["projects"][0]["metrics"]["media_scene_count"], 1)
            self.assertEqual(report["projects"][0]["metrics"]["caption_word_count_total"], 3)
            self.assertEqual(report["projects"][0]["metrics"]["empty_caption_count"], 0)
            self.assertEqual(report["projects"][2]["metrics"]["empty_caption_count"], 1)
            self.assertEqual(report["group_averages"]["C"]["project_count"], 2)
            self.assertEqual(report["group_averages"]["C"]["metrics"]["empty_caption_count"], 0.5)
            self.assertEqual(report["group_averages"]["C"]["metrics"]["empty_caption_ratio"], 0.5)
            self.assertIsNone(report["group_averages"]["C"]["metrics"]["vision_notes_stem_overlap_average"])
            self.assertEqual({path: _sha256(path) for path in before}, before)

    def test_new_openers_are_recomputed_for_legacy_storyboards_and_averaged(self):
        with tempfile.TemporaryDirectory(prefix="legacy-style-eval-") as temporary:
            root = Path(temporary)
            no_saved_metrics = root / "no-style-metrics"
            stale_metrics = root / "old-style-metrics"
            first_path = _write_storyboard(no_saved_metrics, [
                {"scene_type": "photo", "photo_id": "p1", "caption": "Zwiedzamy hotel."},
                {"scene_type": "photo", "photo_id": "p2", "caption": "Brzeg zostaje z nami."},
                {"scene_type": "photo", "photo_id": "p3", "caption": "  "},
                {"scene_type": "video", "photo_id": "v1", "caption": "Mamy widok."},
            ])
            second_path = _write_storyboard(stale_metrics, [
                {"scene_type": "photo", "photo_id": "p3", "caption": "Wybraliśmy różową terenówkę."},
            ], saved_metrics={"media_scene_count": 999, "caption_word_count_total": 999})

            completed = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--label", f"legacy={first_path}",
                    "--label", f"legacy={second_path}",
                ],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            first_metrics = report["projects"][0]["metrics"]
            second_metrics = report["projects"][1]["metrics"]
            self.assertEqual(first_metrics["first_person_plural_opener_count"], 1)
            self.assertEqual(first_metrics["first_person_plural_opener_ratio"], 0.5)
            self.assertEqual(second_metrics["first_person_plural_opener_count"], 1)
            self.assertEqual(second_metrics["first_person_plural_opener_ratio"], 1.0)
            group_metrics = report["group_averages"]["legacy"]["metrics"]
            self.assertEqual(group_metrics["first_person_plural_opener_count"], 1.0)
            self.assertEqual(group_metrics["first_person_plural_opener_ratio"], 0.75)
            self.assertNotEqual(first_metrics["media_scene_count"], 999)
            self.assertNotEqual(second_metrics["caption_word_count_total"], 999)

    def test_vision_notes_overlap_is_optional_recomputed_and_read_only(self):
        with tempfile.TemporaryDirectory(prefix="notes-overlap-") as temporary:
            root = Path(temporary)
            with_notes = root / "with-notes"
            without_notes = root / "without-notes"
            storyboard_with_notes = _write_storyboard(with_notes, [
                {"scene_type": "photo", "photo_id": "p1", "caption": "Czerwona walizka czeka."},
                {"scene_type": "title_card", "photo_id": None, "caption": "Walizka czerwona."},
            ], saved_metrics={"vision_notes_stem_overlap_average": 0.0, "caption_word_count_total": 999})
            notes_path = with_notes / "vision_notes.json"
            notes_path.write_text(json.dumps({"photos": [
                {"photo_id": "p1", "vision_notes": "Walizka czerwona stoi obok peronu."},
            ]}, ensure_ascii=False), encoding="utf-8")
            storyboard_without_notes = _write_storyboard(without_notes, [
                {"scene_type": "photo", "photo_id": "p2", "caption": "Zielone drzwi skrzypią."},
            ])
            before = {
                path: _sha256(path)
                for path in (storyboard_with_notes, notes_path, storyboard_without_notes)
            }
            completed = subprocess.run(
                [
                    sys.executable, str(SCRIPT),
                    "--label", f"z-notes={storyboard_with_notes}",
                    "--label", f"bez-notes={storyboard_without_notes}",
                ],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT)},
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            with_metrics = report["projects"][0]["metrics"]
            without_metrics = report["projects"][1]["metrics"]
            self.assertAlmostEqual(with_metrics["vision_notes_stem_overlap_average"], 2 / 3)
            self.assertEqual(with_metrics["caption_word_count_total"], 3, "saved stale metrics must not be trusted")
            self.assertIsNone(without_metrics["vision_notes_stem_overlap_average"])
            self.assertIsNone(report["group_averages"]["bez-notes"]["metrics"]["vision_notes_stem_overlap_average"])
            self.assertEqual({path: _sha256(path) for path in before}, before)

    def test_cli_reconfigures_cp1252_streams_to_utf8(self):
        with tempfile.TemporaryDirectory(prefix="wyjazd-Łódź-") as temporary:
            project = Path(temporary) / "projekt-Łódź"
            _write_storyboard(project, [
                {"scene_type": "photo", "photo_id": "p1", "caption": "Zażółć gęślą jaźń."},
            ])
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--label", f"Łódź={project}"],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "cp1252"},
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads(completed.stdout)
            self.assertEqual(report["projects"][0]["label"], "Łódź")
            self.assertIn("Łódź", report["projects"][0]["storyboard"])


if __name__ == "__main__":
    unittest.main()
