from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.eval_search import _coverage, calculate_metrics


class EvalSearchTests(unittest.TestCase):
    def test_precision_recall_and_zero_results(self):
        returned = [
            {"photo_id": "p1"},
            {"photo_id": "noise"},
            {"photo_id": "p2"},
            {"photo_id": "p2"},
        ]
        metrics = calculate_metrics(returned, {"p1", "p2"}, 2)
        self.assertEqual(metrics, {
            "precision_at_k": 0.5,
            "recall_at_k": 0.5,
            "recall_all": 1.0,
        })
        self.assertEqual(calculate_metrics([], {"p1"}, 5), {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "recall_all": 0.0,
        })
        self.assertEqual(calculate_metrics([], set(), 5)["recall_all"], 0.0)

    def test_coverage_counts_direct_and_burst_inherited_descriptions(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "vision_notes.json").write_text(json.dumps({"photos": [
                {"photo_id": "p1", "vision_notes": "Wielbłąd."},
                {"photo_id": "v1", "vision_notes": "Klip."},
            ]}), encoding="utf-8")
            moments = {"episodes": [{"bursts": [{"burst_id": "b1", "photo_ids": ["p1", "p2"]}]}]}
            photos = [
                {"photo_id": "p1", "media_type": "photo"},
                {"photo_id": "p2", "media_type": "photo"},
                {"photo_id": "v1", "media_type": "video"},
            ]
            self.assertEqual(_coverage(folder, photos, moments), {
                "photos": 2,
                "videos": 1,
                "direct_notes": 2,
                "photos_with_notes_after_burst_inheritance": 2,
            })

    def test_cli_is_read_only_and_runs_without_onnx_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "project"
            project.mkdir()
            (project / "manifest.json").write_text(json.dumps({"photos": [
                {"photo_id": "111111111111", "relative_path": "day/camel.jpg", "media_type": "photo"},
                {"photo_id": "222222222222", "relative_path": "day/clip.mp4", "media_type": "video"},
            ]}), encoding="utf-8")
            (project / "moments.json").write_text(json.dumps({"episodes": []}), encoding="utf-8")
            (project / "vision_notes.json").write_text(json.dumps({"photos": [
                {"photo_id": "111111111111", "vision_notes": "Wielbłąd."},
            ]}), encoding="utf-8")
            cases = root / "cases.json"
            cases.write_text(json.dumps([{
                "query": "wielbłąd",
                "expected_ids": ["111111111111"],
                "expected_path_contains": ["camel.jpg"],
            }]), encoding="utf-8")
            before = {
                str(path.relative_to(project)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in project.rglob("*") if path.is_file()
            }
            script = Path(__file__).resolve().parents[1] / "tools" / "eval_search.py"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(script.parents[1]) + os.pathsep + env.get("PYTHONPATH", "")
            # Reproduce legacy Windows console defaults; the CLI must switch to
            # UTF-8 before printing Polish query text and paths.
            env["PYTHONIOENCODING"] = "cp1252"
            completed = subprocess.run(
                [sys.executable, str(script), "--project", str(project), "--cases", str(cases), "--top-k", "3"],
                cwd=script.parents[1], env=env, capture_output=True,
                text=True, encoding="utf-8", check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('"photos": 1', completed.stdout)
            self.assertIn('"videos": 1', completed.stdout)
            self.assertIn("P@K=", completed.stdout)
            after = {
                str(path.relative_to(project)): (path.read_bytes(), path.stat().st_mtime_ns)
                for path in project.rglob("*") if path.is_file()
            }
            self.assertEqual(after, before, "Ewaluator nie może dodawać ani modyfikować plików projektu")


if __name__ == "__main__":
    unittest.main()
