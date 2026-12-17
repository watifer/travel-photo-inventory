from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from photo_inventory.ai.vision_audit import (
    NEAR_DUPLICATE_JACCARD,
    audit_projects_root,
    audit_vision_notes,
    audit_vision_notes_data,
    classify_moment_pair,
)
from photo_inventory.project_scan import build_moments

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "audit_vision_notes.py"


def _record(photo_id: str, taken_at: str, *, media_type: str = "photo") -> dict:
    return {
        "photo_id": photo_id,
        "media_type": media_type,
        "relative_path": f"trip/{photo_id}.jpg" if media_type != "video" else f"trip/{photo_id}.mp4",
        "taken_at": taken_at,
    }


def _moments_fixture() -> tuple[list[dict], dict]:
    records = [
        _record("p1", "2026-12-01T10:00:00+00:00"),
        _record("p2", "2026-12-01T10:01:00+00:00"),
        _record("p3", "2026-12-01T10:05:00+00:00"),
        _record("p4", "2026-12-01T12:00:00+00:00"),
    ]
    # This is the production builder, not a hand-written moments.json fixture.
    return records, build_moments(records)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _project(folder: Path, notes: list[dict], *, include_moments: bool = True) -> None:
    records, moments = _moments_fixture()
    _write_json(folder / "manifest.json", {"photos": records})
    _write_json(folder / "vision_notes.json", {"schema_version": "vision-notes-v1", "photos": notes})
    if include_moments:
        _write_json(folder / "moments.json", moments)


def _sha256_tree(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


class VisionNotesAuditTests(unittest.TestCase):
    def test_moment_pair_classes_come_from_real_builder_and_singletons_are_bursts(self):
        _records, moments = _moments_fixture()
        self.assertEqual(moments["moment_gap_minutes"], 60)
        self.assertEqual(moments["burst_gap_seconds"], 90)
        self.assertEqual(classify_moment_pair("p1", "p2", moments), "same_burst")
        self.assertEqual(classify_moment_pair("p1", "p3", moments), "same_moment")
        self.assertEqual(classify_moment_pair("p1", "p4", moments), "different")
        self.assertEqual(classify_moment_pair("p1", "not-in-moments", moments), "unknown")
        first_episode = moments["episodes"][0]
        self.assertIn({"burst_id": "moment-001-burst-02", "photo_ids": ["p3"]}, first_episode["bursts"])
        self.assertEqual(NEAR_DUPLICATE_JACCARD, 0.60)

    def test_default_moment_builder_keeps_400_second_pair_in_moment_but_splits_bursts(self):
        four_hundred_seconds_apart = [
            _record("start", "2026-12-01T10:00:00+00:00"),
            _record("later", "2026-12-01T10:06:40+00:00"),
        ]
        moments = build_moments(four_hundred_seconds_apart)
        self.assertEqual(moments["moment_gap_minutes"], 60)
        self.assertEqual(moments["burst_gap_seconds"], 90)
        self.assertEqual(len(moments["episodes"]), 1)
        self.assertEqual(len(moments["episodes"][0]["bursts"]), 2)
        self.assertTrue(all(len(burst["photo_ids"]) == 1 for burst in moments["episodes"][0]["bursts"]))
        self.assertEqual(classify_moment_pair("start", "later", moments), "same_moment")

        chained_records = [
            _record("chain-a", "2026-12-01T10:00:00+00:00"),
            _record("chain-b", "2026-12-01T10:01:20+00:00"),
            _record("chain-c", "2026-12-01T10:02:40+00:00"),
            _record("chain-d", "2026-12-01T10:04:00+00:00"),
            _record("chain-e", "2026-12-01T10:05:20+00:00"),
            _record("chain-f", "2026-12-01T10:06:40+00:00"),
        ]
        chained = build_moments(chained_records)
        self.assertEqual(len(chained["episodes"][0]["bursts"]), 1)
        self.assertEqual(
            chained["episodes"][0]["bursts"][0]["photo_ids"],
            [photo["photo_id"] for photo in chained_records],
        )
        self.assertEqual(classify_moment_pair("chain-a", "chain-f", chained), "same_burst")

        undated_records = [_record("undated-a", ""), _record("undated-b", "")]
        undated = build_moments(undated_records)
        # Undated entries share their parent-folder burst; this is not evidence of temporal adjacency.
        self.assertEqual(classify_moment_pair("undated-a", "undated-b", undated), "same_burst")
        self.assertEqual(undated["episodes"][0]["bursts"][0]["photo_ids"], ["undated-a", "undated-b"])

    def test_missing_or_corrupt_moments_make_duplicate_pairs_unknown(self):
        manifest = {"photos": [_record("p1", "2026-12-01T10:00:00+00:00"), _record("p2", "2026-12-01T10:01:00+00:00")]}
        notes = {"photos": [
            {"photo_id": "p1", "vision_notes": "Widać spokojną plażę."},
            {"photo_id": "p2", "vision_notes": "Widać spokojną plażę."},
        ]}
        no_moments = audit_vision_notes_data(manifest, notes)
        self.assertEqual(no_moments["pair_classes"]["unknown"], 1)
        self.assertEqual(no_moments["pair_classes"]["different"], 0)

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "corrupt-moments"
            _project(folder, notes["photos"], include_moments=False)
            (folder / "moments.json").write_text("{not-json", encoding="utf-8")
            corrupt = audit_vision_notes(folder)
        self.assertEqual(corrupt["moments_status"], "invalid")
        self.assertEqual(corrupt["pair_classes"]["unknown"], 1)
        self.assertEqual(corrupt["pair_classes"]["different"], 0)

    def test_strong_and_weak_markers_are_separate_from_video_and_unmatched_notes(self):
        records = [
            _record("strong", "2026-12-01T10:00:00+00:00"),
            _record("triptych", "2026-12-01T10:01:00+00:00"),
            _record("camera", "2026-12-01T10:02:00+00:00"),
            _record("sequence", "2026-12-01T10:03:00+00:00"),
            _record("clip", "2026-12-01T10:04:00+00:00", media_type="video"),
        ]
        notes = {"photos": [
            {"photo_id": "strong", "vision_notes": "Klip prezentuje osobę w białej kurtce, a w kolejnych ujęciach pojawia się mgła."},
            {"photo_id": "triptych", "vision_notes": "Ołtarz w formie tryptyku."},
            {"photo_id": "camera", "vision_notes": "Kamera wideo na statywie."},
            {"photo_id": "sequence", "vision_notes": "W kolejnych ujęciach zmienia się oświetlenie."},
            {"photo_id": "clip", "vision_notes": "Klip pokazuje widoczne fale."},
            {"photo_id": "not-in-manifest", "vision_notes": "Klip prezentuje błędny wpis."},
        ]}
        report = audit_vision_notes_data({"photos": records}, notes)
        self.assertEqual(report["strong"], 2)
        strong_ids = {item["photo_id"] for item in report["strong_entries"]}
        self.assertEqual(strong_ids, {"strong", "sequence"})
        self.assertEqual(report["weak"], 4)
        weak_ids = {item["photo_id"] for item in report["weak_entries"]}
        self.assertEqual(weak_ids, {"strong", "triptych", "camera", "sequence"})
        self.assertLessEqual(strong_ids, weak_ids, "WEAK is cumulative and overlaps STRONG")
        triptych = next(item for item in report["weak_entries"] if item["photo_id"] == "triptych")
        self.assertEqual(triptych["relative_path"], "trip/triptych.jpg")
        self.assertEqual(triptych["media_type"], "photo")
        self.assertEqual(triptych["taken_at"], "2026-12-01T10:01:00+00:00")
        sequence = next(item for item in report["strong_entries"] if item["photo_id"] == "sequence")
        self.assertEqual(sequence["relative_path"], "trip/sequence.jpg")
        self.assertEqual(sequence["media_type"], "photo")
        self.assertEqual(sequence["taken_at"], "2026-12-01T10:03:00+00:00")
        self.assertEqual(report["video_entries"], 1)
        self.assertEqual(report["unmatched"], 1)
        self.assertNotIn("not-in-manifest", {item["photo_id"] for item in report["strong_entries"]})
        self.assertNotIn("not-in-manifest", {item["photo_id"] for item in report["weak_entries"]})

    def test_exact_and_near_duplicate_pairs_are_disjoint(self):
        records = [_record(f"p{i}", f"2026-12-01T10:0{i}:00+00:00") for i in (1, 2, 3)]
        notes = {"photos": [
            {"photo_id": "p1", "vision_notes": "Na drodze stoi biały samochód przy morzu."},
            {"photo_id": "p2", "vision_notes": "na drodze stoi biały samochód przy morzu!"},
            {"photo_id": "p3", "vision_notes": "Na drodze stoi biały samochód przy morzu obok palm."},
        ]}
        moments = build_moments(records)
        report = audit_vision_notes_data({"photos": records}, notes, moments)
        exact_ids = {tuple(row["photo_ids"]) for row in report["exact_pairs"]}
        near_ids = {tuple(row["photo_ids"]) for row in report["near_pairs"]}
        self.assertEqual(report["exact"], 1)
        self.assertEqual(exact_ids, {("p1", "p2")})
        self.assertEqual(report["near"], 2)
        self.assertEqual(near_ids, {("p1", "p3"), ("p2", "p3")})
        self.assertTrue(exact_ids.isdisjoint(near_ids))

        exact_pair = report["exact_pairs"][0]
        self.assertAlmostEqual(exact_pair["jaccard"], 1.0)
        self.assertEqual(exact_pair["time_delta_s"], 60.0)
        self.assertEqual(exact_pair["photo_details"], [
            {
                "photo_id": "p1",
                "relative_path": "trip/p1.jpg",
                "media_type": "photo",
                "taken_at": "2026-12-01T10:01:00+00:00",
                "moment_id": "moment-001",
                "burst_id": "moment-001-burst-01",
            },
            {
                "photo_id": "p2",
                "relative_path": "trip/p2.jpg",
                "media_type": "photo",
                "taken_at": "2026-12-01T10:02:00+00:00",
                "moment_id": "moment-001",
                "burst_id": "moment-001-burst-01",
            },
        ])

        pair_by_ids = {tuple(row["photo_ids"]): row for row in report["near_pairs"]}
        p1_p3 = pair_by_ids[("p1", "p3")]
        self.assertAlmostEqual(p1_p3["jaccard"], 7 / 9)
        self.assertEqual(p1_p3["time_delta_s"], 120.0)
        self.assertEqual(p1_p3["relation"], "same_burst")
        self.assertEqual(p1_p3["photo_details"], [
            {
                "photo_id": "p1",
                "relative_path": "trip/p1.jpg",
                "media_type": "photo",
                "taken_at": "2026-12-01T10:01:00+00:00",
                "moment_id": "moment-001",
                "burst_id": "moment-001-burst-01",
            },
            {
                "photo_id": "p3",
                "relative_path": "trip/p3.jpg",
                "media_type": "photo",
                "taken_at": "2026-12-01T10:03:00+00:00",
                "moment_id": "moment-001",
                "burst_id": "moment-001-burst-01",
            },
        ])

        invalid_time_records = [dict(record) for record in records]
        invalid_time_records[0]["taken_at"] = "not-an-iso-time"
        invalid_time_report = audit_vision_notes_data({"photos": invalid_time_records}, notes)
        invalid_time_pair = next(
            row for row in invalid_time_report["near_pairs"] if row["photo_ids"] == ["p1", "p3"]
        )
        self.assertEqual(invalid_time_pair["time_delta_s"], "n/d")

    def test_cli_is_read_only_and_projects_root_reports_missing_or_corrupt_projects(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "valid"
            _project(project, [
                {"photo_id": "p1", "vision_notes": "Klip prezentuje osobę w kadrze nad morzem."},
                {"photo_id": "p2", "vision_notes": "Klip prezentuje osobę w kadrze nad morzem przy brzegu."},
                {"photo_id": "p3", "vision_notes": "Kamienny most nad spokojną rzeką."},
                {"photo_id": "p4", "vision_notes": "Kamienny most nad spokojną rzeką."},
            ])
            before = _sha256_tree(project)
            completed = subprocess.run(
                [sys.executable, str(SCRIPT), "--project-dir", str(project)],
                cwd=ROOT,
                env={
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONIOENCODING": "ascii:strict",
                },
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("STRONG na zdjęciach: 2; WEAK na zdjęciach: 2", completed.stdout)
            self.assertIn("WEAK zawiera STRONG — liczników nie sumuj", completed.stdout)
            self.assertIn("relative_path=trip/p1.jpg", completed.stdout)
            self.assertIn("media_type=photo", completed.stdout)
            self.assertIn("taken_at=2026-12-01T10:00:00+00:00", completed.stdout)
            self.assertIn("moment_id=moment-001", completed.stdout)
            self.assertIn("burst_id=moment-001-burst-01", completed.stdout)
            self.assertIn("Jaccard=0.778", completed.stdout)
            self.assertIn("Pary exact:", completed.stdout)
            self.assertIn("exact: 1; near: 1", completed.stdout)
            self.assertIn("p3 | relative_path=trip/p3.jpg", completed.stdout)
            self.assertIn("taken_at=2026-12-01T10:05:00+00:00", completed.stdout)
            self.assertIn("moment_id=moment-001; burst_id=moment-001-burst-02", completed.stdout)
            self.assertIn("moment_id=moment-002; burst_id=moment-002-burst-01", completed.stdout)
            self.assertIn("Jaccard=1.000", completed.stdout)
            self.assertIn("time_delta_s=6900", completed.stdout)
            self.assertIn("time_delta_s=60", completed.stdout)
            self.assertEqual(_sha256_tree(project), before)

            missing = root / "projects" / "missing-notes"
            _write_json(missing / "manifest.json", {"photos": []})
            corrupt = root / "projects" / "corrupt-notes"
            _write_json(corrupt / "manifest.json", {"photos": []})
            (corrupt / "vision_notes.json").write_text("{not-json", encoding="utf-8")
            unmatched = root / "projects" / "unmatched-notes"
            _write_json(unmatched / "manifest.json", {"photos": []})
            _write_json(unmatched / "vision_notes.json", {
                "schema_version": "vision-notes-v1",
                "photos": [{"photo_id": "orphan-id", "vision_notes": "orphan detail must remain in the table only"}],
            })
            rows = audit_projects_root(root / "projects")
            self.assertEqual(len(rows), 3)
            statuses = {row["status"] for row in rows}
            self.assertIn("brak pliku vision_notes.json", statuses)
            self.assertTrue(any(status.startswith("nie można odczytać vision_notes.json") for status in statuses))
            root_result = subprocess.run(
                [sys.executable, str(SCRIPT), "--projects-root", str(root / "projects")],
                cwd=ROOT,
                env={
                    **os.environ,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONIOENCODING": "ascii:strict",
                },
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(root_result.returncode, 0, root_result.stderr)
            self.assertIn("missing-notes", root_result.stdout)
            self.assertIn("corrupt-notes", root_result.stdout)
            self.assertIn("unmatched-notes", root_result.stdout)
            self.assertNotIn("orphan-id", root_result.stdout)
            self.assertNotIn("orphan detail must remain", root_result.stdout)
            self.assertEqual(len(root_result.stdout.splitlines()), len(rows) + 2)


if __name__ == "__main__":
    unittest.main()
