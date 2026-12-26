"""Recent projects ordering by last modification, and friendly names in "Połącz kilka filmów"."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from photo_inventory import merge
from photo_inventory.creator_web import CreatorApp

BASE = 1_800_000_000  # fixed epoch seconds for deterministic mtimes


def _set_mtime(path: Path, seconds: float) -> None:
    os.utime(path, (seconds, seconds))


class RecentProjectsOrderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = CreatorApp(Path(self.temp.name))
        self.projects = self.app.project_root

    def tearDown(self):
        self.temp.cleanup()

    def make_project(self, slug, *, name, created, files=()):
        folder = self.projects / slug
        (folder / "renders").mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({
            "project_id": slug, "source_root": "/tmp/none", "photos": [],
            "summary": {"scanned_at": created},
        }), encoding="utf-8")
        (folder / "creator_state.json").write_text(json.dumps({
            "schema_version": "creator-state-v1",
            "state": {"project_name": name, "created_at": created},
        }), encoding="utf-8")
        (folder / "storyboard.json").write_text(json.dumps({"title": name, "scenes": []}), encoding="utf-8")
        for relative in files:
            (folder / relative).write_bytes(b"x")
        for path in folder.rglob("*"):
            if path.is_file():
                _set_mtime(path, BASE - 10_000)
        return folder

    def test_editing_any_file_moves_project_to_top_with_new_date(self):
        self.make_project("starszy", name="Starszy", created="2026-01-05T10:00:00+00:00", files=["renders/a.txt"])
        self.make_project("nowszy", name="Nowszy", created="2026-06-01T10:00:00+00:00")

        # Saving a storyboard in the older project (created earlier) must lift it above the newer one.
        storyboard = self.projects / "starszy" / "storyboard.json"
        _set_mtime(storyboard, BASE + 500)
        listed = self.app.list_projects()
        self.assertEqual([item["project_id"] for item in listed][:2], ["starszy", "nowszy"])
        self.assertEqual(listed[0]["updated_at"], datetime.fromtimestamp(BASE + 500, tz=timezone.utc).isoformat(timespec="seconds"))
        self.assertEqual(listed[0]["created_at"], "2026-01-05T10:00:00+00:00", "creation date is kept")
        self.assertTrue(listed[0]["updated_at_label"])

        # A new render file inside renders/ counts as well.
        render = self.projects / "nowszy" / "renders" / "out.mp4"
        render.write_bytes(b"mp4")
        _set_mtime(render, BASE + 900)
        self.assertEqual(self.app.list_projects()[0]["project_id"], "nowszy")

    def test_temporary_and_hidden_files_do_not_count(self):
        self.make_project("a", name="A", created="2026-01-01T10:00:00+00:00")
        self.make_project("b", name="B", created="2026-01-02T10:00:00+00:00")
        noise = self.projects / "a" / "renders" / "half.mp4.tmp"
        noise.write_bytes(b"partial")
        _set_mtime(noise, BASE + 9_999)
        hidden = self.projects / "a" / ".lock"
        hidden.write_bytes(b"")
        _set_mtime(hidden, BASE + 9_999)
        listed = self.app.list_projects()
        self.assertEqual(listed[0]["project_id"], "b")

    def test_group_key_follows_last_modification_month(self):
        folder = self.make_project("maj", name="Maj", created="2025-02-01T10:00:00+00:00")
        march = datetime(2026, 3, 15, 12, 0, tzinfo=timezone.utc).timestamp()
        for path in folder.rglob("*"):
            if path.is_file():
                _set_mtime(path, march)
        item = next(project for project in self.app.list_projects() if project["project_id"] == "maj")
        self.assertEqual(item["group_key"], "2026-03")

    def test_listing_legacy_project_does_not_bump_it_to_the_top(self):
        # Legacy project: manifest only. Listing fills in creator_state.json defaults; that is not an edit.
        legacy = self.projects / "legacy"
        legacy.mkdir(parents=True)
        (legacy / "manifest.json").write_text(json.dumps({"project_id": "legacy", "source_root": "/x", "photos": []}), encoding="utf-8")
        _set_mtime(legacy / "manifest.json", BASE - 5_000)
        self.make_project("nowszy", name="Nowszy", created="2026-06-01T10:00:00+00:00")
        for path in (self.projects / "nowszy").rglob("*"):
            if path.is_file():
                _set_mtime(path, BASE)
        first = [item["project_id"] for item in self.app.list_projects()]
        second = [item["project_id"] for item in self.app.list_projects()]
        self.assertEqual(first, ["nowszy", "legacy"])
        self.assertEqual(first, second)
        self.assertTrue((legacy / "creator_state.json").is_file(), "defaults are still written for legacy projects")
        self.assertEqual((legacy / "creator_state.json").stat().st_mtime_ns, (legacy / "manifest.json").stat().st_mtime_ns)

    def test_legacy_project_with_no_files_uses_folder_timestamp(self):
        folder = self.projects / "pusty"
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps({"project_id": "pusty", "source_root": "/x", "photos": []}), encoding="utf-8")
        item = next(project for project in self.app.list_projects() if project["project_id"] == "pusty")
        self.assertRegex(item["updated_at"], r"^\d{4}-\d{2}-\d{2}T")


class MergeNamesAndOrderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.app = CreatorApp(Path(self.temp.name))
        self.projects = self.app.project_root
        self.no_ffmpeg = patch("photo_inventory.merge.require_ffmpeg_binaries", side_effect=merge.MergeError("brak"))
        self.no_ffmpeg.start()

    def tearDown(self):
        self.no_ffmpeg.stop()
        self.temp.cleanup()

    def make_project(self, slug, *, state_name=None, legacy_title=None, storyboard_title=None, mp4=True):
        folder = self.projects / slug
        folder.mkdir(parents=True)
        if state_name is not None or legacy_title is not None:
            state = {"project_name": state_name} if state_name is not None else {"title": legacy_title, "subtitle": ""}
            (folder / "creator_state.json").write_text(json.dumps({
                "schema_version": "creator-state-v1", "state": state,
            }), encoding="utf-8")
        if storyboard_title is not None:
            (folder / "storyboard.json").write_text(json.dumps({"title": storyboard_title, "scenes": []}), encoding="utf-8")
        if mp4:
            (folder / "output_final.mp4").write_bytes(b"mp4-" + slug.encode())
        return folder

    def source(self, slug):
        return next(item for item in self.app.merge_sources()["sources"] if item["project_id"] == slug)

    def test_friendly_project_name_is_used_with_storyboard_title_as_subtitle(self):
        self.make_project("6.-roda.-WYprawa-wypo-yczonym", state_name="Oman ofroad cz 3",
                          storyboard_title="Wyprawa przez pustynię")
        item = self.source("6.-roda.-WYprawa-wypo-yczonym")
        self.assertEqual(item["project_name"], "Oman ofroad cz 3")
        self.assertEqual(item["project_title"], "Wyprawa przez pustynię")

    def test_name_falls_back_to_project_id_when_empty(self):
        self.make_project("bez-nazwy", state_name="", storyboard_title="")
        item = self.source("bez-nazwy")
        self.assertEqual(item["project_name"], "bez-nazwy")
        self.assertEqual(item["project_title"], "bez-nazwy")

    def test_legacy_title_in_state_is_read_as_project_name_like_cards(self):
        self.make_project("stary", legacy_title="Stary film")
        self.assertEqual(self.source("stary")["project_name"], "Stary film")

    def test_name_matches_project_card_title(self):
        self.make_project("zgodny", state_name="Oman relaks cz.1", storyboard_title="Plansza")
        (self.projects / "zgodny" / "manifest.json").write_text(
            json.dumps({"project_id": "zgodny", "source_root": "/x", "photos": []}), encoding="utf-8")
        card = next(project for project in self.app.list_projects() if project["project_id"] == "zgodny")
        self.assertEqual(card["title"], self.source("zgodny")["project_name"])

    def test_sources_are_newest_first_and_a_swapped_mp4_moves_to_top(self):
        self.make_project("a", state_name="A")
        self.make_project("b", state_name="B")
        a_mp4 = self.projects / "a" / "output_final.mp4"
        b_mp4 = self.projects / "b" / "output_final.mp4"
        _set_mtime(a_mp4, BASE)
        _set_mtime(b_mp4, BASE + 100)
        order = [item["project_id"] for item in self.app.merge_sources()["sources"]]
        self.assertEqual(order, ["b", "a"])

        # Quick voice-over swap: a new file is written (temp + replace) and gets a fresh mtime.
        swapped = self.projects / "a" / "output_final.mp4.tmp"
        swapped.write_bytes(b"remuxed")
        os.replace(swapped, a_mp4)
        _set_mtime(a_mp4, BASE + 200)
        order = [item["project_id"] for item in self.app.merge_sources()["sources"]]
        self.assertEqual(order, ["a", "b"])

    def test_equal_mtime_ties_are_broken_by_project_activity_then_name(self):
        self.make_project("zeta", state_name="Alfa")
        self.make_project("alfa", state_name="Zeta")
        for slug in ("zeta", "alfa"):
            _set_mtime(self.projects / slug / "output_final.mp4", BASE)
        # Same MP4 mtime: the project with the more recent activity comes first.
        (self.projects / "zeta" / "notes.txt").write_text("nowa notatka", encoding="utf-8")
        _set_mtime(self.projects / "zeta" / "notes.txt", BASE + 30)
        order = [item["project_id"] for item in self.app.merge_sources()["sources"]]
        self.assertEqual(order[0], "zeta")


class MergePageScriptTests(unittest.TestCase):
    def test_merge_list_uses_project_name_and_hides_duplicate_subtitle(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn("item.project_name || item.project_id || item.project_title", html)
        self.assertIn("subtitle !== shownName", html)
        self.assertIn("projectData.updated_at_label", html)


if __name__ == "__main__":
    unittest.main()
