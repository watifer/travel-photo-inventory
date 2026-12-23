from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from photo_inventory.creator_web import CreatorApp, _legacy_output_name, _mp4_stem, _render_output_name, create_server
from photo_inventory.render import (
    AudioTrack,
    MusicPlan,
    RenderConfig,
    effective_scene_duration_s,
    load_render_config,
    select_preview_scenes,
    subtitle_min_reading_s,
)
from photo_inventory.render_voiceover import build_voiceover_mux_command

LONG_CAPTION = "Pierwsza scena podróży — światło i spokój."  # 42 characters -> 5.0 s minimum


class PreviewSelectionTests(unittest.TestCase):
    def test_preview_starts_at_chosen_scene_and_stays_within_thirty_seconds(self):
        scenes = [{"scene_type": "photo", "caption": "", "duration_s": 10.0} for _ in range(4)]
        selected = select_preview_scenes(scenes, 2, RenderConfig())
        self.assertEqual(len(selected), 3)  # 10 + 10 + 10 = 30 s, the fourth would exceed the limit

    def test_first_scene_is_always_included_even_when_longer_than_limit(self):
        scenes = [{"scene_type": "photo", "caption": "", "duration_s": 45.0}, {"scene_type": "photo", "caption": "", "duration_s": 1.0}]
        self.assertEqual(len(select_preview_scenes(scenes, 1, RenderConfig())), 1)

    def test_invalid_start_scene_is_rejected(self):
        scenes = [{"scene_type": "photo", "caption": "", "duration_s": 5.0}]
        for start in (0, 2, True):
            with self.assertRaises(Exception):
                select_preview_scenes(scenes, start, RenderConfig())


class SubtitleMinimumTests(unittest.TestCase):
    def test_captioned_photo_is_extended_to_reading_time(self):
        config = RenderConfig()
        self.assertEqual(subtitle_min_reading_s(LONG_CAPTION, config), 5.0)
        self.assertEqual(effective_scene_duration_s("photo", LONG_CAPTION, 4.0, config), 5.0)

    def test_longer_user_duration_is_kept(self):
        self.assertEqual(effective_scene_duration_s("photo", LONG_CAPTION, 6.5, RenderConfig()), 6.5)

    def test_short_caption_uses_the_two_and_a_half_second_floor(self):
        self.assertEqual(subtitle_min_reading_s("Hej", RenderConfig()), 2.5)

    def test_empty_frames_title_cards_and_voiceover_are_not_forced(self):
        config = RenderConfig()
        self.assertEqual(effective_scene_duration_s("photo", "", 2.0, config), 2.0)
        self.assertEqual(effective_scene_duration_s("title_card", LONG_CAPTION, 2.0, config), 2.0)
        self.assertEqual(effective_scene_duration_s("video", LONG_CAPTION, 2.0, config), 2.0)
        voiceover = RenderConfig(narration_mode="voiceover")
        self.assertEqual(effective_scene_duration_s("photo", LONG_CAPTION, 4.0, voiceover), 4.0)

    def test_config_keys_are_read_from_render_section(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.yaml"
        path.write_text(
            "render:\n"
            "  subtitle_chars_per_s: 10\n"
            "  subtitle_tail_s: 1.5\n"
            "  default_photo_duration_s: 6\n"
            "  default_empty_scene_duration_s: 2.0\n"
            "  music_fade_out_s: 3\n"
            "  outro_duration_s: 5\n",
            encoding="utf-8",
        )
        config, _profiles, _dir = load_render_config(path)
        self.assertEqual(config.subtitle_chars_per_s, 10.0)
        self.assertEqual(config.subtitle_tail_s, 1.5)
        self.assertEqual(config.default_photo_duration_s, 6.0)
        self.assertEqual(config.default_empty_scene_duration_s, 2.0)
        self.assertEqual(config.music_fade_out_s, 3.0)
        self.assertEqual(subtitle_min_reading_s("x" * 42, config), 5.7)

    def test_defaults_when_keys_are_missing(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.yaml"
        path.write_text("render:\n  transition_s: 1.0\n", encoding="utf-8")
        config, _profiles, _dir = load_render_config(path)
        self.assertEqual(config.subtitle_chars_per_s, 14.0)
        self.assertEqual(config.subtitle_tail_s, 2.0)
        self.assertEqual(config.default_photo_duration_s, 5.0)
        self.assertEqual(config.default_empty_scene_duration_s, 3.5)
        self.assertEqual(config.music_fade_out_s, 4.0)


class MusicFadeTests(unittest.TestCase):
    def test_voiceover_path_fades_music_over_last_four_seconds(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        music = MusicPlan((AudioTrack(root / "music.wav", 20.0, 48000),), 20.0, False, 0.0)
        _command, graph = build_voiceover_mux_command(
            "ffmpeg", root / "silent.mp4", root / "out.mp4", root / "filter.txt",
            voiceover_path=None, music=music, config=RenderConfig(), duration_s=12.0, audio_bitrate="96k",
        )
        self.assertIn("afade=t=out:st=8.000000000:d=4.000000[musicbase]", graph)

    def test_fade_is_independent_of_outro_duration(self):
        config = RenderConfig(outro_duration_s=1.0)
        self.assertEqual(config.music_fade_out_s, 4.0)


class RenderTestFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / "photos").mkdir()
        Image.new("RGB", (60, 40), (80, 120, 160)).save(self.root / "photos" / "a.jpg")
        self.app = CreatorApp(self.root)
        self.project_id = "sample-trip"
        self.project = self.app.project_root / self.project_id
        self.project.mkdir(parents=True)
        (self.project / "storyboard.json").write_text(
            '{"title": "Test", "scenes": ['
            '{"scene_order": 1, "photo_id": "000000000001", "caption": "", "duration_s": 3.0},'
            '{"scene_order": 2, "photo_id": "000000000002", "caption": "' + LONG_CAPTION + '", "duration_s": 4.0},'
            '{"scene_order": 3, "photo_id": "000000000003", "caption": "", "duration_s": 6.0}]}',
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def _tests_dir(self) -> Path:
        path = self.project / "test_renders"
        path.mkdir(exist_ok=True)
        return path

    def test_output_names_are_deterministic_per_project_and_profile(self):
        self.assertEqual(_render_output_name("sample-trip", "draft"), "sample-trip_draft.mp4")
        self.assertEqual(_render_output_name("sample-trip", "final"), "sample-trip_final.mp4")
        self.assertEqual(_legacy_output_name("final"), "output_final.mp4")

    def test_download_uses_project_name_even_for_legacy_file(self):
        (self.project / "output_draft.mp4").write_bytes(b"mp4")
        path, filename = self.app.download_video(self.project_id, "draft")
        self.assertEqual(path.name, "output_draft.mp4")
        self.assertEqual(filename, "sample-trip_draft.mp4")

    def test_lists_only_valid_test_files_with_durations(self):
        tests_dir = self._tests_dir()
        (tests_dir / "test_s001-002_draft.mp4").write_bytes(b"x" * 10)
        (tests_dir / "notes.txt").write_text("x", encoding="utf-8")
        (tests_dir / "test_s1_draft.mp4").write_bytes(b"x")
        items = self.app._render_tests(self.project, {"scenes": [
            {"scene_type": "photo", "caption": "", "duration_s": 3.0},
            {"scene_type": "photo", "caption": LONG_CAPTION, "duration_s": 4.0},
        ]}, RenderConfig())
        self.assertEqual([item["name"] for item in items], ["test_s001-002_draft.mp4"])
        self.assertEqual(items[0]["scene_start"], 1)
        self.assertEqual(items[0]["scene_end"], 2)
        self.assertEqual(items[0]["duration_s"], 8.0)  # scene 1: 3.0 s; scene 2: 4.0 s auto-extended to 5.0 s
        self.assertEqual(items[0]["size_bytes"], 10)

    def test_path_validation_rejects_traversal_and_symlinks(self):
        tests_dir = self._tests_dir()
        target = self.root / "secret.mp4"
        target.write_bytes(b"secret")
        for bad in ("../secret.mp4", "..\\secret.mp4", "test_s001-001_draft.mp4/../../x", "output_draft.mp4", "", None):
            with self.assertRaises(ValueError):
                self.app.render_test_path(self.project_id, bad)
        link = tests_dir / "test_s001-001_draft.mp4"
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available")
        with self.assertRaises(ValueError):
            self.app.render_test_path(self.project_id, "test_s001-001_draft.mp4")
        self.assertTrue(target.exists())

    def test_delete_removes_only_a_valid_test_file(self):
        tests_dir = self._tests_dir()
        valid = tests_dir / "test_s002-003_final.mp4"
        valid.write_bytes(b"x")
        keep = self.project / "output_draft.mp4"
        keep.write_bytes(b"full")
        with self.assertRaises(ValueError):
            self.app.delete_render_test(self.project_id, "../output_draft.mp4")
        self.assertTrue(keep.exists())
        self.assertEqual(self.app.delete_render_test(self.project_id, valid.name), {"deleted": valid.name})
        self.assertFalse(valid.exists())

    def test_start_rejects_invalid_profile_and_scene_numbers(self):
        for payload in ({"profile": "bad", "start_scene": 1}, {"profile": "draft", "start_scene": 0},
                        {"profile": "draft", "start_scene": 4}, {"profile": "draft", "start_scene": "2"}):
            with self.assertRaises(ValueError):
                self.app.start_render_test(self.project_id, payload)


class RenderTestHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        (self.root / "photos").mkdir()
        self.app = CreatorApp(self.root)
        self.project = self.app.project_root / "sample-trip"
        self.project.mkdir(parents=True)
        (self.project / "storyboard.json").write_text(
            '{"title": "Test", "scenes": [{"scene_order": 1, "photo_id": "000000000001", "caption": "", "duration_s": 3.0}]}',
            encoding="utf-8",
        )
        self.tests_dir = self.project / "test_renders"
        self.tests_dir.mkdir()
        (self.tests_dir / "test_s001-001_draft.mp4").write_bytes(b"preview mp4")
        self.server = create_server(self.app, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.token = self.server.creator_token

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def test_play_list_and_delete_routes(self):
        request = Request(self.base + "/api/project/sample-trip/render-tests/test_s001-001_draft.mp4",
                          headers={"X-Creator-Token": self.token})
        with urlopen(request, timeout=4) as response:
            self.assertEqual(response.headers.get("Content-Type"), "video/mp4")
            self.assertIn("inline", response.headers.get("Content-Disposition", ""))
            self.assertEqual(response.read(), b"preview mp4")

        with self.assertRaises(HTTPError) as traversal:
            urlopen(Request(self.base + "/api/project/sample-trip/render-tests/..%2F..%2Fx.mp4",
                            headers={"X-Creator-Token": self.token}), timeout=4)
        self.assertGreaterEqual(traversal.exception.code, 400)

        with self.assertRaises(HTTPError) as no_token:
            urlopen(Request(self.base + "/api/project/sample-trip/render-tests/test_s001-001_draft.mp4"), timeout=4)
        self.assertIn(no_token.exception.code, (401, 403))

        delete_url = self.base + "/api/project/sample-trip/render-tests/test_s001-001_draft.mp4/delete"
        with urlopen(Request(delete_url, data=b"{}", method="POST",
                             headers={"X-Creator-Token": self.token, "Content-Type": "application/json"}), timeout=4) as response:
            self.assertEqual(json.loads(response.read())["deleted"], "test_s001-001_draft.mp4")
        self.assertFalse((self.tests_dir / "test_s001-001_draft.mp4").exists())


class Mp4NameTransliterationTests(unittest.TestCase):
    def test_polish_letters_are_transliterated_before_special_characters_are_removed(self):
        self.assertEqual(_mp4_stem("plaży"), "plazy")
        self.assertEqual(_mp4_stem("Plaża w Gdańsku"), "Plaza-w-Gdansku")
        self.assertEqual(_mp4_stem("Zażółć gęślą jaźń"), "Zazolc-gesla-jazn")
        self.assertEqual(_mp4_stem("ĄĆĘŁŃÓŚŹŻ"), "ACELNOSZZ")
        self.assertEqual(_render_output_name("x", "draft", "Wyjazd do Łodzi"), "Wyjazd-do-Lodzi_draft.mp4")

    def test_empty_name_falls_back_to_project_slug(self):
        self.assertIsNone(_mp4_stem("   "))
        self.assertEqual(_render_output_name("sample-trip", "final", None), "sample-trip_final.mp4")
        self.assertEqual(_render_output_name("sample-trip", "final", "  "), "sample-trip_final.mp4")

    def test_existing_mp4_files_are_still_found_after_the_rename(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        (root / "photos").mkdir()
        app = CreatorApp(root)
        folder = app.project_root / "plazy-trip"
        folder.mkdir(parents=True)
        app._save_state(folder, {"project_name": "plaży"})
        # 1) file from the slug-based build, 2) pre-project legacy file
        (folder / "plazy-trip_draft.mp4").write_bytes(b"slug build")
        self.assertEqual(app._profile_output_file(folder, "draft").name, "plazy-trip_draft.mp4")
        (folder / "plazy-trip_draft.mp4").unlink()
        (folder / "output_draft.mp4").write_bytes(b"legacy")
        self.assertEqual(app._profile_output_file(folder, "draft").name, "output_draft.mp4")
        path, filename = app.download_video("plazy-trip", "draft")
        self.assertEqual(filename, "plazy_draft.mp4")
        self.assertEqual(path.read_bytes(), b"legacy")


if __name__ == "__main__":
    unittest.main()


class MinReadingSummaryTests(unittest.TestCase):
    """`min_reading_s` is reported for captioned photos in every narration mode."""

    def test_min_reading_is_reported_in_voiceover_mode_too(self):
        from photo_inventory.creator_web import CreatorApp
        from photo_inventory.render import RenderConfig

        scene = {"scene_type": "photo", "caption": "Krótki podpis na zdjęciu"}
        for mode in ("subtitles", "voiceover"):
            value = CreatorApp._scene_min_reading_s(scene, RenderConfig(narration_mode=mode))
            self.assertIsNotNone(value, mode)
            self.assertGreater(value, 0)

    def test_min_reading_is_absent_without_caption_or_for_title_cards(self):
        from photo_inventory.creator_web import CreatorApp
        from photo_inventory.render import RenderConfig

        config = RenderConfig(narration_mode="voiceover")
        self.assertIsNone(CreatorApp._scene_min_reading_s({"scene_type": "photo", "caption": "  "}, config))
        self.assertIsNone(CreatorApp._scene_min_reading_s({"scene_type": "title_card", "caption": "Rozdział"}, config))
