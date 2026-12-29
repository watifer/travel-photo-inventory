"""Fast "Popraw przez AI" paths: targeted scene patch, text-only revision, thinking budgets, [AI-USAGE] lines, undo."""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from photo_inventory.ai import pipeline as P
from photo_inventory.ai import usage_log
from photo_inventory.ai.pipeline import MOMENTS_SCHEMA, VISION_NOTES_SCHEMA, _generate_config, classify_feedback_edit, run_storyboard
from photo_inventory.project_scan import MANIFEST_SCHEMA
from photo_inventory.creator_web import AI_HISTORY_FILE, CreatorApp

ROOT = Path(__file__).resolve().parents[1]
UI_HTML = (ROOT / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
SCENES_WITH_VIDEO = [{"scene_type": "video", "photo_id": "000000000009"}, {"scene_type": "photo", "photo_id": "000000000001"}]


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


def reply(payload, **extra):
    return SimpleNamespace(text=json.dumps(payload), **extra)


def contents_of(call):
    return call["contents"]


def full_story(ids, caption="PEŁNY PODPIS"):
    return {
        "title": "Wyjazd",
        "story_plan": [{"beat_index": 1, "title": "Start", "moment_ids": [], "note": "Początek."}],
        "scenes": [{"scene_order": i, "photo_id": pid, "caption": f"{caption} {i}", "duration_s": 4.5,
                    "uncertain": False, "facts_used": []} for i, pid in enumerate(ids, start=1)],
    }


class ProjectFixture(unittest.TestCase):
    """Six photos, one storyboard with six photo scenes, vision notes for every photo, no GPS, no facts."""

    def setUp(self):
        P._THINKING_REJECTED.clear()  # the 400 memo is process-wide; each test starts clean
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.folder = self.root / "project"
        (self.folder / "previews").mkdir(parents=True)
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "model: models/test-model\nstoryboard_visual_review: false\nmax_retries: 0\n"
            "min_scenes: 1\nmax_scenes: 35\n", encoding="utf-8",
        )
        self.ids = [f"{index:012x}" for index in range(1, 7)]
        photos = []
        for index, photo_id in enumerate(self.ids, start=1):
            Image.new("RGB", (40, 30), (index * 30, 90, 120)).save(self.folder / "previews" / f"{photo_id}.jpg")
            photos.append({"photo_id": photo_id, "relative_path": f"day/{index}.jpg", "preview_path": f"previews/{photo_id}.jpg",
                           "taken_at": None, "folder_tags": [], "media_type": "photo", "place_label": ""})
        (self.folder / "manifest.json").write_text(json.dumps({
            "schema_version": MANIFEST_SCHEMA, "project_id": "trip", "source_root": "photos", "photos": photos,
        }), encoding="utf-8")
        (self.folder / "vision_notes.json").write_text(json.dumps({
            "schema_version": VISION_NOTES_SCHEMA,
            "photos": [{"photo_id": pid, "taken_at": None, "folder_tags": [], "place_label": "",
                        "vision_notes": f"Widok nr {index} z ludźmi na ścieżce."} for index, pid in enumerate(self.ids, start=1)],
        }), encoding="utf-8")
        (self.folder / "moments.json").write_text(json.dumps({"schema_version": MOMENTS_SCHEMA, "episodes": []}), encoding="utf-8")
        self.write_storyboard(self.ids)
        self.usage_lines: list[str] = []
        usage_log.set_sink(self.usage_lines.append)
        usage_log.reset_session()
        self.addCleanup(usage_log.set_sink, None)
        self.addCleanup(self.temp.cleanup)

    def write_storyboard(self, ids, captions=None):
        scenes = [{"scene_order": i, "photo_id": pid, "caption": (captions or {}).get(i, f"Stary podpis {i}"),
                   "duration_s": 4.5, "uncertain": False, "facts_used": []} for i, pid in enumerate(ids, start=1)]
        (self.folder / "storyboard.json").write_text(json.dumps({
            "title": "Wyjazd", "scenes": scenes,
            "story_plan": [{"beat_index": 1, "title": "Start", "moment_ids": [], "note": "Początek."}],
            "pace": "naturalne", "ordering_mode": "auto", "narrator_mode": "auto", "narrator_voice": "impersonal",
        }), encoding="utf-8")

    def run_pipeline(self, client, feedback=None, *, execute=True):
        self.output = io.StringIO()
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="test-key"):
            return run_storyboard(
                "trip", config_path=self.config, facts_path=None, project_dir=self.folder, execute=execute,
                client=client, stream=self.output, location_context=None, feedback=feedback,
                min_scenes=1, max_scenes=35,
            )

    def stored(self):
        return json.loads((self.folder / "storyboard.json").read_text(encoding="utf-8"))

    def captions(self):
        return [scene["caption"] for scene in self.stored()["scenes"]]


class ClassifierTests(unittest.TestCase):
    SCENES = [{"scene_type": "photo"}] * 6

    def test_simple_scene_wording_is_a_patch(self):
        self.assertEqual(classify_feedback_edit("W scenie 3 skróć opis.", self.SCENES), ("patch", (3,)))
        self.assertEqual(classify_feedback_edit("W scenach 2 i 5 dodaj lżejszy ton.", self.SCENES), ("patch", (2, 5)))
        self.assertEqual(classify_feedback_edit("sceny 4 i 6: dopisz humor", self.SCENES), ("patch", (4, 6)))

    def test_structural_wording_never_patches(self):
        for text in ("Podmień zdjęcie w scenie 3", "Usuń scenę 3", "Dodaj scenę po scenie 3",
                     "Popraw wszystkie sceny", "Zmień tytuł filmu", "Przestaw scenę 2 przed 1"):
            with self.subTest(text=text):
                self.assertNotEqual(classify_feedback_edit(text, self.SCENES)[0], "patch")

    def test_out_of_range_or_too_many_scenes_are_not_patches(self):
        self.assertEqual(classify_feedback_edit("W scenie 9 skróć opis.", self.SCENES)[0], "full")
        self.assertEqual(classify_feedback_edit("W scenach 1, 2, 3 i 4 skróć opis.", self.SCENES)[0], "full")

    def test_keep_photos_wording_is_text_only(self):
        self.assertEqual(classify_feedback_edit("Zachowaj zdjęcia, popraw tylko podpisy: dodaj humor.", self.SCENES)[0], "text_only")
        self.assertEqual(classify_feedback_edit("Zachowaj zdjęcia, usuń puste podpisy i dopisz krótsze zdania.", self.SCENES)[0], "text_only")

    def test_keep_photos_with_structural_change_is_full(self):
        self.assertEqual(classify_feedback_edit("Zachowaj zdjęcia, ale usuń zdjęcie w scenie 2.", self.SCENES)[0], "full")

    def test_video_scenes_or_video_words_keep_the_full_path(self):
        self.assertEqual(classify_feedback_edit("W scenie 1 skróć opis.", SCENES_WITH_VIDEO)[0], "full")
        self.assertEqual(classify_feedback_edit("W scenie 3 dodaj komentarz do klipu.", self.SCENES)[0], "full")

    def test_empty_feedback_is_full(self):
        self.assertEqual(classify_feedback_edit("", self.SCENES)[0], "full")
        self.assertEqual(classify_feedback_edit(None, self.SCENES)[0], "full")


class ThinkingConfigTests(unittest.TestCase):
    def test_budget_is_set_only_when_requested(self):
        config = _generate_config({"type": "object", "properties": {}}, "sys", 100, thinking_budget=128)
        self.assertEqual(config.thinking_config.thinking_budget, 128)
        self.assertIsNone(_generate_config({"type": "object", "properties": {}}, "sys", 100).thinking_config)


class PatchPipelineTests(ProjectFixture):
    def patch_reply(self, *orders, caption="ŁATKA", extra=()):
        return reply({"scenes": [
            {"scene_order": order, "caption": f"{caption} {order}", "duration_s": 5.0, "uncertain": True, "facts_used": []}
            for order in orders
        ] + list(extra)})

    def test_patch_request_is_small_and_names_only_scene_and_neighbours(self):
        client = FakeClient(lambda _kwargs, _call: self.patch_reply(3))
        result = self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        self.assertEqual(result["edit_mode"], "patch")
        self.assertEqual(len(client.models.calls), 1)  # no stage one, no vision
        prompt = contents_of(client.models.calls[0])
        self.assertIn(self.ids[2], prompt)
        for neighbour in (self.ids[1], self.ids[3]):
            self.assertIn(neighbour, prompt)
        for far in (self.ids[0], self.ids[4], self.ids[5]):
            self.assertNotIn(far, prompt)  # far photos (and their vision notes) are never sent
        config = client.models.calls[0]["config"]
        self.assertEqual(config.thinking_config.thinking_budget, P.PATCH_THINKING_BUDGET)
        self.assertEqual(config.max_output_tokens, P.PATCH_MAX_OUTPUT_TOKENS)

    def test_patch_changes_only_the_named_scene_and_keeps_the_rest(self):
        client = FakeClient(lambda _kwargs, _call: self.patch_reply(3))
        self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        stored = self.stored()
        self.assertEqual([scene["photo_id"] for scene in stored["scenes"]], self.ids)
        self.assertEqual(stored["scenes"][2]["caption"], "ŁATKA 3")
        self.assertEqual(stored["scenes"][2]["duration_s"], 5.0)
        self.assertTrue(stored["scenes"][2]["uncertain"])
        for index in (0, 1, 3, 4, 5):
            self.assertEqual(stored["scenes"][index]["caption"], f"Stary podpis {index + 1}")
            self.assertEqual(stored["scenes"][index]["duration_s"], 4.5)
        self.assertEqual(stored["pace"], "naturalne")
        self.assertIn("plan_checks", stored)

    def test_echoed_context_scene_is_ignored_not_applied(self):
        client = FakeClient(lambda _kwargs, _call: self.patch_reply(3, extra=[
            {"scene_order": 2, "caption": "NIE WOLNO", "duration_s": 9.0, "uncertain": False, "facts_used": []},
        ]))
        self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        self.assertEqual(self.captions()[1], "Stary podpis 2")
        self.assertEqual(self.captions()[2], "ŁATKA 3")

    def test_incomplete_patch_falls_back_to_full_revision(self):
        def generate(_kwargs, call):
            if call == 1:
                return reply({"scenes": []})
            return reply(full_story(self.ids))
        client = FakeClient(generate)
        result = self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        self.assertEqual(result["edit_mode"], "full")
        self.assertEqual(len(client.models.calls), 2)
        self.assertIn("Szybka poprawka nie powiodła się", self.output.getvalue())
        self.assertEqual(self.captions()[0], "PEŁNY PODPIS 1")

    def test_invalid_json_patch_falls_back_without_saving_a_broken_file(self):
        def generate(_kwargs, call):
            if call == 1:
                return SimpleNamespace(text="{")
            return reply(full_story(self.ids))
        client = FakeClient(generate)
        result = self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        self.assertEqual(result["edit_mode"], "full")
        self.assertEqual(len(client.models.calls), 2)

    def test_patch_naming_an_unknown_scene_is_rejected(self):
        def generate(_kwargs, call):
            if call == 1:
                return self.patch_reply(3, extra=[
                    {"scene_order": 5, "caption": "X", "duration_s": 4.0, "uncertain": False, "facts_used": []},
                ])
            return reply(full_story(self.ids))
        result = self.run_pipeline(FakeClient(generate), feedback="W scenie 3 skróć podpis.")
        self.assertEqual(result["edit_mode"], "full")
        self.assertEqual(self.captions()[4], "PEŁNY PODPIS 5")

    def test_patch_logs_one_usage_line_with_tokens(self):
        def generate(_kwargs, _call):
            return SimpleNamespace(
                text=json.dumps({"scenes": [{"scene_order": 3, "caption": "Krótko.", "duration_s": 4.0,
                                             "uncertain": False, "facts_used": []}]}),
                usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=40,
                                               thoughts_token_count=None, total_token_count=940),
            )
        self.run_pipeline(FakeClient(generate), feedback="W scenie 3 skróć podpis.")
        lines = [line for line in self.usage_lines if "storyboard_patch" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("scena 3", lines[0])
        self.assertIn("in=900", lines[0])
        self.assertIn("out=40", lines[0])
        self.assertIn("thoughts=0", lines[0])

    def test_usage_without_metadata_never_raises(self):
        client = FakeClient(lambda _kwargs, _call: self.patch_reply(3))  # SimpleNamespace without usage_metadata
        self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        self.assertTrue(any("storyboard_patch" in line for line in self.usage_lines))


class TextOnlyTests(ProjectFixture):
    def test_text_only_prompt_has_only_photos_already_in_the_storyboard(self):
        self.write_storyboard(self.ids[:4])
        client = FakeClient(lambda _kwargs, _call: reply(full_story(self.ids[:4], caption="HUMOR")))
        result = self.run_pipeline(client, feedback="Zachowaj zdjęcia, popraw tylko podpisy: dodaj humor.")
        self.assertEqual(result["edit_mode"], "text_only")
        prompt = contents_of(client.models.calls[0])
        for photo_id in self.ids[:4]:
            self.assertIn(photo_id, prompt)
        for photo_id in self.ids[4:]:
            self.assertNotIn(photo_id, prompt)
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.TEXT_ONLY_THINKING_BUDGET)
        self.assertEqual([scene["photo_id"] for scene in self.stored()["scenes"]], self.ids[:4])
        self.assertEqual(self.captions()[0], "HUMOR 1")

    def test_text_only_never_adds_a_photo_from_the_folder(self):
        self.write_storyboard(self.ids[:4])
        client = FakeClient(lambda _kwargs, _call: reply(full_story(self.ids, caption="HUMOR")))
        self.run_pipeline(client, feedback="Zachowaj zdjęcia, popraw tylko podpisy.")
        self.assertEqual([scene["photo_id"] for scene in self.stored()["scenes"]], self.ids[:4])


class ThinkingBudgetPipelineTests(ProjectFixture):
    def test_full_revision_uses_budget_512(self):
        client = FakeClient(lambda _kwargs, _call: reply(full_story(self.ids)))
        result = self.run_pipeline(client, feedback="Przerób cały film na bardziej humorystyczny, ciepły ton.")
        self.assertEqual(result["edit_mode"], "full")
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.FULL_REVISE_THINKING_BUDGET)

    def test_first_creation_uses_stage_one_budget(self):
        self.folder.joinpath("storyboard.json").unlink()
        client = FakeClient(lambda _kwargs, _call: reply(full_story(self.ids)))
        self.run_pipeline(client, feedback=None)
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.STAGE_ONE_THINKING_BUDGET)

    def test_thinking_400_is_retried_once_without_thinking_config(self):
        class BadRequest(Exception):
            status_code = 400

        def generate(_kwargs, call):
            if call == 1:
                raise BadRequest("400 INVALID_ARGUMENT: thinking_config is not supported for this model")
            return reply(full_story(self.ids))
        client = FakeClient(generate)
        result = self.run_pipeline(client, feedback="Przerób cały film na bardziej humorystyczny, ciepły ton.")
        self.assertEqual(result["edit_mode"], "full")
        self.assertEqual(len(client.models.calls), 2)
        self.assertIsNone(client.models.calls[1]["config"].thinking_config)

    def test_other_errors_are_not_retried_without_thinking(self):
        class ServerError(Exception):
            status_code = 500

        client = FakeClient(lambda _kwargs, _call: (_ for _ in ()).throw(ServerError("upstream down")))
        with self.assertRaises(Exception):
            self.run_pipeline(client, feedback="Przerób cały film na bardziej humorystyczny, ciepły ton.")
        self.assertEqual(len(client.models.calls), 1)


class CreatorWebPatchTests(unittest.TestCase):
    """Real job path: CreatorApp -> run_storyboard (fake Gemini) -> save -> undo."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.fixture = ProjectFixture()
        self.fixture.setUp()
        self.addCleanup(self.fixture.temp.cleanup)
        self.app = CreatorApp(self.root)
        self.app.config_path = self.fixture.config
        self.project_id = "trip"
        self.project = self.app.project_root / self.project_id
        self.project.mkdir(parents=True)
        for name in ("manifest.json", "vision_notes.json", "moments.json", "storyboard.json"):
            (self.project / name).write_text((self.fixture.folder / name).read_text(encoding="utf-8"), encoding="utf-8")
        (self.project / "previews").mkdir()
        for photo_id in self.fixture.ids:
            (self.project / "previews" / f"{photo_id}.jpg").write_bytes((self.fixture.folder / "previews" / f"{photo_id}.jpg").read_bytes())
        self.app._save_state(self.project, {"title": "Wyjazd", "notes": ""})
        self.addCleanup(self.temp.cleanup)

    def run_web_feedback(self, client, feedback):
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="test-key"), \
                patch("photo_inventory.ai.pipeline.create_client", return_value=client):
            job_id = self.app.start_ai_job(self.project_id, "storyboard", {"feedback": feedback})
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                job = self.app.job(job_id)
                if job["status"] in {"done", "error"}:
                    return job
                time.sleep(0.02)
        self.fail("storyboard job did not finish")

    def test_patch_through_the_job_saves_and_undo_restores(self):
        client = FakeClient(lambda _kwargs, _call: reply({"scenes": [
            {"scene_order": 2, "caption": "Nowy podpis dwa.", "duration_s": 4.0, "uncertain": False, "facts_used": []}]}))
        job = self.run_web_feedback(client, "W scenie 2 skróć podpis.")
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(len(client.models.calls), 1)
        stored = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["scenes"][1]["caption"], "Nowy podpis dwa.")
        self.assertEqual(stored["scenes"][0]["caption"], "Stary podpis 1")
        self.assertEqual(len(json.loads((self.project / AI_HISTORY_FILE).read_text(encoding="utf-8"))["snapshots"]), 1)
        self.app.undo_ai_storyboard(self.project_id)
        restored = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(restored["scenes"][1]["caption"], "Stary podpis 2")
        self.assertEqual([scene["photo_id"] for scene in restored["scenes"]], self.fixture.ids)


class UiFeedbackPlaceholderTests(unittest.TestCase):
    def placeholder(self):
        start = UI_HTML.index('id="feedbackText"')
        begin = UI_HTML.index('placeholder="', start) + len('placeholder="')
        return UI_HTML[begin:UI_HTML.index('"', begin)]

    def test_feedback_placeholder_is_a_multiline_cheat_sheet(self):
        text = self.placeholder()
        self.assertIn("\n", text)
        for keyword in ("Zachowaj zdjęcia", "ciekawostki", "wideo", "2000", "Cofnij"):
            with self.subTest(keyword=keyword):
                self.assertIn(keyword, text)

    def test_feedback_textarea_is_tall_enough_for_the_cheat_sheet(self):
        start = UI_HTML.index('id="feedbackText"')
        tag = UI_HTML[UI_HTML.rfind("<textarea", 0, start):UI_HTML.index("></textarea>", start)]
        self.assertIn('rows="10"', tag)


if __name__ == "__main__":
    unittest.main()
